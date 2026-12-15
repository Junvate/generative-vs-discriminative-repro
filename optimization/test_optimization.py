"""Offline CPU tests. Uses a tiny random BERT, never opens the official test split."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from sklearn.metrics import f1_score, roc_auc_score
from transformers import BertConfig

from model import backbone, body_mean, classifier, classify, corrupt, fingerprint, masked_model, transfer
from protocol import (ROOT, SIZES, check_ids, design, id_hash, read, reference_ids, sample_ids)
from report import auc, calibration, metrics


def tiny():
    return BertConfig(vocab_size=32, hidden_size=16, num_hidden_layers=1,
                      num_attention_heads=2, intermediate_size=24)


class OptimizationTests(unittest.TestCase):
    def test_plan_and_reference(self):
        main = design("main", SIZES, [100])
        self.assertEqual(len(main["jobs"]), 6)
        self.assertEqual(main["milestones"], [5])
        self.assertEqual(main["spt_schedule"], 200)
        self.assertEqual([j["epochs"] for j in main["jobs"]], [200]*2 + [30]*4)
        self.assertEqual([j["patience"] for j in main["jobs"]], [10]*2 + [0]*4)
        self.assertEqual(len(design("sweep", SIZES, [100])["jobs"]), 16)
        self.assertEqual(design("pooling", SIZES, [100])["milestones"], [])
        for n in SIZES:
            self.assertEqual(reference_ids(4096)[:n], reference_ids(n))
        with self.assertRaises(ValueError):
            design("main", SIZES, [100], [0, 5])

    def test_paired_sampling(self):
        # Freeze the shuffle order of aligned/train.py independently of torch.
        labels = [0, 1] * 32
        import random
        for seed in (100, 101, 102):
            rng = random.Random(seed)
            negatives, positives = list(range(0, 64, 2)), list(range(1, 64, 2))
            rng.shuffle(negatives)
            rng.shuffle(positives)
            expected = [i for pair in zip(negatives, positives) for i in pair][:32]
            self.assertEqual(sample_ids(labels, seed, 32), expected)
            self.assertEqual(sample_ids(labels, seed, 16), expected[:16])
            cfg = design("main", [32], [seed], layers=12)
            self.assertEqual((cfg["layers"], cfg["heads"], cfg["hidden"], cfg["ffn"]), (12,12,768,3072))
            cfg["train_id_sha256"] = {str(seed): {"32": id_hash(expected)}}
            check_ids(cfg, seed, 32, expected)
            with self.assertRaises(ValueError):
                check_ids(cfg, seed, 32, expected[::-1])
        self.assertNotEqual(sample_ids(labels, 100, 32), sample_ids(labels, 101, 32))
        for n in SIZES:
            source = ROOT / f"aligned/enc_lr_review/lr1e-5/rt/enc-12-{n}/train_ids.json"
            self.assertEqual(reference_ids(n), read(source))

    def test_calibration_and_ties(self):
        scores = [.1, .5, .5, .9]
        labels = [0, 0, 1, 1]
        rows = [dict(label=y, prediction=int(p > .5), p_positive=p) for p,y in zip(scores, labels)]
        self.assertAlmostEqual(auc(rows), roc_auc_score(labels, scores))
        self.assertAlmostEqual(calibration(rows)["ece10"], .05)
        self.assertAlmostEqual(calibration(rows)["brier"], .13)

    def test_effects_and_history(self):
        from analyze import contrasts
        from overfit import diagnose
        scores = [.5, .55, .54, .59, .51, .61]
        block = [dict(j, layers=6, samples=256, seed=100, f1=s)
                 for j, s in zip(design("main", SIZES, [100])["jobs"], scores)]
        effects = {r["comparison"]: r["delta_pp"] for r in contrasts(block)}
        self.assertEqual(len(effects), 9)
        self.assertAlmostEqual(effects["interaction_p5"], 5)
        self.assertAlmostEqual(effects["joint_p5-early_cls"], 11)
        point = dict(block[0], epoch=1, train_loss=.5, ce=.6, accuracy=.6,
                     confidence=None, ece10=None, brier=None, positive_rate=.6, selected=0)
        end = dict(point, epoch=2, train_loss=.2, ce=.8, f1=.63, selected=1, ece10=.21)
        result = diagnose([point,end])
        self.assertEqual(result["train_down_val_up"], 1)
        self.assertAlmostEqual(result["delta_f1_pp"], 13)
        self.assertIsNone(result["delta_ece10_pp"])

    def test_legacy_evaluation_guard(self):
        from run import LEGACY_CODE, check_test_config
        cfg = dict(sample_seed=100, seeds=[100], layers=6, code=LEGACY_CODE, device="cuda")
        current = dict(code={"new": "build"}, device="cuda")
        check_test_config(cfg, current)
        for change in [dict(device="cpu"), dict(seeds=[101]), dict(layers=12), dict(code={})]:
            with self.assertRaises(ValueError):
                check_test_config(dict(cfg, **change), current)

    def test_pooling_and_gradients(self):
        hidden = torch.tensor([[[10.], [1.], [3.], [50.], [88.]]], requires_grad=True)
        mask = torch.tensor([[1, 1, 1, 1, 0]])
        out = body_mean(hidden, mask)
        torch.testing.assert_close(out, torch.tensor([[2.]]))
        out.sum().backward()
        torch.testing.assert_close(hidden.grad.flatten(), torch.tensor([0., .5, .5, 0., 0.]))
        m = classifier(tiny(), 100).eval()
        x = torch.tensor([[1, 4, 8, 2, 0]])
        gold = m.bert(x, attention_mask=mask).last_hidden_state[:, 1:3].mean(1)
        expected = m.classifier(m.bert.pooler(gold[:, None, :]))
        torch.testing.assert_close(classify(m, x, mask, "cls"), m(x, attention_mask=mask).logits)
        torch.testing.assert_close(classify(m, x, mask, "mean"), expected)
        torch.testing.assert_close(classify(m, x[:, :4], mask[:, :4], "mean"), expected)
        classify(m, x, mask, "mean").sum().backward()
        for p in [m.classifier.weight, m.bert.pooler.dense.weight, m.bert.embeddings.word_embeddings.weight]:
            self.assertGreater(p.grad.abs().sum().item(), 0)

    def test_masking_and_transfer(self):
        class Tokenizer:
            all_special_ids = [0, 1, 2, 3]
            mask_token_id = 3

            def __len__(self):
                return 32

        x = torch.tensor([[1, 9, 5, 7, 2, 0]])
        attn = x.ne(0).long()
        z, selected, y = corrupt(x, attn, Tokenizer(), torch.Generator().manual_seed(1), 1.)
        self.assertEqual(y.tolist(), [9, 5, 7])
        self.assertEqual(z[~selected].tolist(), [1, 2, 0])
        cfg = tiny()
        base = classifier(cfg, 100)
        mlm = masked_model(cfg, base, 100).eval()
        self.assertEqual(fingerprint(backbone(base)), fingerprint(backbone(mlm)))
        full = mlm(z, attention_mask=attn).logits[selected]
        sparse = mlm.cls(mlm.bert(z, attention_mask=attn).last_hidden_state[selected])
        torch.testing.assert_close(sparse, full)
        with torch.no_grad():
            mlm.bert.embeddings.word_embeddings.weight[5].add_(1.)
        fresh = classifier(cfg, 100)
        transfer(fresh, backbone(mlm))
        self.assertEqual(fingerprint(backbone(fresh)), fingerprint(backbone(mlm)))
        torch.testing.assert_close(fresh.classifier.weight, base.classifier.weight)
        torch.testing.assert_close(fresh.bert.pooler.dense.weight, base.bert.pooler.dense.weight)

    def test_f1(self):
        labels, preds = [0, 0, 0, 1, 1], [0, 1, 0, 0, 1]
        rows = [dict(label=y, prediction=p) for y, p in zip(labels, preds)]
        self.assertAlmostEqual(metrics(rows)["f1"], f1_score(labels, preds, average="weighted"))

    def test_checkpoint_and_heldout_logic_on_synthetic_data(self):
        from model import Corpus
        from protocol import read, save
        from worker import evaluate_test, fit

        data = Corpus.__new__(Corpus)
        data.config = tiny()
        data.tok = SimpleNamespace(pad_token_id=0)
        data.train = {i: (torch.tensor([1, i+4, 2]), i % 2) for i in range(16)}
        data.valid = {i: (torch.tensor([1, i+21, 2]), i % 2) for i in range(4)}
        data.test = {i: (torch.tensor([1, i+25, 2]), 1-i % 2) for i in range(4)}
        cfg = design("main", [], [], smoke=True)
        job = cfg["jobs"][1]
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td)
            result = fit(classifier(data.config, 100), data, cfg, list(data.train), 100, "cpu", dest, job)
            self.assertEqual(result["min_ce"], result["selected"])
            self.assertFalse((dest / "test.csv").exists())
            save(dest / "result.json", dict(result, seed=100, job=job))
            evaluate_test(data, job, dest, 100, "cpu")
            self.assertEqual(read(dest / "test.json")["epoch"], result["selected"]["epoch"])
            self.assertEqual(len((dest / "test.csv").read_text().splitlines()), 5)


if __name__ == "__main__":
    unittest.main()
