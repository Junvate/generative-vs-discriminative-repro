import argparse
import csv
import fcntl
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoTokenizer, BertForSequenceClassification, GPT2LMHeadModel, set_seed


def train(args):
    set_seed(args.seed)
    imdb = args.dataset == "imdb"
    splits = ("train", "test") if imdb else ("train", "validation", "test")
    dataset = load_dataset("parquet", data_files={split: f"assets/{args.dataset}/{split}.parquet"
                                                 for split in splits})
    assert [len(dataset[k]) for k in splits] == ([25000, 25000] if imdb else [8530, 1066, 1066])
    rng = random.Random(100)  # Isolate the training seed on the original split and IDs.
    groups = [[i for i, value in enumerate(dataset["train"]["label"]) if value == label]
              for label in range(2)]
    assert list(map(len, groups)) == ([12500,12500] if imdb else [4265,4265])
    for group in groups:
        rng.shuffle(group)
    offset = 1250 if imdb else 0
    validation_ids = [idx for pair in zip(*(g[:offset] for g in groups)) for idx in pair]
    # Hold the original validation set and model seed fixed; redraw training IDs only.
    assert args.dataset == "imdb" and args.method in ("ar", "enc") and args.seed == 100
    draw = random.Random(args.draw_seed)
    pool = [sorted(g[offset:]) for g in groups]
    for group in pool:
        draw.shuffle(group)
    ids = [idx for pair in zip(*pool) for idx in pair][:args.samples]
    assert len(ids) == args.samples and not set(ids).intersection(validation_ids)
    if imdb:
        dataset["validation"] = dataset["train"].select(validation_ids)
    enc = args.method == "enc"
    args.epochs = 1 if args.smoke else (200 if enc else 500)
    args.batch = 16 if enc else 8
    args.patience = 10 if enc else 100
    args.learning_rate = 1e-5  # Selected ENC rate and original AR default.
    args.weight_decay = 0.0 if enc else 0.01
    args.selection_metric = "validation_loss" if enc else "validation_weighted_f1"
    args.scheduler = "linear" if enc else "constant"
    args.precision = "float32"
    out = Path(args.output) / f"{args.method}-{args.layers}-{args.samples}"
    assert json.loads((out/"train_ids.json").read_text())==ids
    assert json.loads((out/"validation_ids.json").read_text())==validation_ids
    pseudo = args.method == "ar-pseudo"
    model_id = "assets/bert-base-uncased" if enc else "assets/gpt2"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    config = AutoConfig.from_pretrained(model_id)
    if enc:
        config.num_hidden_layers = config.num_attention_heads = args.layers
        config.hidden_size = 64 * args.layers
        model = BertForSequenceClassification(config)
    else:
        config.n_layer = config.n_head = args.layers
        config.n_embd = 64 * args.layers
        tokenizer.pad_token = tokenizer.eos_token
        model = GPT2LMHeadModel(config)
        model.config.use_cache = False
    model.load_state_dict(torch.load(out/"best.pt",map_location="cpu",weights_only=True))
    model.to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    def tokens(s):
        return tokenizer.encode(s, add_special_tokens=False, verbose=False)

    if not enc:
        prefixes = [tokens(f"Label:{y},Text:") for y in range(2)]
        pseudo_prefix, suffix = tokens("text:"), tokens(", label:")
        labels = [tokens(str(y))[0] for y in range(2)]
        budget = 512 - max(max(map(len, prefixes)), len(pseudo_prefix) + len(suffix) + 1)

    def collate(rows):
        return [row["text"] for row in rows], [row["label"] for row in rows]

    def pack(sequences):
        batch = tokenizer.pad({"input_ids": sequences}, return_tensors="pt")
        return {key: val.cuda() for key, val in batch.items()}

    def run_batch(texts, target, training):
        if enc:
            inputs = tokenizer(texts, truncation=True, max_length=512, padding=True, return_tensors="pt").to("cuda")
            logits = model(**inputs).logits
            return F.cross_entropy(logits, target) if training else (logits.argmax(1), F.cross_entropy(logits, target, reduction="sum"))

        bodies = [tokens(" " + text)[:budget] for text in texts]
        if pseudo:
            seq = [pseudo_prefix + body + suffix for body in bodies]
            if not training:
                inputs = pack(seq)
                last = inputs["attention_mask"].sum(1) - 1
                logits = model(**inputs).logits
                return logits[torch.arange(len(seq), device="cuda"), last][:, labels].argmax(1)
            sequences = [row + [labels[y]] for row, y in zip(seq, target.tolist())]
        elif training:
            sequences = [prefixes[y] + body for body, y in zip(bodies, target.tolist())]
        else:
            sequences = [prefix + body for body in bodies for prefix in prefixes]

        inputs = pack(sequences)
        ids = inputs["input_ids"]
        mask = inputs["attention_mask"]
        if training:
            return model(**inputs, labels=ids.masked_fill(mask == 0, -100)).loss
        logits = model(**inputs).logits
        nll = F.cross_entropy(logits[:, :-1].transpose(1, 2), ids[:, 1:], reduction="none")
        scores = -(nll * mask[:, 1:]).sum(1) / mask[:, 1:].sum(1)
        return scores.reshape(-1, 2).argmax(1)

    @torch.no_grad()
    def evaluate(split):
        model.eval()
        predictions, truth = [], []
        loss_sum = 0.0
        for texts, y in DataLoader(dataset[split], batch_size=args.batch, collate_fn=collate):
            prediction = run_batch(texts, torch.tensor(y, device="cuda"), False)
            if enc:
                prediction, loss = prediction
                loss_sum += loss.item()
            predictions.extend(prediction.tolist())
            truth.extend(y)
        if split == "test":
            from sklearn.metrics import confusion_matrix
            (out / "paired_test_confusion.json").write_text(json.dumps(confusion_matrix(truth, predictions, labels=[0,1]).tolist()))
        return f1_score(truth, predictions, average="weighted"), loss_sum / len(truth) if enc else None

    expected=json.loads((out/"result.json").read_text())
    validation=evaluate("validation")[0]
    assert abs(validation-expected["validation_weighted_f1"])<1e-7
    result=dict(dataset=args.dataset,method=args.method,draw_seed=args.draw_seed,
                validation_weighted_f1=validation,test_weighted_f1=evaluate("test")[0],
                best_epoch=expected["best_epoch"])
    (out/"paired_test.json").write_text(json.dumps(result,indent=2))
    print(result,flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["enc", "ar", "ar-pseudo"], required=True)
    parser.add_argument("--layers", type=int, choices=[6, 12], required=True)
    parser.add_argument("--samples", type=int, choices=[16, 256, 1024, 4096], required=True)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--dataset", choices=["rt", "imdb"], required=True)
    parser.add_argument("--output", default="results")
    parser.add_argument("--draw-seed",type=int,required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-busy", action="store_true")
    args = parser.parse_args()
    train(args)
