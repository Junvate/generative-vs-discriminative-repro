import argparse
import csv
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
    dataset = load_dataset("parquet", data_files={split: f"assets/imdb/{split}.parquet"
                                                 for split in ("train", "test")})
    assert [len(dataset[k]) for k in ("train", "test")] == [25000, 25000]
    rng = random.Random(args.seed)
    groups = [[i for i, value in enumerate(dataset["train"]["label"]) if value == label]
              for label in range(2)]
    assert [len(group) for group in groups] == [12500, 12500]
    for group in groups:
        rng.shuffle(group)
    validation_ids = [idx for pair in zip(*(g[:1250] for g in groups)) for idx in pair]
    ids = [idx for pair in zip(*(g[1250:] for g in groups)) for idx in pair][:args.samples]
    assert len(ids) == args.samples and not set(ids).intersection(validation_ids)
    dataset["validation"] = dataset["train"].select(validation_ids)
    out = Path(args.output) / f"{args.method}-{args.layers}-{args.samples}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    (out / "train_ids.json").write_text(json.dumps(ids))
    (out / "validation_ids.json").write_text(json.dumps(validation_ids))
    enc = args.method == "enc"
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
    model.to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5 if enc else 1e-5, weight_decay=0.01)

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
            return F.cross_entropy(logits, target) if training else logits.argmax(1)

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
        for texts, y in DataLoader(dataset[split], batch_size=args.batch, collate_fn=collate):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                predictions.extend(run_batch(texts, torch.tensor(y, device="cuda"), False).tolist())
            truth.extend(y)
        return f1_score(truth, predictions, average="weighted")

    loader = DataLoader(dataset["train"].select(ids), batch_size=args.batch,
                        shuffle=True, collate_fn=collate)
    best, best_epoch = -1, 0
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    with (out / "validation.csv").open("w") as log:
        writer = csv.writer(log)
        writer.writerow(["epoch", "weighted_f1"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            for texts, y in loader:
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = run_batch(texts, torch.tensor(y, device="cuda"), True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            score = evaluate("validation")
            writer.writerow([epoch, score])
            log.flush()
            print(f"{args.method} L{args.layers} N{args.samples} epoch={epoch} val_f1={score:.5f}", flush=True)
            if score > best:
                best, best_epoch = score, epoch
                torch.save(model.state_dict(), out / "best.pt")
            if epoch - best_epoch >= args.patience:
                break
    duration = time.monotonic() - start
    peak = torch.cuda.max_memory_allocated() / 2**20
    model.load_state_dict(torch.load(out / "best.pt", map_location="cpu", weights_only=True))
    test = evaluate("test") if not args.smoke else None
    result = dict(dataset="imdb", method=args.method, layers=args.layers, samples=args.samples, seed=args.seed,
                  best_epoch=best_epoch, validation_weighted_f1=best, test_weighted_f1=test,
                  train_seconds=duration, peak_allocated_mib=peak)
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["enc", "ar", "ar-pseudo"], required=True)
    parser.add_argument("--layers", type=int, choices=[6, 12], required=True)
    parser.add_argument("--samples", type=int, choices=[16, 256, 1024, 4096], required=True)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--output", default="results")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    train(args)
