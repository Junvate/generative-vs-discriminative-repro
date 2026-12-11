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
    assert args.dataset == "imdb" and args.method == "ar" and args.seed == 100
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
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2))
    (out / "train_ids.json").write_text(json.dumps(ids))
    (out / "validation_ids.json").write_text(json.dumps(validation_ids))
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
            (out / "test_confusion.json").write_text(json.dumps(confusion_matrix(truth, predictions, labels=[0,1]).tolist()))
        return f1_score(truth, predictions, average="weighted"), loss_sum / len(truth) if enc else None

    loader = DataLoader(dataset["train"].select(ids), batch_size=args.batch,
                        shuffle=True, collate_fn=collate)
    if enc:
        from transformers import get_linear_schedule_with_warmup
        scheduler = get_linear_schedule_with_warmup(optimizer, 0, args.epochs * len(loader))
    best, best_epoch, early_best, stale = float("-inf"), 0, float("-inf"), 0
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    with (out / "validation.csv").open("w") as log:
        writer = csv.writer(log)
        writer.writerow(["epoch", "weighted_f1", "loss"])
        for epoch in range(1, 31):  # Prespecified 30-epoch validation-only sample sensitivity.
            model.train()
            for texts, y in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = run_batch(texts, torch.tensor(y, device="cuda"), True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if enc:
                    scheduler.step()
            score, val_loss = evaluate("validation")
            objective = -val_loss if enc else score
            writer.writerow([epoch, score, val_loss])
            log.flush()
            print(f"{args.method} L{args.layers} N{args.samples} epoch={epoch} val_f1={score:.5f}", flush=True)
            if objective > best:
                best, best_epoch, best_f1 = objective, epoch, score
                torch.save(model.state_dict(), out / "best.pt")
            if objective > early_best + (0.0 if enc else 0.001):
                early_best, stale = objective, 0
            else:
                stale += 1
            if stale >= args.patience:
                break
    duration = time.monotonic() - start
    peak = torch.cuda.max_memory_allocated() / 2**20
    model.load_state_dict(torch.load(out / "best.pt", map_location="cpu", weights_only=True))
    test = None  # Training subset sensitivity: validation only.
    result = dict(dataset=args.dataset, method=args.method, layers=args.layers, samples=args.samples, seed=args.seed,
                  best_epoch=best_epoch, validation_weighted_f1=best_f1, test_weighted_f1=test,
                  train_seconds=duration, peak_allocated_mib=peak)
    temporary_result = out / "result.json.tmp"
    temporary_result.write_text(json.dumps(result, indent=2) + "\n")
    temporary_result.replace(out / "result.json")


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
    skip_busy = vars(args).pop("skip_busy")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    name = f"{args.method}-{args.layers}-{args.samples}"
    run_dir = output / name
    lock_dir = output / ".locks"
    lock_dir.mkdir(exist_ok=True)
    with (lock_dir / name).open("a") as lock:
        mode = fcntl.LOCK_EX | (fcntl.LOCK_NB if skip_busy else 0)
        try:
            fcntl.flock(lock, mode)
        except BlockingIOError:
            raise SystemExit(75) from None
        if (run_dir / "result.json").is_file():
            raise SystemExit(0)
        # Older workers opened their run directories before locking was introduced.
        if skip_busy and run_dir.exists():
            raise SystemExit(75)
        train(args)
