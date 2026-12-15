"""One worker owns a (training seed, sample count) pair. Launch via run.py."""
import argparse
import csv
import gc
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from model import (Corpus, backbone, classifier, evaluate, fingerprint, loss_for,
                   masked_model, transfer)
from protocol import BATCH, check_ids, group_path, read, sample_ids, save, sha, table


def weights(path, state):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(state, tmp)
    tmp.replace(path)
    return sha(path)


def load(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Weight checksum mismatch: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def copy_cpu(model):
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def fit(model, data, cfg, ids, seed, device, dest, job=None):
    """job=None is the single shared SPT trajectory. Each classifier starts a fresh optimizer."""
    pretrain = job is None
    epochs = max(cfg["milestones"]) if pretrain else job["epochs"]
    horizon = cfg["spt_schedule"] if pretrain else epochs
    lr = cfg["spt_lr"] if pretrain else cfg["lr"]
    pool = None if pretrain else job["pooling"]
    rng = torch.Generator().manual_seed(seed + 123)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.)
    loader = DataLoader(ids, batch_size=BATCH, shuffle=True, collate_fn=list)
    schedule = get_linear_schedule_with_warmup(opt, 0, horizon * len(loader))
    best, snapshots, step = None, {}, 0
    start = time.monotonic()
    with (dest / "history.csv").open("w", newline="", encoding="utf-8") as log:
        for epoch in range(1, epochs + 1):
            model.train()
            total = count = 0
            # Keep the old MLM shuffle and masking stream. Use the A800 DataLoader for ENC.
            if pretrain:
                order = ids.copy()
                random.Random(seed * 100000 + epoch).shuffle(order)
                batches = (order[i:i+BATCH] for i in range(0, len(ids), BATCH))
            else:
                batches = loader
            for batch in batches:
                opt.zero_grad(set_to_none=True)
                loss, num = loss_for(model, data, batch, device, pool, rng, cfg["mask_rate"])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at {dest}, step {step}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                schedule.step()
                total += loss.item() * num
                count += num
                step += 1
            record = dict(epoch=epoch, steps=step, train_loss=total/count, targets=count,
                          lr_after=schedule.get_last_lr()[0])
            if pretrain and epoch in cfg["milestones"]:
                state = backbone(model)
                snapshots[str(epoch)] = dict(backbone_sha256=fingerprint(state),
                    file_sha256=weights(dest / f"encoder-{epoch}.pt", state))
            if not pretrain:
                scores, rows = evaluate(model, data, data.valid, device, pool)
                record.update(scores)
                if best is None or scores["ce"] < best["ce"]:
                    best = dict(epoch=epoch, **scores)
                    if job["selection"] == "min_ce":
                        best_weights, best_rows = copy_cpu(model), rows
            if epoch == 1:
                writer = csv.DictWriter(log, fieldnames=list(record))
                writer.writeheader()
            writer.writerow(record)
            log.flush()
            score = "" if pretrain else f" val_f1={scores['f1']:.5f} ce={scores['ce']:.5f}"
            print(f"{dest.name} {epoch}/{epochs} steps={step} loss={total/count:.5f}{score}", flush=True)
            if not pretrain and job["patience"] and epoch - best["epoch"] >= job["patience"]:
                break
    if step != epoch * len(loader):
        raise ValueError("Incorrect update count")
    result = dict(epochs_run=epoch, steps=step, seconds=time.monotonic()-start,
                  peak_mib=torch.cuda.max_memory_allocated()/2**20 if device == "cuda" else None)
    if pretrain:
        return dict(**result, snapshots=snapshots)
    last = dict(epoch=epoch, **scores)
    if job["selection"] == "min_ce":
        selected, state, rows = best, best_weights, best_rows
    else:
        selected, state = last, copy_cpu(model)
    digest = weights(dest / "selected.pt", state)
    table(dest / "validation.csv", rows)
    return dict(**result, selected=selected, last=last, min_ce=best, file_sha256=digest)


def pretrain_once(data, cfg, ids, seed, device, dest):
    dest.mkdir(exist_ok=True)
    output = dest / "result.json"
    if output.exists():
        result = read(output)
        for epoch in cfg["milestones"]:
            snap = result["snapshots"][str(epoch)]
            if sha(dest / f"encoder-{epoch}.pt") != snap["file_sha256"]:
                raise ValueError("Corrupt SPT snapshot, use a new output directory")
        if not (dest / "history.csv").is_file():
            raise FileNotFoundError(dest / "history.csv")
        print("SKIP pretrain", flush=True)
        return result
    base = classifier(data.config, seed)
    initial = fingerprint(backbone(base))
    model = masked_model(data.config, base, seed)
    del base
    if fingerprint(backbone(model)) != initial:
        raise ValueError("Pretraining initialization differs from the paired baseline")
    result = fit(model, data, cfg, ids, seed, device, dest)
    result.update(initial_sha256=initial)
    save(output, result)
    return result


def verify_selected(model, data, job, dest, result, device):
    model.load_state_dict(load(dest / "selected.pt", result["file_sha256"]))
    model.to(device)
    scores, _ = evaluate(model, data, data.valid, device, job["pooling"])
    for key in ("f1", "accuracy", "positive_rate", "ce"):
        if abs(scores[key] - result["selected"][key]) > 1e-6:
            raise ValueError(f"Reloaded validation {key} differs: {dest}")


def supervise(data, cfg, ids, seed, device, base, pre, job):
    dest = base / job["name"]
    dest.mkdir(exist_ok=True)
    output = dest / "result.json"
    if output.exists():
        result = read(output)
        if (result["job"] != job or sha(dest / "selected.pt") != result["file_sha256"]
                or any(not (dest / f).is_file() for f in ("validation.csv", "history.csv"))):
            raise ValueError(f"Incomplete or inconsistent completed job: {dest}")
        print("SKIP", dest.name, flush=True)
        return
    model = classifier(data.config, seed)
    initial = fingerprint(backbone(model))
    source = initial
    if job["pre"]:
        epoch = str(job["pre"])
        snap = pre["snapshots"][epoch]
        state = load(base / "pretrain" / f"encoder-{epoch}.pt", snap["file_sha256"])
        transfer(model, state)
        del state
        source = fingerprint(backbone(model))
        if initial != pre["initial_sha256"] or source != snap["backbone_sha256"] or source == initial:
            raise ValueError("Incorrect transfer from SPT")
    result = fit(model, data, cfg, ids, seed, device, dest, job)
    result.update(job=job, seed=seed, samples=len(ids), initial_sha256=initial, source_sha256=source)
    if cfg["smoke"]:
        verify_selected(model, data, job, dest, result, device)
    save(output, result)
    print("DONE", dest.name, result["selected"], flush=True)


def evaluate_test(data, job, dest, seed, device):
    result = read(dest / "result.json")
    target = dest / "test.json"
    if result["job"] != job or result["seed"] != seed:
        raise ValueError(f"Wrong evaluation configuration: {dest}")
    if target.exists():
        if read(target)["file_sha256"] != result["file_sha256"] or not (dest / "test.csv").exists():
            raise ValueError(f"Inconsistent test artifacts: {dest}")
        print("SKIP test", dest.name, flush=True)
        return
    model = classifier(data.config, seed)
    verify_selected(model, data, job, dest, result, device)
    scores, rows = evaluate(model, data, data.test, device, job["pooling"])
    table(dest / "test.csv", rows)
    save(target, dict(**scores, file_sha256=result["file_sha256"], epoch=result["selected"]["epoch"]))
    print("TEST", dest.name, scores, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("seed", type=int)
    parser.add_argument("samples", type=int)
    parser.add_argument("stage", choices=("train", "test"))
    args = parser.parse_args()
    cfg = read(args.out / "run.json")
    if args.stage == "test" and (cfg["smoke"] or not (args.out / "TRAIN_DONE").exists()):
        raise ValueError("Testing requires a completed formal run")
    device = cfg["device"]
    if device == "cuda" and torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one GPU per worker")
    torch.set_float32_matmul_precision("highest")
    data = Corpus(args.assets, cfg["smoke"], test=args.stage == "test", layers=cfg["layers"])
    seed, n = args.seed, args.samples
    base = group_path(args.out, seed, n)
    base.mkdir(exist_ok=True, parents=True)
    ids_file = base / "train_ids.json"
    if args.stage == "test":
        check_ids(cfg, seed, n, read(ids_file))
        for job in cfg["jobs"]:
            evaluate_test(data, job, base / job["name"], seed, device)
        return
    ids = sample_ids([data.train[i][1] for i in range(len(data.train))], seed, n)
    check_ids(cfg, seed, n, ids)
    if ids_file.exists() and read(ids_file) != ids:
        raise ValueError("Inconsistent sample IDs")
    if len(ids) != n or sum(data.train[i][1] for i in ids) != n//2:
        raise ValueError("Expected a balanced subset")
    save(ids_file, ids)
    pre = None
    for job in cfg["jobs"]:
        gc.collect()
        if job["pre"] and pre is None:
            pre = pretrain_once(data, cfg, ids, seed, device, base / "pretrain")
        supervise(data, cfg, ids, seed, device, base, pre, job)


if __name__ == "__main__":
    main()
