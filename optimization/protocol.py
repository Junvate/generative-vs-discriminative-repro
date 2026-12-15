"""Shared, offline RT-6 experiment design. Planning and reporting need only Python."""
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BATCH = 16
SIZES = (256, 1024, 4096)
SWEEP = (1, 5, 10, 20, 50, 100, 200)
ID_SHA = {
    256: "ac7df7aac7f8ba563d31ddf0351d1c98e7571ac814fbb90f9552e518d1b0c885",
    1024: "98d93a4b85dc69a5a86bc3a208aa21dd4180a576ec6fe2c9f8a03dc51cbed39d",
    4096: "b6bec7e1828fdaca54e6e93909ed9d109fed8e83702b3d1758a804e54f9b7125",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def table(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def sha(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def ids_for(n):
    size = 256 if n == 32 else n
    path = ROOT / f"aligned/enc6_review/lr1e-5/rt/enc-6-{size}/train_ids.json"
    ids = read(path)
    digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    if digest != ID_SHA[size] or len(ids) != len(set(ids)) or len(ids) != size:
        raise ValueError(f"Training IDs do not match the seed-100 reference: {path}")
    return ids[:n]


def verify_assets(assets, test=False):
    expected = {}
    for line in (ROOT / "assets.sha256").read_text(encoding="utf-8").splitlines():
        digest, name = line.split()
        expected[name.removeprefix("assets/")] = digest
    names = ["bert-base-uncased/tokenizer.json", "bert-base-uncased/config.json",
             "rt/train.parquet", "rt/validation.parquet"]
    if test:
        names.append("rt/test.parquet")
    for name in names:
        if sha(assets / name) != expected[name]:
            raise ValueError(f"SHA256 mismatch: {assets / name}")
    if any(ids_for(4096)[:n] != ids_for(n) for n in SIZES):
        raise ValueError("Training IDs must be nested")
    return {k: expected[k] for k in names}


def design(suite, sizes, seeds, epochs=None, smoke=False):
    if smoke:
        suite, sizes, seeds, epochs = "main", [32], [100], [1]
    elif suite == "pooling":
        if epochs is not None:
            raise ValueError("pooling has no SPT. Use main or spt with --spt-epochs")
        epochs = []
    elif epochs is None:
        epochs = list(SWEEP) if suite == "sweep" else [5]
    for name, values in [("samples", sizes), ("seeds", seeds), ("SPT epochs", epochs)]:
        if len(values) != len(set(values)):
            raise ValueError(f"Duplicate {name}")
    if any(not 0 <= s < 2**32 - 10000 for s in seeds) or any(not 1 <= e <= 200 for e in epochs):
        raise ValueError("Use nonnegative seeds and pretraining epochs between 1 and 200")
    jobs = []
    schedules = [("early", 0)] if suite in ("pooling", "main") else []
    schedules += [("fixed", e) for e in [0] + sorted(epochs)]
    for policy, pre in schedules:
        early = policy == "early"
        for pool in ("cls", "mean"):
            jobs.append(dict(name=f"{policy}-{pool}-p{pre}", pooling=pool, pre=pre,
                             policy=policy, epochs=(2 if early else 1) if smoke else (200 if early else 30),
                             patience=(1 if smoke else 10) if early else 0,
                             selection="min_ce" if early else "last"))
    return dict(dataset="rt", suite=suite, smoke=smoke, sizes=sorted(sizes), seeds=sorted(seeds),
                sample_seed=100, batch=BATCH, layers=6, heads=6, hidden=384, ffn=3072,
                precision="fp32", lr=1e-5, spt_lr=5e-5, mask_rate=0.15, spt_schedule=200,
                milestones=sorted(epochs), jobs=jobs)


def groups(cfg):
    return [(s, n) for n in reversed(cfg["sizes"]) for s in cfg["seeds"]]


def group_path(out, seed, n):
    return out / f"s{seed}" / f"n{n}"
