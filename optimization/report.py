"""Verify exported predictions and compute paired deltas without importing torch."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev

from protocol import BATCH, group_path, groups, read, table


def metrics(rows):
    pairs = [(int(r["label"]), int(r["prediction"])) for r in rows]
    if not pairs or any(a not in (0, 1) or b not in (0, 1) for a, b in pairs):
        raise ValueError("Expected binary labels and predictions")
    n = len(pairs)
    f1 = 0.
    for c in (0, 1):
        support = sum(a == c for a, _ in pairs)
        predicted = sum(b == c for _, b in pairs)
        if support:
            f1 += 2 * pairs.count((c, c)) * support / (support + predicted)
    return dict(f1=f1 / n, accuracy=sum(a == b for a, b in pairs) / n,
                positive_rate=sum(b for _, b in pairs) / n)


def csv_rows(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def collect(out, split):
    cfg = read(out / "run.json")
    count = 32 if cfg["smoke"] else 1066
    rows, labels = [], None
    for seed, n in groups(cfg):
        base = group_path(out, seed, n)
        initial, sources = set(), {}
        if cfg["milestones"]:
            pre = read(base / "pretrain/result.json")
            initial.add(pre["initial_sha256"])
            sources = {int(k): v["backbone_sha256"] for k, v in pre["snapshots"].items()}
        for job in cfg["jobs"]:
            folder = base / job["name"]
            r = read(folder / "result.json")
            initial.add(r["initial_sha256"])
            source = sources[job["pre"]] if job["pre"] else r["initial_sha256"]
            if (r["job"] != job or seed != r["seed"] or n != r["samples"] or len(initial) != 1
                    or r["source_sha256"] != source or r["steps"] != r["epochs_run"] * n // BATCH):
                raise ValueError(f"Not a paired run: {folder}")
            history = csv_rows(folder / "history.csv")
            if len(history) != r["epochs_run"] or (not job["patience"] and len(history) != job["epochs"]):
                raise ValueError(f"Incomplete training history: {folder}")
            selected = min(history, key=lambda x: float(x["ce"])) if job["patience"] else history[-1]
            score = r["selected"] if split == "validation" else read(folder / "test.json")
            if int(selected["epoch"]) != score["epoch"] or (split == "test" and
                    r["file_sha256"] != score["file_sha256"]):
                raise ValueError(f"Incorrect checkpoint: {folder}")
            preds = csv_rows(folder / f"{split}.csv")
            ids = [(int(p["id"]), int(p["label"])) for p in preds]
            if labels is None:
                labels = ids
            if (len(set(i for i, _ in ids)) != count or len(preds) != count or ids != labels
                    or sum(k for _, k in ids) != count // 2):
                raise ValueError(f"Different prediction sets: {folder}")
            for key, value in metrics(preds).items():
                if not math.isclose(value, score[key], abs_tol=1e-9):
                    raise ValueError(f"Prediction mismatch for {key}: {folder}")
            rows.append(dict(samples=n, seed=seed, policy=job["policy"], pooling=job["pooling"],
                             pre=job["pre"], epoch=score["epoch"], epochs_run=r["epochs_run"],
                             f1=score["f1"], accuracy=score["accuracy"], ce=score["ce"],
                             positive_rate=score["positive_rate"], seconds=r["seconds"],
                             peak_mib=r["peak_mib"]))
    return rows


def summarize(out, split="validation", plot=False):
    rows = collect(out, split)
    index = {(r["samples"], r["seed"], r["policy"], r["pre"], r["pooling"]): r["f1"] for r in rows}
    grouped = {}
    for r in rows:
        n, seed, rule, e, pool = (r[k] for k in ("samples", "seed", "policy", "pre", "pooling"))
        r["vs_cls_pp"] = 100 * (r["f1"] - index[n, seed, rule, e, "cls"])
        r["vs_no_spt_pp"] = 100 * (r["f1"] - index[n, seed, rule, 0, pool])
        grouped.setdefault((n, rule, e, pool), []).append(r)
    avgs = []
    for (n, rule, e, pool), sub in sorted(grouped.items()):
        avgs.append(dict(samples=n, policy=rule, pre=e, pooling=pool, seeds=len(sub),
                         **{k: mean(r[k] for r in sub) for k in
                            ("f1", "accuracy", "ce", "positive_rate", "vs_cls_pp", "vs_no_spt_pp")},
                         f1_sd=stdev(r["f1"] for r in sub) if len(sub) > 1 else None))
    report = out / "report"
    report.mkdir(exist_ok=True)
    table(report / f"{split}_per_seed.csv", rows)
    table(report / f"{split}_means.csv", avgs)
    print(f"Verified {len(rows)} {split} results in {report}")
    if plot:
        draw(avgs, split, report)


def draw(avgs, split, report):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    sizes = sorted({r["samples"] for r in avgs})
    fig, axes = plt.subplots(1, len(sizes), figsize=(5 * len(sizes), 4), squeeze=False, sharey=True)
    for ax, n in zip(axes[0], sizes):
        block = [r for r in avgs if r["samples"] == n]
        ticks = list(dict.fromkeys((r["policy"], r["pre"]) for r in block))
        for pool, shift, color in [("cls", -.18, "#4C67A1"), ("mean", .18, "#007B69")]:
            part = [r for r in block if r["pooling"] == pool]
            ax.bar([i + shift for i in range(len(part))], [100*r["f1"] for r in part],
                   width=.36, color=color, label=pool.upper(), yerr=[100*(r["f1_sd"] or 0) for r in part])
        fixed_epochs = 1 if n == 32 else 30
        labels = ["Early" if rule == "early" else f"{fixed_epochs}/{e}" for rule, e in ticks]
        ax.set_xticks(range(len(ticks)), labels, rotation=30)
        ax.set_title("Smoke test only" if n == 32 else f"N = {n:,}   |   seeds = {block[0]['seeds']}")
        ax.set_ylim(0, 100)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("Early stopping or fixed epochs / SPT epochs")
    axes[0, 0].set_ylabel(f"{split.title()} weighted F1 (%)")
    axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(report / f"{split}.{ext}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    summarize(args.out, args.split, args.plot)
