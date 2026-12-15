"""Validation-only diagnostics for the same supervised run, from min CE to the last epoch."""
import argparse
import math
from pathlib import Path

from analyze import KEY, aggregate, arguments, grouped, load_runs
from protocol import group_path, save, table
from report import csv_rows

PROB = ("confidence", "ece10", "brier")


def trajectory(row):
    folder = group_path(Path(row["run"]), row["seed"], row["samples"]) / row["name"]
    key = {k: row[k] for k in KEY}
    result = []
    for rec in csv_rows(folder / "history.csv"):
        epoch = int(rec["epoch"])
        # Version 1 exported probabilities only for the selected checkpoint.
        prob = {k: float(rec[k]) if rec.get(k) else row[k] if epoch == row["epoch"] else None
                for k in PROB}
        values = {k: float(rec[k]) for k in ("train_loss", "ce", "f1", "accuracy", "positive_rate")}
        if not all(math.isfinite(x) for x in [*values.values(), *prob.values()] if x is not None):
            raise ValueError(f"Non-finite history at {folder}, epoch {epoch}")
        result.append(dict(key, epoch=epoch, selected=int(epoch == row["epoch"]),
                           steps=int(rec["steps"]), **values, **prob))
    return result


def diagnose(curve):
    best = min(curve, key=lambda r: r["ce"])
    last = curve[-1]
    selected, = [r for r in curve if r["selected"]]
    item = {k: best[k] for k in KEY}
    item.update(selected_epoch=selected["epoch"], min_ce_epoch=best["epoch"], last_epoch=last["epoch"],
                epochs_after_min=last["epoch"] - best["epoch"])
    for k in ("train_loss", "ce", "f1", "accuracy", "positive_rate", *PROB):
        a, b = best[k], last[k]
        item["min_" + k] = a
        item["last_" + k] = b
        rate = k in ("f1", "accuracy", "positive_rate", "confidence", "ece10")
        item["delta_" + k + ("_pp" if rate else "")] = (
            None if a is None or b is None else (b - a) * (100 if rate else 1))
    item["last_val_minus_train"] = last["ce"] - last["train_loss"]
    item["train_down_val_up"] = int(item["delta_train_loss"] < 0 and item["delta_ce"] > 0)
    return item


def overfit(paths, out, expected=None, plot=False):
    rows, sources = load_runs(paths, "validation", expected)
    curves, items = [], []
    for row in rows:
        history = trajectory(row)
        curves.extend(history)
        items.append(diagnose(history))
    fields = [k for k in items[0] if k not in KEY and k != "train_down_val_up"]
    by = ("layers", "samples", "name")
    summary = aggregate(items, by, fields)
    for r, (_, sub) in zip(summary, grouped(items, by)):
        r["train_down_val_up_count"] = sum(t["train_down_val_up"] for t in sub)
        r["calibration_pairs"] = sum(t["delta_ece10_pp"] is not None for t in sub)
        # Use the same support for both ends of a calibration comparison.
        both = [t for t in sub if t["delta_ece10_pp"] is not None]
        cols = [prefix + k for k in PROB for prefix in ("min_", "last_")]
        paired = aggregate(both, by, cols)[0] if both else {}
        for col in cols:
            r[col] = paired.get(col)
            r[col + "_sd"] = paired.get(col + "_sd")
    dest = out / "overfit"
    dest.mkdir(exist_ok=True, parents=True)
    save(dest / "inputs.json", dict(split="validation", runs=sources))
    table(dest / "curves.csv", curves)
    table(dest / "per_seed.csv", items)
    table(dest / "means.csv", summary)
    print(f"Validation only: {len(items)} supervised fits, {len(curves)} epochs -> {dest}")
    if plot:
        draw(curves, dest)
    return items, summary


def draw(curves, dest):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    # One trace per seed; no averaging after an early-stopped run has ended.
    colors = ("#295892", "#C36531", "#007A69", "#9261A1", "#C29529")
    for key, block in grouped(curves, ("layers", "samples")):
        names = sorted({r["name"] for r in block},
                       key=lambda s: (s.split("-")[0], int(s.split("-p")[-1]), s.split("-")[1]))
        seeds = sorted({r["seed"] for r in block})
        palette = {s: colors[i % len(colors)] for i, s in enumerate(seeds)}
        for first in range(0, len(names), 6):
            page = names[first:first+6]
            fig, axes = plt.subplots(len(page), 3, figsize=(12, 1.8*len(page)+1.6), squeeze=False)
            for col, label in enumerate(("Train CE (online)", "Validation CE", "Validation F1 (%)")):
                axes[0, col].set_title(label, weight="bold")
            for i, name in enumerate(page):
                axes[i, 0].set_ylabel(name, fontsize=9)
                for _, seq in grouped([r for r in block if r["name"] == name], ("seed",)):
                    color = palette[seq[0]["seed"]]
                    x = [r["epoch"] for r in seq]
                    best = min(seq, key=lambda r: r["ce"])
                    for j, metric in enumerate(("train_loss", "ce", "f1")):
                        ax = axes[i, j]
                        factor = 100 if metric == "f1" else 1
                        y = [r[metric]*factor for r in seq]
                        ax.plot(x, y, color=color, alpha=.8, lw=1.35)
                        ax.scatter(best["epoch"], best[metric]*factor, marker="o", s=25,
                                   facecolor="white", edgecolor=color, zorder=3)
                        ax.scatter(x[-1], y[-1], marker="x", color=color, s=30, zorder=4)
                for ax in axes[i]:
                    ax.spines[["top", "right"]].set_visible(False)
                    ax.grid(axis="y", alpha=.18)
                    if key["samples"] == 32:
                        ax.set_xticks([1, 2] if name.startswith("early") else [1])
            for ax in axes[-1]:
                ax.set_xlabel("Supervised epoch")
            title = "Smoke test" if key["samples"] == 32 else "Validation"
            fig.suptitle(f"{title}    /    RT-{key['layers']}    /    N = {key['samples']:,}", y=.99)
            legend = [Line2D([], [], color=palette[s], label=f"Seed {s}") for s in seeds]
            legend += [Line2D([], [], color="#34475A", marker=m, ls="none", mfc="white", label=t)
                       for m,t in [("o","Minimum validation CE"), ("x","Last epoch")]]
            fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5,.969), ncol=5, frameon=False)
            fig.tight_layout(rect=(0,0,1,.945))
            for ext in ("png", "svg"):
                fig.savefig(dest / f"rt{key['layers']}-n{key['samples']}-{first//6+1}.{ext}", dpi=160)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    args = parser.parse_args()
    overfit(args.runs, args.out, args.expect_seeds, args.plot)
