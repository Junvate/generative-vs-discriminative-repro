"""Combine completed RT runs by layer, sample count and paired seed. No model weights needed."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from protocol import ROOT, group_path, groups, id_hash, read, table
from report import collect, csv_rows

KEY = ("layers", "samples", "seed", "name")
SCORES = ("f1", "accuracy", "auc", "ce", "confidence", "ece10", "brier", "positive_rate",
          "epoch", "epochs_run", "seconds", "peak_mib")


def arguments(parser):
    parser.add_argument("runs", type=Path, nargs="+", help="Directories containing run.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expect-seeds", type=int, nargs="+", help="Require these seeds in every cell")
    parser.add_argument("--plot", action="store_true")


def grouped(rows, keys):
    bins = defaultdict(list)
    for row in rows:
        bins[tuple(row[k] for k in keys)].append(row)
    for key, sub in sorted(bins.items()):
        yield dict(zip(keys, key)), sub


def aggregate(rows, keys, fields):
    """Means of seed-level metrics. Do not pool predictions or fill missing metrics with zero."""
    results = []
    for key, sub in grouped(rows, keys):
        item = dict(key, seeds=len(sub), seed_ids=" ".join(str(x) for x in sorted(r["seed"] for r in sub)))
        for field in fields:
            values = [r[field] for r in sub if r[field] is not None]
            item[field] = mean(values) if values else None
            item[field + "_sd"] = stdev(values) if len(values) > 1 else None
        results.append(item)
    return results


def load_runs(paths, split, expected=None):
    """Reuse seed 100 from the original RT-6 run. Keep incompatible protocols separate."""
    rows, ids, seen, manifests = [], {}, set(), []
    setup = labels = new_code = None
    for path in paths:
        cfg = read(path / "run.json")
        marker = "TRAIN_DONE" if split == "validation" else "TEST_DONE"
        if not (path / marker).is_file():
            raise ValueError(f"{path}: missing {marker}")
        layers = cfg["layers"]
        if (cfg["dataset"] != "rt" or layers not in (6, 12) or cfg["heads"] != layers
                or cfg["hidden"] != layers * 64):
            raise ValueError(f"Inconsistent architecture in {path}")
        if cfg.get("sampling") != "paired":
            if cfg.get("sample_seed") != 100 or cfg["seeds"] != [100] or layers != 6:
                raise ValueError(f"{path}: fixed-subset runs with seeds other than 100 are not paired")
        else:
            if new_code is not None and cfg["code"] != new_code:
                raise ValueError("Different training code in paired runs")
            new_code = cfg["code"]
        current = {k: cfg[k] for k in ("batch", "lr", "spt_lr", "spt_schedule", "mask_rate",
                   "ffn", "precision", "files", "versions", "device", "smoke", "jobs")}
        if split == "test":
            current["test"] = read(path / "test_input.json")
        if setup is not None and current != setup:
            different = [k for k in current if current[k] != setup[k]]
            raise ValueError(f"Different run settings in {path}: {different}")
        setup = current
        for seed, n in groups(cfg):
            group = group_path(path, seed, n)
            subset = read(group / "train_ids.json")
            if ids.setdefault((seed, n), subset) != subset:
                raise ValueError(f"Different subsets at seed {seed}, N={n}")
            pred = csv_rows(group / cfg["jobs"][0]["name"] / f"{split}.csv")
            truth = [(r["id"], r["label"]) for r in pred]
            if labels is not None and labels != truth:
                raise ValueError("Evaluation IDs or labels differ between runs")
            labels = truth
        for row in collect(path, split):
            key = tuple(row[k] for k in KEY)
            if key in seen:
                raise ValueError(f"Duplicate condition {key}. Supply each result only once")
            seen.add(key)
            if row["sample_seed"] != row["seed"]:
                raise ValueError(f"Sampling seed mismatch: {key}")
            rows.append(dict(row, run=str(path), split=split))
        manifests.append(dict(path=str(path), layers=layers, seeds=cfg["seeds"], samples=cfg["sizes"],
                              sampling=cfg.get("sampling", "legacy-100"), smoke=cfg["smoke"]))
    for (seed, n), subset in ids.items():
        for (other, m), ref in ids.items():
            if seed == other and m > n and subset != ref[:n]:
                raise ValueError(f"Samples not nested at seed {seed}")
            if seed != other and m == n and subset == ref:
                raise ValueError(f"Same training IDs at seeds {seed} and {other}")
    for key, sub in grouped(rows, ("layers", "samples", "name")):
        seeds = sorted(r["seed"] for r in sub)
        if expected is None:
            expected = seeds
        if seeds != sorted(expected):
            raise ValueError(f"Unexpected seed set at {key}: {seeds}, expected {sorted(expected)}")
    return sorted(rows, key=lambda r: tuple(r[k] for k in KEY)), manifests


def contrasts(rows):
    """Subtract within the same training subset before averaging over seeds."""
    result = []
    for key, block in grouped(rows, ("layers", "samples", "seed")):
        f = {(r["policy"], r["pooling"], r["pre"]): r["f1"] for r in block}

        def emit(label, delta):
            result.append(dict(key, comparison=label, delta_pp=100*delta))

        for rule, pool, pre in sorted(f):
            value = f[rule, pool, pre]
            if pool == "mean":
                emit(f"mean-cls_{rule}_p{pre}", value - f[rule, "cls", pre])
            if pre:
                gain = value - f[rule, pool, 0]
                emit(f"spt{pre}-none_{pool}", gain)
                if pool == "mean":
                    emit(f"interaction_p{pre}", gain - (f[rule, "cls", pre] - f[rule, "cls", 0]))
                    if ("early", "cls", 0) in f:
                        emit(f"joint_p{pre}-early_cls", value - f["early", "cls", 0])
            elif rule == "fixed" and ("early", pool, 0) in f:
                emit(f"fixed-early_{pool}", value - f["early", pool, 0])
    return result


def reference_comparison(rows, path, split):
    """Use matching seeds and sample IDs only. Never subtract single-seed history from a 3-seed mean."""
    field = "validation_f1" if split == "validation" else "selected_test_f1"
    refs = defaultdict(list)
    for ref in csv_rows(path):
        if ref["dataset"] == "rt":
            key = tuple(int(ref[k]) for k in ("layers", "samples", "seed"))
            refs[key].append(ref)
    result = []
    for r in rows:
        for ref in refs[tuple(r[k] for k in KEY[:3])]:
            source = ROOT / ref["checkpoint_directory"] / "train_ids.json"
            if id_hash(read(source)) != r["train_id_sha256"]:
                raise ValueError(f"Unpaired reference IDs: {source}")
            score = float(ref[field])
            result.append(dict(layers=r["layers"], samples=r["samples"], seed=r["seed"], name=r["name"],
                               reference=ref["method"], split=split, f1=r["f1"], reference_f1=score,
                               delta_pp=100*(r["f1"]-score)))
    if not result:
        raise ValueError("No matching seed, layer and size in the reference CSV")
    return result


def analyze(paths, out, split="validation", expected=None, reference=None, plot=False):
    from protocol import save
    rows, sources = load_runs(paths, split, expected)
    means = aggregate(rows, ("layers", "samples", "name"), SCORES)
    paired = contrasts(rows)
    summary = aggregate(paired, ("layers", "samples", "comparison"), ("delta_pp",))
    for r, (_, sub) in zip(summary, grouped(paired, ("layers", "samples", "comparison"))):
        r["wins"] = sum(x["delta_pp"] > 0 for x in sub)
    scale = []
    for key, sub in grouped(rows, ("samples", "seed", "name")):
        scores = {r["layers"]: r["f1"] for r in sub}
        if 6 in scores and 12 in scores:
            scale.append(dict(key, rt6=scores[6], rt12=scores[12], delta_pp=100*(scores[12]-scores[6])))
    # Equal weight for each N, then average the within-seed summaries.
    overall = []
    for key, sub in grouped(rows, ("layers", "seed", "name")):
        overall.append(dict(key, sizes=" ".join(str(r["samples"]) for r in sub),
                            **{k: mean(r[k] for r in sub) for k in SCORES[:8]}))
    files = {"per_seed": rows, "means": means, "contrasts_per_seed": paired, "contrasts": summary,
             "overall": aggregate(overall, ("layers", "name", "sizes"), SCORES[:8])}
    if scale:
        files["scale_per_seed"] = scale
        files["scale"] = aggregate(scale, ("samples", "name"), ("delta_pp",))
    if reference:
        files["reference"] = reference_comparison(rows, reference, split)
    dest = out / split
    dest.mkdir(exist_ok=True, parents=True)
    save(dest / "inputs.json", dict(split=split, runs=sources, outputs=sorted(files)))
    for name, records in files.items():
        table(dest / f"{name}.csv", records)
    print(f"{split}: {len(rows)} verified jobs, {len(means)} means, {len(summary)} contrasts -> {dest}")
    if plot:
        draw(means, summary, split, dest)
    return files


def draw(means, effects, split, dest):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    layers = sorted({r["layers"] for r in means})
    fig, axes = plt.subplots(len(layers), 2, figsize=(13, 4.2*len(layers)), squeeze=False)
    colors = {"cls": "#445D92", "mean": "#058370"}
    for layer, (left, right) in zip(layers, axes):
        block = [r for r in means if r["layers"] == layer]
        sizes = sorted({r["samples"] for r in block})
        smoke = sizes == [32]
        milestone = 1 if smoke else 5
        for info, sub in grouped(block, ("name",)):
            name = info["name"]
            policy, pool, pre = name.split("-")
            if int(pre[1:]) not in (0, milestone):
                continue
            sub.sort(key=lambda r: r["samples"])
            offset = {"early": -0.055, "fixed": 0 if pre == "p0" else .055}[policy]
            x = [sizes.index(r["samples"]) + offset + (.012 if pool == "mean" else -.012) for r in sub]
            style = "--" if policy == "early" else ":" if pre != "p0" else "-"
            left.errorbar(x, [100*r["f1"] for r in sub], [100*(r["f1_sd"] or 0) for r in sub],
                          label=name, marker="o", ls=style, color=colors[pool], capsize=3)
        for i, (label, name) in enumerate([("Early", "mean-cls_early_p0"),
                                            ("Fixed", "mean-cls_fixed_p0"),
                                            (f"Fixed + SPT {milestone}", f"mean-cls_fixed_p{milestone}")]):
            sub = [r for r in effects if r["layers"] == layer and r["comparison"] == name]
            if sub:
                right.bar([sizes.index(r["samples"])+(i-1)*.23 for r in sub], [r["delta_pp"] for r in sub],
                          width=.22, label=label, yerr=[r["delta_pp_sd"] or 0 for r in sub],
                          color=["#7E9CB7", "#007868", "#CC7A3B"][i], capsize=3)
        right.axhline(0, lw=.8, color="#505A66")
        for ax, title in [(left, "Weighted F1 (%)"), (right, "Mean minus CLS (pp)")]:
            ax.set_title(f"RT-{layer}   |   {title}", loc="left", weight="bold")
            ax.set_xticks(range(len(sizes)), [f"{n:,}" for n in sizes])
            ax.set_xlabel("Training samples")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=.18)
            ax.set_axisbelow(True)
            ax.legend(frameon=False, fontsize=8, ncol=2)
    title = "Smoke test" if smoke else split.title()
    fig.suptitle(f"{title}   /   p0 and p{milestone} if available   /   mean and sample SD")
    fig.tight_layout()
    for ext in ("svg", "png"):
        fig.savefig(dest / f"comparison.{ext}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--reference", type=Path, help="Reference CSV with the repository's column names")
    args = parser.parse_args()
    analyze(args.runs, args.out, args.split, args.expect_seeds, args.reference, args.plot)
