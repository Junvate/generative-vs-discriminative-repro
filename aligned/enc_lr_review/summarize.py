"""Summarize the six paired ENC reruns after final checkpoint verification."""
import csv
import json
from pathlib import Path

root = Path(__file__).resolve().parent
rows = []
for dataset in ("rt", "imdb"):
    for samples in (256, 1024, 4096):
        name = f"enc-12-{samples}"
        previous = root.parent / "results" / dataset / name
        revised = root / "lr1e-5" / dataset / name
        for manifest in ("train_ids.json", "validation_ids.json"):
            assert (previous / manifest).read_bytes() == (revised / manifest).read_bytes()
        old = json.loads((previous / "result.json").read_text())
        new = json.loads((revised / "verified.json").read_text())
        (tn, fp), (fn, tp) = new["test_confusion"]
        assert tn + fp == fn + tp == (533 if dataset == "rt" else 12500)
        rows.append(dict(dataset=dataset, samples=samples, original_test_f1=old["test_weighted_f1"],
                         revised_test_f1=new["test_weighted_f1"], validation_f1=new["validation_weighted_f1"],
                         predicted_negative=tn+fn, predicted_positive=tp+fp, true_negative=tn,
                         false_positive=fp, false_negative=fn, true_positive=tp, best_epoch=new["best_epoch"],
                         train_seconds=new["train_seconds"], peak_allocated_mib=new["peak_allocated_mib"],
                         learning_rate=new["learning_rate"], seed=new["seed"]))
with (root / "comparison.csv").open("w") as out:
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for row in rows:
    print(row["dataset"], row["samples"], f'{row["revised_test_f1"]:.4f}', row["predicted_negative"], row["predicted_positive"])
