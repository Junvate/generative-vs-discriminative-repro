from pathlib import Path
import csv, json, zipfile
root=Path("aligned/ranking_review")
rows=list(csv.DictReader((root/"review.csv").open()))
assert len(rows)==12
assert len({(r["dataset"],r["method"],r["training_seed"]) for r in rows})==12
for r in rows:
    assert 0<=float(r["test_weighted_f1"])<=1
for seed in (101,102):
    assert (root/f"positions_{seed}_test.json").is_file()
for s in (79140,24561,54641):
    paired=[root/f"draw-{s}"/f"{m}-12-256" for m in ("enc","ar")]
    for p in paired: assert (p/"result.json").is_file()
    assert (paired[0]/"train_ids.json").read_bytes()==(paired[1]/"train_ids.json").read_bytes()
for b in (16,32):
    assert (root/f"enc30-b{b}/enc-12-256/result.json").is_file()
dest=root/"ranking_review.zip"
with zipfile.ZipFile(dest.with_suffix(".tmp"),"w",zipfile.ZIP_DEFLATED) as z:
    for p in sorted(root.rglob("*")):
        if p.suffix in (".md",".csv",".py",".sh",".json") and p.is_file(): z.write(p,p.relative_to(root))
    for p in ("requirements.lock","upstream-commit.txt"):
        z.write(p)
dest.with_suffix(".tmp").replace(dest)
