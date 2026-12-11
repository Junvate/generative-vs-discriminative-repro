from pathlib import Path
import json, zipfile
base=Path("aligned/final_review")
rows=[json.loads(p.read_text()) for p in sorted((base/"records").glob("*.json"))]
assert len(rows)==36
files=set()
for item in rows:
    d=Path(item["source"])
    original=Path("aligned/results")/item["dataset"]/d.name
    for run in (original,d):
        files.update(p for p in run.iterdir() if p.suffix in (".csv",".json"))
for folder in ("aligned","aligned/enc_lr_review","aligned/enc6_review","aligned/final_review"):
    for suffix in ("*.py","*.sh","*.md"):
        files.update(Path(folder).glob(suffix))
files.update(base.glob("records/*.json"))
files.update(Path(f) for f in ("requirements.lock","upstream-commit.txt","assets.sha256","imdb-assets.sha256","README.md"))
files.update(Path("aligned/diagnostics").glob("enc-12-*.jsonl"))
files.update(p for p in (base/"deliverables").iterdir() if p.suffix in (".html",".csv",".png"))
dst=base/"deliverables"/"reproduction.zip"
with zipfile.ZipFile(dst.with_suffix(".tmp"),"w",zipfile.ZIP_DEFLATED) as z:
    for p in sorted(files): z.write(p,str(p))
dst.with_suffix(".tmp").replace(dst)
