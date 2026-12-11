import argparse
import csv
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, BertForSequenceClassification
from sklearn.metrics import confusion_matrix, f1_score
from pyarrow.parquet import read_table

parser = argparse.ArgumentParser()
parser.add_argument("dataset")
parser.add_argument("size", type=int)
parser.add_argument("folder", type=Path)
args=parser.parse_args()
folder=args.folder
ds=args.dataset
name=f"enc-6-{args.size}"
middle="enc-6-1024"
def val_loss(path):
    with (path / "validation.csv").open() as f:
        return min(float(r["loss"]) for r in csv.DictReader(f))
original=Path("aligned/results") / ds
selected=folder/ds
assert (selected/middle/"result.json").is_file()
assert val_loss(selected/middle)<val_loss(original/middle), "Candidate did not improve middle-size validation loss"
assert (selected/name/"train_ids.json").read_bytes()==(original/name/"train_ids.json").read_bytes()
cfg=AutoConfig.from_pretrained("assets/bert-base-uncased")
cfg.num_hidden_layers = cfg.num_attention_heads = 6
cfg.hidden_size = 384
model=BertForSequenceClassification(cfg)
model.load_state_dict(torch.load(selected/name/"best.pt",map_location="cpu",weights_only=True))
model.cuda().eval()
tok=AutoTokenizer.from_pretrained("assets/bert-base-uncased")
result=json.loads((selected/name/"result.json").read_text())
for split in ("validation","test"):
    if split=="validation" and ds=="imdb":
        rows=read_table("assets/imdb/train.parquet").take(json.loads((selected/name/"validation_ids.json").read_text()))
    else:
        rows=read_table(f"assets/{ds}/{split}.parquet")
    texts=rows["text"].to_pylist()
    truth=rows["label"].to_pylist()
    pred=[]
    with torch.inference_mode():
        for i in range(0,len(texts),16):
            batch=tok(texts[i:i+16],padding=True,truncation=True,max_length=512,return_tensors="pt").to("cuda")
            pred.extend(model(**batch).logits.argmax(1).tolist())
    score=f1_score(truth,pred,average="weighted")
    if split=="validation": assert abs(score-result["validation_weighted_f1"])<1e-7
    result[split+"_weighted_f1"]=score
    result[split+"_confusion"]=confusion_matrix(truth,pred,labels=[0,1]).tolist()
result["learning_rate"]=json.loads((selected/name/"config.json").read_text())["learning_rate"]
out=selected/name/"verified.json"
out.with_suffix(".tmp").write_text(json.dumps(result,indent=2))
out.with_suffix(".tmp").replace(out)
print(json.dumps(result),flush=True)
