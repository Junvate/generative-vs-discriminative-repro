"""Re-evaluate selected checkpoints and audit the protocol without modifying training outputs."""
import argparse
import csv
import hashlib
import itertools
import json
import os
import random
import time
from pathlib import Path
import torch
from pyarrow.parquet import read_table
from sklearn.metrics import confusion_matrix, f1_score
from transformers import AutoConfig, AutoTokenizer, BertForSequenceClassification, GPT2LMHeadModel
import torch.nn.functional as F

ROOT = Path("aligned/final_review")
def load(p):
    return json.loads(p.read_text())

def selected(ds, m, l, n):
    base=Path(f"aligned/results/{ds}/{m}-{l}-{n}")
    if m=="enc" and (l==12 or ds=="rt"):
        review="enc_lr_review" if l==12 else "enc6_review"
        folder=Path(f"aligned/{review}/lr1e-5/{ds}")
        mid=folder/f"enc-{l}-1024"
        if not (mid/"result.json").exists(): return None
        def loss(p):
            return min(float(r["loss"]) for r in csv.DictReader((p/"validation.csv").open()))
        if loss(mid)<loss(base.parent/mid.name):
            return folder/base.name
    return base

def check(ds,m,l,n,path):
    c=load(path/"config.json")
    assert (c["dataset"],c["method"],c["layers"],c["samples"],c["seed"],c["smoke"])==(ds,m,l,n,100,False)
    result=load(path/("verified.json" if "review" in str(path) else "result.json"))
    rows=list(csv.DictReader((path/"validation.csv").open()))
    best=min(rows,key=lambda r:float(r["loss"])) if m=="enc" else max(rows,key=lambda r:float(r["weighted_f1"]))
    assert int(best["epoch"])==result["best_epoch"] and result["peak_allocated_mib"]>0 and result["train_seconds"]>0
    tr=read_table(f"assets/{ds}/train.parquet",columns=["label"])["label"].to_pylist()
    rng=random.Random(100)
    groups=[[i for i,y in enumerate(tr) if y==label] for label in range(2)]
    for g in groups: rng.shuffle(g)
    k=1250 if ds=="imdb" else 0
    ids=[i for pair in zip(*(g[k:] for g in groups)) for i in pair][:n]
    val=[i for pair in zip(*(g[:k] for g in groups)) for i in pair]
    assert ids==load(path/"train_ids.json") and val==load(path/"validation_ids.json")
    assert (len(set(ids)), sum(tr[i] for i in ids))==(n,n//2) and not set(val)&set(ids)
    enc=m=="enc"
    asset="assets/bert-base-uncased" if enc else "assets/gpt2"
    cfg=AutoConfig.from_pretrained(asset)
    tok=AutoTokenizer.from_pretrained(asset)
    if enc:
        cfg.num_hidden_layers=cfg.num_attention_heads=l
        cfg.hidden_size=64*l
        model=BertForSequenceClassification(cfg)
    else:
        cfg.n_layer=cfg.n_head=l
        cfg.n_embd=64*l
        cfg.use_cache=False
        model=GPT2LMHeadModel(cfg)
        tok.pad_token=tok.eos_token
        def tokens(s): return tok.encode(s,add_special_tokens=False,verbose=False)
        heads=[tokens(f"Label:{y},Text:") for y in (0,1)]
        prefix,suffix=tokens("text:"),tokens(", label:")
        labels=[tokens(str(y))[0] for y in (0,1)]
        budget=512-max(max(map(len,heads)),len(prefix)+len(suffix)+1)
    model.load_state_dict(torch.load(path/"best.pt",map_location="cpu",weights_only=True))
    model.cuda().eval()
    out=dict(result, source=str(path), lr=c["learning_rate"], epochs_run=len(rows))
    for split in ("validation","test"):
        if ds=="imdb" and split=="validation":
            tab=read_table("assets/imdb/train.parquet").take(val)
        else: tab=read_table(f"assets/{ds}/{split}.parquet")
        texts=tab["text"].to_pylist()
        truth=tab["label"].to_pylist()
        preds=[]
        with torch.inference_mode():
            for i in range(0,len(texts),c["batch"]):
                batch=texts[i:i+c["batch"]]
                if enc:
                    inp=tok(batch,padding=True,truncation=True,max_length=512,return_tensors="pt").to("cuda")
                    pred=model(**inp).logits.argmax(1)
                else:
                    body=[tokens(" "+s)[:budget] for s in batch]
                    seq=[h+b for b in body for h in heads] if m=="ar" else [prefix+b+suffix for b in body]
                    assert max(map(len,seq))+(m=="ar-pseudo")<=512
                    inp=tok.pad({"input_ids":seq},return_tensors="pt").to("cuda")
                    logits=model(**inp).logits
                    mask=inp.attention_mask
                    if m=="ar":
                        loss=F.cross_entropy(logits[:,:-1].transpose(1,2),inp.input_ids[:,1:],reduction="none")
                        scores=-(mask[:,1:]*loss).sum(1)/mask[:,1:].sum(1)
                        pred=scores.reshape(-1,2).argmax(1)
                    else:
                        pred=logits[torch.arange(len(seq),device="cuda"),mask.sum(1)-1][:,labels].argmax(1)
                preds.extend(pred.tolist())
        f=f1_score(truth,preds,average="weighted")
        assert abs(f-result[f"{split}_weighted_f1"])<1e-7,(ds,m,l,n,split,f,result)
        out[split+"_confusion"]=confusion_matrix(truth,preds,labels=[0,1]).tolist()
        assert len(set(preds))==2,(ds,m,l,n,split,"constant predictions",path)
    out["original_test_f1"]=load(Path(f"aligned/results/{ds}/{m}-{l}-{n}/result.json"))["test_weighted_f1"]
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("worker",type=int)
    ap.add_argument("workers",type=int)
    args=ap.parse_args()
    records=ROOT/"records"
    records.mkdir(parents=True,exist_ok=True)
    tasks=list(itertools.product(("rt","imdb"),("enc","ar","ar-pseudo"),(6,12),(256,1024,4096)))[args.worker::args.workers]
    while tasks:
        pending=[]
        for key in tasks:
            ds,m,l,n=key
            dst=records/f"{ds}-{m}-{l}-{n}.json"
            if dst.is_file(): continue
            p=selected(*key)
            if p is None or not (p/("verified.json" if "review" in str(p) else "result.json")).is_file():
                pending.append(key)
                continue
            r=check(*key,p)
            temp=dst.with_suffix(".tmp")
            temp.write_text(json.dumps(r,indent=2))
            temp.replace(dst)
            print("verified",key,flush=True)
        tasks=pending
        if tasks: time.sleep(30)
if __name__=="__main__": main()
