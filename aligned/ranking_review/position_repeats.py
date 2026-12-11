import sys
import json
from pathlib import Path
from pyarrow.parquet import read_table
import torch
from transformers import AutoConfig, AutoTokenizer, GPT2LMHeadModel
from sklearn.metrics import f1_score
from collections import Counter

seed, split = sys.argv[1:3]
base=Path(f"aligned/ranking_review/s{seed}/rt/ar-pseudo-6-1024")
cfg=AutoConfig.from_pretrained("assets/gpt2")
cfg.n_layer=cfg.n_head=6
cfg.n_embd=384
cfg.use_cache=False
model=GPT2LMHeadModel(cfg)
model.load_state_dict(torch.load(base/"best.pt",weights_only=True,map_location="cpu"))
model.eval().cuda()
tok=AutoTokenizer.from_pretrained("assets/gpt2")
tok.pad_token=tok.eos_token
tokens=lambda s:tok.encode(s,add_special_tokens=False,verbose=False)
prefix=tokens("text:")
tail=tokens(", label:")
labels=[tokens(str(y))[0] for y in (0,1)]
tab=read_table(f"assets/rt/{split}.parquet")
texts=tab["text"].to_pylist()
ys=tab["label"].to_pylist()
out={}
with torch.inference_mode():
 for mode in ["current","upstream","upstream_position_corrected"]:
    preds=[]
    for i in range(0,len(ys),8):
        batch=texts[i:i+8]
        if mode=="current":
            tok.padding_side="right"
            seq=[prefix+tokens(" "+t)[:506]+tail for t in batch]
            inp=tok.pad({"input_ids":seq},return_tensors="pt").to("cuda")
            idx=inp.attention_mask.sum(1)-1
        else:
            tok.padding_side=tok.truncation_side="left"
            inp=tok(["text: "+t+", label:" for t in batch],padding="max_length",truncation=True,max_length=511,return_tensors="pt").to("cuda")
            idx=-1
            if mode.endswith("corrected"):
                inp["position_ids"]=(inp.attention_mask.cumsum(1)-1).clamp_min(0)
        scores=model(**inp).logits[torch.arange(len(batch),device="cuda"),idx][:,labels]
        preds.extend(scores.argmax(1).tolist())
    out[mode]={"f1":f1_score(ys,preds,average="weighted"),"counts":dict(Counter(preds))}
out["ar_reference"]=json.loads(Path(f"aligned/ranking_review/s{seed}/rt/ar-6-1024/result.json").read_text())[split+"_weighted_f1"]
assert abs(out["current"]["f1"]-json.loads((base/"result.json").read_text())[split+"_weighted_f1"])<1e-7
Path(f"aligned/ranking_review/positions_{seed}_{split}.json").write_text(json.dumps(out,indent=2))
print(out)
