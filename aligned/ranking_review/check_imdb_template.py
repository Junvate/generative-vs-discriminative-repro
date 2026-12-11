import json
from pathlib import Path
import torch
import torch.nn.functional as F
from pyarrow.parquet import read_table
from sklearn.metrics import f1_score
from transformers import AutoConfig,AutoTokenizer,GPT2LMHeadModel
p=Path("aligned/results/imdb/ar-12-256")
val=read_table("assets/imdb/train.parquet").take(json.loads((p/"validation_ids.json").read_text()))
texts=val["text"].to_pylist()
truth=val["label"].to_pylist()
tok=AutoTokenizer.from_pretrained("assets/gpt2")
tok.pad_token=tok.eos_token
cfg=AutoConfig.from_pretrained("assets/gpt2")
cfg.use_cache=False
model=GPT2LMHeadModel(cfg)
model.load_state_dict(torch.load(p/"best.pt",map_location="cpu",weights_only=True))
model.cuda().eval()
heads=[tok.encode(f"Label:{y},Text:") for y in range(2)]
out={}
with torch.inference_mode():
    for mode in ("shared_512","upstream_text_512","upstream_text_1024"):
        pred=[]
        for i in range(0,len(texts),8):
            batch=texts[i:i+8]
            if mode=="shared_512":
                seq=[h+tok.encode(" "+t,verbose=False)[:506] for t in batch for h in heads]
                inp=tok.pad({"input_ids":seq},return_tensors="pt").to("cuda")
            else:
                seq=[f"Label:{y},Text:{t}" for t in batch for y in range(2)]
                inp=tok(seq,padding=True,truncation=True,max_length=int(mode.split("_")[-1]),return_tensors="pt").to("cuda")
            logits=model(**inp).logits
            loss=F.cross_entropy(logits[:,:-1].transpose(1,2),inp.input_ids[:,1:],reduction="none")
            mask=inp.attention_mask[:,1:]
            pred.extend((-(loss*mask).sum(1)/mask.sum(1)).reshape(-1,2).argmax(1).tolist())
        out[mode]=float(f1_score(truth,pred,average="weighted"))
        print(mode,out[mode],flush=True)
assert abs(out["shared_512"]-json.loads((p/"result.json").read_text())["validation_weighted_f1"])<1e-7
Path("aligned/ranking_review/imdb_template.json").write_text(json.dumps(out,indent=2))
