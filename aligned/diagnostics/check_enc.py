import json
import sys
from collections import Counter
from pathlib import Path

import torch
from pyarrow.parquet import read_table
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from transformers import AutoConfig, AutoTokenizer, BertForSequenceClassification

samples = int(sys.argv[1])
tokenizer = AutoTokenizer.from_pretrained("assets/bert-base-uncased")
for dataset in ("rt", "imdb"):
    path = Path(f"aligned/results/{dataset}/enc-12-{samples}")
    recorded = json.loads((path / "result.json").read_text())
    config = AutoConfig.from_pretrained("assets/bert-base-uncased")
    config.num_hidden_layers = config.num_attention_heads = 12
    config.hidden_size = 768
    model = BertForSequenceClassification(config)
    model.load_state_dict(torch.load(path / "best.pt", weights_only=True, map_location="cpu"))
    model.cuda().eval()
    for split in ("validation", "test"):
        if split == "validation" and dataset == "imdb":
            table = read_table("assets/imdb/train.parquet").take(json.loads((path / "validation_ids.json").read_text()))
        else:
            table = read_table(f"assets/{dataset}/{split}.parquet")
        true = table["label"].to_pylist()
        texts = table["text"].to_pylist()
        predicted, margins = [], []
        with torch.inference_mode():
            for i in range(0, len(texts), 16):
                batch = tokenizer(texts[i:i+16], padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
                logits = model(**batch).logits
                predicted.extend(logits.argmax(1).tolist())
                margins.extend((logits[:, 1] - logits[:, 0]).tolist())
        f1 = f1_score(true, predicted, average="weighted")
        assert abs(f1 - recorded[f"{split}_weighted_f1"]) < 1e-8
        print(json.dumps(dict(dataset=dataset, samples=samples, split=split, predicted=dict(Counter(predicted)),
                              confusion=confusion_matrix(true,predicted,labels=[0,1]).tolist(),
                              f1=f1, auc=roc_auc_score(true,margins), margin_min=min(margins),margin_max=max(margins))),
              flush=True)
    del model
