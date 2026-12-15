"""RT input, backbone transfer, pooling, masked-language loss and evaluation."""
import hashlib

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, BertConfig, BertForMaskedLM, BertForSequenceClassification, set_seed

from protocol import BATCH


class Corpus:
    def __init__(self, assets, smoke=False, test=False, layers=6):
        folder = assets / "bert-base-uncased"
        self.tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.config = BertConfig.from_pretrained(folder, local_files_only=True)
        self.config.num_hidden_layers = self.config.num_attention_heads = layers
        self.config.hidden_size, self.config.num_labels = layers * 64, 2
        if (self.config.intermediate_size, self.config.vocab_size, self.tok.padding_side) != (3072, 30522, "right"):
            raise ValueError("Expected the original right-padded BERT tokenizer and FFN")
        self.train = {} if test else self.load(assets, "train")
        self.valid = self.load(assets, "validation", smoke)
        self.test = self.load(assets, "test") if test else None

    def load(self, assets, split, small=False):
        data = pq.read_table(assets / "rt" / f"{split}.parquet", columns=["text", "label"]).to_pydict()
        labels = data["label"]
        size = 8530 if split == "train" else 1066
        if len(labels) != size or any(labels.count(i) != size // 2 for i in (0, 1)):
            raise ValueError(f"Unexpected {split} split")
        ids = list(range(size))
        if small:
            ids = [i for k in (0, 1) for i in [j for j in ids if labels[j] == k][:16]]
        rows = self.tok([data["text"][i] for i in ids], truncation=True, max_length=512,
                        return_attention_mask=False, return_token_type_ids=False)["input_ids"]
        if any(len(row) < 3 or row[0] != self.tok.cls_token_id or
               row[-1] != self.tok.sep_token_id for row in rows):
            raise ValueError("Expected [CLS] body [SEP] with at least one body token")
        return {i: (torch.tensor(row), labels[i]) for i, row in zip(ids, rows)}

    def pack(self, split, ids):
        seqs = [split[i][0] for i in ids]
        x = pad_sequence(seqs, batch_first=True, padding_value=self.tok.pad_token_id)
        positions = torch.arange(x.size(1))[None, :]
        return x, (positions < torch.tensor([len(row) for row in seqs])[:, None]).long()


def body_mean(hidden, mask):
    pos = torch.arange(mask.size(1), device=mask.device)[None, :]
    valid = mask.bool() & (pos > 0) & (pos < mask.sum(1, keepdim=True) - 1)
    weights = valid.unsqueeze(-1).to(hidden.dtype)
    return (hidden * weights).sum(1) / weights.sum(1).clamp_min(1)


def classify(model, x, mask, pooling):
    if pooling == "cls":
        return model(input_ids=x, attention_mask=mask).logits
    if pooling != "mean":
        raise ValueError(pooling)
    hidden = model.bert(input_ids=x, attention_mask=mask).last_hidden_state
    # Keep the original pooler's dense + tanh, dropout and linear classifier.
    pooled = model.bert.pooler(body_mean(hidden, mask)[:, None, :])
    return model.classifier(model.dropout(pooled))


def backbone(model):
    return {k: v for k, v in model.bert.state_dict().items()
            if k.startswith(("embeddings.", "encoder."))}


def fingerprint(state):
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def classifier(config, seed):
    set_seed(seed)
    return BertForSequenceClassification(config)


def masked_model(config, base, seed):
    model = BertForMaskedLM(config)
    model.bert.load_state_dict(backbone(base), strict=True)
    model.tie_weights()
    set_seed(seed + 10000)
    return model


def transfer(model, state):
    # A masked BERT has no pooler. Preserve the seed-specific pooler and head.
    if state.keys() != backbone(model).keys():
        raise ValueError("SPT checkpoint must contain only the complete embeddings and encoder")
    for key in ("embeddings", "encoder"):
        prefix = key + "."
        block = {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}
        getattr(model.bert, key).load_state_dict(block, strict=True)


def corrupt(x, mask, tok, rng, rate):
    valid = mask.bool()
    for special in tok.all_special_ids:
        valid &= x.ne(special)
    chosen = (torch.rand(x.shape, generator=rng) < rate) & valid
    if not chosen.any():
        if not valid.any():
            raise ValueError("Batch contains no maskable tokens")
        chosen[tuple(valid.nonzero()[0])] = True
    noise = torch.rand(x.shape, generator=rng)
    masked = x.clone()
    masked[chosen & (noise < .8)] = tok.mask_token_id
    replace = chosen & (noise >= .8) & (noise < .9)
    masked[replace] = torch.randint(len(tok), (int(replace.sum()),), generator=rng)
    return masked, chosen, x[chosen]


def loss_for(model, data, ids, device, pooling, rng, rate):
    x, mask = data.pack(data.train, ids)
    if pooling is None:
        x, selected, targets = corrupt(x, mask, data.tok, rng, rate)
        hidden = model.bert(input_ids=x.to(device), attention_mask=mask.to(device)).last_hidden_state
        # Project only supervised positions to the 30,522-token vocabulary.
        logits = model.cls(hidden[selected.to(device)])
    else:
        logits = classify(model, x.to(device), mask.to(device), pooling)
        targets = torch.tensor([data.train[i][1] for i in ids])
    return F.cross_entropy(logits, targets.to(device)), len(targets)


@torch.inference_mode()
def evaluate(model, data, split, device, pooling):
    from report import metrics, calibration
    model.eval()
    rows, ce = [], 0.
    for ids in DataLoader(list(split), batch_size=BATCH, collate_fn=list):
        x, mask = data.pack(split, ids)
        logits = classify(model, x.to(device), mask.to(device), pooling)
        labels = [split[i][1] for i in ids]
        ce += F.cross_entropy(logits, torch.tensor(labels, device=device), reduction="sum").item()
        for i, y, p, prob in zip(ids, labels, logits.argmax(1).tolist(), logits.softmax(1)[:, 1].tolist()):
            rows.append(dict(id=i, label=y, prediction=p, p_positive=prob))
    if not 0 <= ce < float("inf"):
        raise FloatingPointError("Invalid evaluation loss")
    return dict(ce=ce / len(rows), **metrics(rows), **calibration(rows)), rows
