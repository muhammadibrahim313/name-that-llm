# NTL UltraBERT-380M baseline train

Source: https://www.kaggle.com/code/pjmathematician/ntl-ultrabert-380m-baseline-train

Public source download: https://www.kaggle.com/kernels/scriptcontent/358478131/download

Captured: 15 October 2026

Notebook Markdown, code cells, and saved textual outputs are reproduced below. Embedded plot/image outputs, where present, remain available on the original notebook page.

## Notebook content

# UltraBERT-380M baseline — training (one fold example)

Fine-tunes [`dmis-lab/UltraBERT-380M`](https://huggingface.co/dmis-lab/UltraBERT-380M) as an 18-way sequence classifier for **Name That LLM**.

* **CV:** `GroupKFold(5)` grouped by `prompt_id` — the hidden test uses unseen prompts, so random splits would leak topic.
* **Recipe** (from the model card + a small sweep): AdamW (β=0.9/0.98, ε=1e-6), wd 0.1, lr **1e-5**, 5 epochs, effective bs 16 (8×2 accumulation), linear schedule with 5% warm-up, CLS-pooled head, max 512 tokens (longest passage ≈ 370 tokens).
* This notebook trains **fold 0** as an example. All 5 folds were trained with the same code and uploaded as the dataset [`ultrabert-380m-ntl`](https://www.kaggle.com/datasets/pjmathematician/ultrabert-380m-ntl), used by the inference notebook.

| fold | val balanced acc |
|---|---|
| 0 | 0.404 |
| 1 | 0.426 |
| 2 | 0.357 |
| 3 | 0.404 |
| 4 | 0.451 |
| **OOF** | **0.408** |



All folds: https://www.kaggle.com/datasets/pjmathematician/ultrabert-380m-ntl

Inference: https://www.kaggle.com/code/pjmathematician/ntl-ultrabert-380m-baseline-infer


```python
# UltraBERT needs transformers >= 5 (custom code, trust_remote_code=True)
!pip install -q "transformers==5.16.1"
```

```python
import os, time, glob
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score
import transformers
from transformers import AutoTokenizer, AutoModelForSequenceClassification
print(transformers.__version__, torch.__version__, torch.cuda.get_device_name(0))

# effective batch 16 = micro-batch 8 x 2 accumulation steps (bs 16 OOMs on a 16 GB T4)
CFG = dict(model="dmis-lab/UltraBERT-380M", lr=1e-5, epochs=5, bs=8, accum=2, max_len=512, nfolds=5, fold=0, seed=42)
torch.manual_seed(CFG["seed"]); np.random.seed(CFG["seed"])
# T4 has no bf16 -> fp16 autocast + GradScaler (Ampere+ can use bf16)
AMP = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
```

```python
DATA = (glob.glob("/kaggle/input/competitions/name-that-llm") + glob.glob("/kaggle/input/name-that-llm"))[0]
df = pd.read_csv(f"{DATA}/train.csv")
LABELS = sorted(df.model.unique()); L2I = {l: i for i, l in enumerate(LABELS)}
df["y"] = df.model.map(L2I)
folds = list(GroupKFold(CFG["nfolds"]).split(df, groups=df.prompt_id))
tr, va = df.iloc[folds[CFG["fold"]][0]], df.iloc[folds[CFG["fold"]][1]]
assert not set(tr.prompt_id) & set(va.prompt_id)
print(len(tr), len(va), va.prompt_id.nunique(), "val prompts")
df.head()
```

```python
tok = AutoTokenizer.from_pretrained(CFG["model"], trust_remote_code=True)
model = AutoModelForSequenceClassification.from_pretrained(
    CFG["model"], num_labels=len(LABELS), trust_remote_code=True, attn_implementation="sdpa",
    id2label=dict(enumerate(LABELS)), label2id=L2I).cuda()

def collate(rows):
    enc = tok([r[0] for r in rows], truncation=True, max_length=CFG["max_len"], padding=True, return_tensors="pt")
    enc["labels"] = torch.tensor([r[1] for r in rows])
    return enc

def loader(d, shuffle):
    return DataLoader(list(zip(d.text, d.y)), batch_size=CFG["bs"], shuffle=shuffle, collate_fn=collate)

@torch.no_grad()
def predict(d):
    model.eval(); out = []
    for b in loader(d, False):
        b = {k: v.cuda() for k, v in b.items() if k != "labels"}
        with torch.autocast("cuda", dtype=AMP):
            out.append(model(**b).logits.float().softmax(-1).cpu())
    model.train(); return torch.cat(out).numpy()
```

```python
no_decay = ("bias", "norm")
groups = [{"params": [p for n, p in model.named_parameters() if not any(k in n.lower() for k in no_decay)], "weight_decay": 0.1},
          {"params": [p for n, p in model.named_parameters() if any(k in n.lower() for k in no_decay)], "weight_decay": 0.0}]
opt = torch.optim.AdamW(groups, lr=CFG["lr"], betas=(0.9, 0.98), eps=1e-6)
dl = loader(tr, True); total = len(dl) // CFG["accum"] * CFG["epochs"]; warm = int(0.05 * total)
sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))
scaler = torch.amp.GradScaler(enabled=AMP == torch.float16)

model.train(); t0 = time.time()
for ep in range(CFG["epochs"]):
    losses = []
    for step, b in enumerate(dl):
        b = {k: v.cuda() for k, v in b.items()}
        with torch.autocast("cuda", dtype=AMP):
            loss = model(**b).loss
        scaler.scale(loss / CFG["accum"]).backward(); losses.append(loss.item())
        if (step + 1) % CFG["accum"] == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(); sch.step()
    pr = predict(va)
    print(f"epoch {ep}  loss {np.mean(losses):.4f}  val balanced acc {balanced_accuracy_score(va.y, pr.argmax(1)):.4f}  {time.time()-t0:.0f}s")
```

```python
# per-class recall on the held-out prompts
from sklearn.metrics import recall_score
rec = recall_score(va.y, pr.argmax(1), average=None)
pd.Series(rec, index=LABELS).sort_values().round(3)
```

```python
# save fp16 weights (+ custom modeling code) -> this is what each fold* dir in the dataset contains
OUT = f"fold{CFG['fold']}"
model.half().save_pretrained(OUT); tok.save_pretrained(OUT)
np.save(f"{OUT}_oof.npy", pr)
print(os.listdir(OUT))
```
