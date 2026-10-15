# NTL UltraBERT-380M baseline infer

Source: https://www.kaggle.com/code/pjmathematician/ntl-ultrabert-380m-baseline-infer

Public source download: https://www.kaggle.com/kernels/scriptcontent/358478274/download

Captured: 15 October 2026

Notebook Markdown, code cells, and saved textual outputs are reproduced below. Embedded plot/image outputs, where present, remain available on the original notebook page.

## Notebook content

# UltraBERT-380M baseline — inference (5-fold ensemble)

Averages the softmax of 5 GroupKFold fine-tunes of [`dmis-lab/UltraBERT-380M`](https://huggingface.co/dmis-lab/UltraBERT-380M) (OOF balanced accuracy **0.408**).

* Weights: dataset [`ultrabert-380m-ntl`](https://www.kaggle.com/datasets/pjmathematician/ultrabert-380m-ntl) (fp16, plus `transformers==5.16.1` wheels for the offline install).
* Training code: see the companion *UltraBERT-380M baseline — training* notebook : https://www.kaggle.com/code/pjmathematician/ntl-ultrabert-380m-baseline-train
* All folds : https://www.kaggle.com/datasets/pjmathematician/ultrabert-380m-ntl
* Internet off, single T4, fp16 + SDPA, length-sorted batches.


```python
import glob, os, subprocess, sys, time

# ---- transformers>=5 is required by UltraBERT; install offline from the bundled wheels if needed ----
MODEL_ROOT = (glob.glob("/kaggle/input/**/ultrabert-380m-ntl", recursive=True) + ["kds/ultrabert-380m-ntl"])[0]
from importlib.metadata import version
if int(version("transformers").split(".")[0]) < 5:  # check without importing (avoids a stale module)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links",
                    f"{MODEL_ROOT}/wheels", "transformers==5.16.1"], check=True)
import transformers
print("transformers", transformers.__version__)
```

```python
import numpy as np, pandas as pd, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

TEST = (glob.glob("/kaggle/input/competitions/name-that-llm/test.csv")
        + glob.glob("/kaggle/input/name-that-llm/test.csv") + ["data/test.csv"])[0]
FOLDS = sorted(glob.glob(f"{MODEL_ROOT}/fold*"))
MAX_LEN, BS = 512, 32
print("model root", MODEL_ROOT, "folds", len(FOLDS), "test", TEST)

test = pd.read_csv(TEST)
tok = AutoTokenizer.from_pretrained(FOLDS[0], trust_remote_code=True)
enc = tok(test.text.tolist(), truncation=True, max_length=MAX_LEN)["input_ids"]
order = np.argsort([len(e) for e in enc])  # length-sorted batching

@torch.no_grad()
def predict(path, device):
    model = AutoModelForSequenceClassification.from_pretrained(
        path, trust_remote_code=True, dtype=torch.float16, attn_implementation="sdpa").to(device).eval()
    probs = np.zeros((len(test), model.config.num_labels), dtype=np.float32)
    for i in range(0, len(order), BS):
        idx = order[i:i + BS]
        b = tok.pad({"input_ids": [enc[j] for j in idx]}, return_tensors="pt").to(device)
        probs[idx] = model(**b).logits.float().softmax(-1).cpu().numpy()
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    del model; torch.cuda.empty_cache()
    return probs, labels

t0 = time.time(); P = 0
for f in FOLDS:
    p, labels = predict(f, "cuda:0")
    P = P + p / len(FOLDS)
    print(f, f"{time.time() - t0:.0f}s")
assert len(FOLDS) == 5, "expected 5 fold weights"

sub = pd.DataFrame({"id": test["id"], "model": np.array(labels)[P.argmax(1)]})
sub.to_parquet("submission.parquet", index=False)
print(sub.head(), sub.model.value_counts(), sep="\n")
```
