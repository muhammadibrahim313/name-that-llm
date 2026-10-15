# %% [markdown]
# # NTL embedding extraction
# Dumps mean-pooled hidden states of the training passages for several frozen base LLMs, so heads and
# layer choices can be studied offline. Not a submission notebook.

# %%
import gc
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

MODELS = {  # output name -> (path fragment of the attached Kaggle model, layer stride)
    'qwen3-4b-base': ('4b-base', 2),
    'qwen3-8b-base': ('8b-base', 2),
}
MAX_LEN, BATCH = 512, 8
OUT = Path('/kaggle/working')
T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:6.0f}s] {msg}', flush=True)


DATA = Path('/kaggle/input/competitions/name-that-llm')
train = pd.read_csv(DATA / 'train.csv', dtype=str)
texts = train.text.tolist()


def model_dir(fragment):
    for cfg in sorted(glob.glob('/kaggle/input/**/config.json', recursive=True)):
        if f'/{fragment}/' in cfg:
            return os.path.dirname(cfg)
    raise FileNotFoundError(fragment)


@torch.inference_mode()
def extract(path, stride):
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = 'right'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(path, dtype=torch.float16, device_map='auto').eval()
    n_layers = model.config.num_hidden_layers
    layers = list(range(stride, n_layers + 1, stride))
    order = np.argsort([-len(t) for t in texts])
    out = np.zeros((len(texts), len(layers), model.config.hidden_size), dtype=np.float16)
    first = next(model.parameters()).device
    for b in range(0, len(order), BATCH):
        idx = order[b:b + BATCH]
        enc = tok([texts[i] for i in idx], return_tensors='pt', padding=True, truncation=True,
                  max_length=MAX_LEN, add_special_tokens=False).to(first)
        hs = model(**enc, output_hidden_states=True).hidden_states
        m = enc['attention_mask'].unsqueeze(-1).float()
        for j, L in enumerate(layers):
            h = hs[L].float()
            out[idx, j] = ((h * m.to(h.device)).sum(1) / m.to(h.device).sum(1)).cpu().numpy()
    bad = int((~np.isfinite(out.astype(np.float32))).any(axis=(1, 2)).sum())
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out, layers, bad


for name, (fragment, stride) in MODELS.items():
    path = model_dir(fragment)
    log(f'{name}: {path}')
    E, layers, bad = extract(path, stride)
    np.save(OUT / f'train_{name}.npy', E)
    (OUT / f'train_{name}.json').write_text(json.dumps({'layers': layers, 'ids': train.id.tolist(),
                                                        'nonfinite_rows': bad}))
    log(f'{name}: {E.shape}, non-finite rows {bad}')
