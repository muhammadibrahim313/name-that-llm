"""NTL encoders: pooled hidden states of frozen bidirectional encoders for the training passages.

DeBERTa-v3-large, ELECTRA-large discriminator and the desklib AI-text detector (a DeBERTa-v3-large fine-tune), with
weights from Lucas Boesen's public kernel outputs. Masked mean over all tokens ("mean") or over stop-word and
punctuation tokens only ("style"), fp32, max 512 tokens. Saves float16 arrays per (encoder, pool, layer).
"""
import glob
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from transformers import AutoModel, AutoTokenizer

OUT = Path('/kaggle/working')
DATA = Path('/kaggle/input/competitions/name-that-llm')
ENCODERS = {'debv3l': 'deberta-v3-large', 'electl': 'electra-large-discriminator', 'desk': 'desklib-detector'}
MEAN_LAYERS = [4, 6, 8, 12, 16, 18, 20, 21, 22, 23, 24]
STYLE_LAYERS = [16, 20, 21, 23, 24]
T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:6.0f}s] {msg}', flush=True)


def style_mask(tok):
    func = frozenset(ENGLISH_STOP_WORDS)
    pieces = [tok.decode([i]) for i in range(len(tok))]
    return torch.tensor([(p.strip().lower() in func) or bool(re.fullmatch(r'\s*[^\w\s]+\s*', p)) for p in pieces])


@torch.no_grad()
def embed(model, tok, texts, smask, bs=16, max_len=512):
    n_layers = model.config.num_hidden_layers
    H = model.config.hidden_size
    mean_l = [L for L in MEAN_LAYERS if L <= n_layers]
    style_l = [L for L in STYLE_LAYERS if L <= n_layers]
    out = {f'mean{L}': np.zeros((len(texts), H), np.float32) for L in mean_l}
    out.update({f'style{L}': np.zeros((len(texts), H), np.float32) for L in style_l})
    order = np.argsort([len(t) for t in texts])
    smask = smask.to('cuda')
    for b0 in range(0, len(texts), bs):
        idx = order[b0:b0 + bs]
        enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=max_len, return_tensors='pt').to('cuda')
        hs = model(**enc, output_hidden_states=True).hidden_states
        m = enc['attention_mask'].unsqueeze(-1).float()
        ms = m * smask[enc['input_ids']].unsqueeze(-1).float()
        for L in mean_l:
            out[f'mean{L}'][idx] = ((hs[L].float() * m).sum(1) / m.sum(1).clamp(min=1)).cpu().numpy()
        for L in style_l:
            out[f'style{L}'][idx] = ((hs[L].float() * ms).sum(1) / ms.sum(1).clamp(min=1)).cpu().numpy()
    return out


def main():
    for cfg in sorted(glob.glob('/kaggle/input/**/config.json', recursive=True)):
        log(f'found {cfg}')
    train = pd.read_csv(DATA / 'train.csv', dtype=str)
    texts = train.text.tolist()
    for key, dname in ENCODERS.items():
        hits = sorted(glob.glob(f'/kaggle/input/**/{dname}/config.json', recursive=True))
        if not hits:
            log(f'!! {key}: no {dname} dir')
            continue
        path = os.path.dirname(hits[0])
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModel.from_pretrained(path, dtype=torch.float32).to('cuda').eval()
        log(f'{key}: {path} | {model.config.model_type} layers {model.config.num_hidden_layers} hidden {model.config.hidden_size}')
        feats = embed(model, tok, texts, style_mask(tok))
        bad = sum(int((~np.isfinite(v)).any(1).sum()) for v in feats.values())
        np.savez(OUT / f'enc_{key}_train.npz', ids=train.id.to_numpy(dtype=str),
                 **{k: np.nan_to_num(v).astype(np.float16) for k, v in feats.items()})
        log(f'{key}: saved {list(feats)} | non-finite rows {bad}')
        del model
        torch.cuda.empty_cache()
    (OUT / 'done.json').write_text(json.dumps({'encoders': list(ENCODERS)}))


if __name__ == '__main__':
    main()
