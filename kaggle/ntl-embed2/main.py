# %% [markdown]
# # NTL embedding extraction 2
# Train-passage features from stronger frozen backbones, for offline head and layer studies.
# Pooling excludes position 0 (BOS where the tokenizer adds one, otherwise the first token, which acts
# as an attention sink with huge activations). Per layer: token mean, plus token std at a few layers.
# Not a submission notebook.

# %%
import gc
import glob
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from transformers import AutoConfig, AutoModel, AutoTokenizer

# name -> (config match, mean layers, std layers)
MODELS = {
    'qwen35-9b': (dict(model_type='qwen3_5'), [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 17, 18, 19, 20, 24], [4, 6, 18]),
    'qwen3-8b-base': (dict(model_type='qwen3', hidden_size=4096, num_hidden_layers=36),
                      [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24], [4, 6, 8, 22]),
    'gemma4-12b': (dict(path='gemma-4-12b'), [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32], [4, 8, 16]),
    'qwen3-14b-base': (dict(model_type='qwen3', hidden_size=5120, num_hidden_layers=40),
                       [2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24], [4, 6, 8]),
}
MAX_LEN, BATCH = 512, 8
OUT = Path('/kaggle/working')
T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:6.0f}s] {msg}', flush=True)


log(f'torch {torch.__version__} transformers {transformers.__version__} '
    f'gpus {[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}')
DATA = Path('/kaggle/input/competitions/name-that-llm')
train = pd.read_csv(DATA / 'train.csv', dtype=str)
texts = train.text.tolist()


def find_dir(match):
    for cfg in sorted(glob.glob('/kaggle/input/**/config.json', recursive=True)):
        if 'path' in match:
            if f'/{match["path"]}/' in cfg:
                return os.path.dirname(cfg)
            continue
        try:
            c = json.load(open(cfg))
        except (OSError, ValueError):
            continue
        if all(c.get(k) == v for k, v in match.items()) and glob.glob(os.path.dirname(cfg) + '/*.safetensors'):
            return os.path.dirname(cfg)
    raise FileNotFoundError(match)


@torch.inference_mode()
def extract(path, mean_layers, std_layers):
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = 'right'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(path)
    tcfg = cfg.get_text_config() if hasattr(cfg, 'get_text_config') else cfg
    depth = max(mean_layers + std_layers)
    tcfg.num_hidden_layers = depth  # only load the layers we read
    if getattr(tcfg, 'layer_types', None) is not None:
        tcfg.layer_types = tcfg.layer_types[:depth]
    model = AutoModel.from_pretrained(path, config=cfg, dtype=torch.float16, device_map='auto').eval()
    if hasattr(model, 'language_model'):
        model = model.language_model
    H = tcfg.hidden_size
    add_bos = tok.bos_token_id is not None and tok('a')['input_ids'][:1] == [tok.bos_token_id]
    log(f'hidden {H}, depth {depth}, BOS added: {add_bos}')
    first = model.get_input_embeddings().weight.device
    order = np.argsort([-len(t) for t in texts])
    M = np.zeros((len(texts), len(mean_layers), H), dtype=np.float16)
    S = np.zeros((len(texts), len(std_layers), H), dtype=np.float16)

    def run(rows, dtype):
        for b in range(0, len(rows), BATCH):
            idx = rows[b:b + BATCH]
            enc = tok([texts[i] for i in idx], return_tensors='pt', padding=True, truncation=True,
                      max_length=MAX_LEN, add_special_tokens=add_bos).to(first)
            with torch.autocast('cuda', dtype=dtype):
                hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states
            m = enc['attention_mask'].unsqueeze(-1).float()
            m[:, 0] = 0
            for L in sorted(set(mean_layers + std_layers)):
                h = hs[L].float()
                mm = m.to(h.device)
                mu = (h * mm).sum(1) / mm.sum(1).clamp(min=1)
                if L in mean_layers:
                    M[idx, mean_layers.index(L)] = mu.cpu().numpy()
                if L in std_layers:
                    var = (((h - mu[:, None]) ** 2) * mm).sum(1) / mm.sum(1).clamp(min=1)
                    S[idx, std_layers.index(L)] = var.sqrt().cpu().numpy()
            del hs
            if b % (BATCH * 50) == 0:
                log(f'  {b}/{len(rows)}')

    run(order, torch.float16)
    bad = np.where(~(np.isfinite(M).all(axis=(1, 2)) & np.isfinite(S).all(axis=(1, 2))))[0]
    if len(bad):
        log(f'{len(bad)} non-finite rows; recomputing with bf16 autocast')
        run(bad, torch.bfloat16)
    bad = np.where(~(np.isfinite(M).all(axis=(1, 2)) & np.isfinite(S).all(axis=(1, 2))))[0]
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return M, S, len(bad)


for name, (match, mean_layers, std_layers) in MODELS.items():
    try:
        path = find_dir(match)
        log(f'{name}: {path}')
        M, S, bad = extract(path, mean_layers, std_layers)
        np.save(OUT / f'train_{name}_mean.npy', M)
        np.save(OUT / f'train_{name}_std.npy', S)
        (OUT / f'train_{name}.json').write_text(json.dumps({
            'mean_layers': mean_layers, 'std_layers': std_layers, 'ids': train.id.tolist(),
            'nonfinite_rows': bad, 'pooling': 'exclude position 0'}))
        log(f'{name}: mean {M.shape} std {S.shape}, non-finite rows {bad}')
    except Exception:
        log(f'!! {name} failed\n{traceback.format_exc()}')
    gc.collect()
    torch.cuda.empty_cache()
log('done')
