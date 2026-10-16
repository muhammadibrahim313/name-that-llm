# %% [markdown]
# # Name That LLM v5 (version 6): LoRA Gemma-4-12B + Qwen3-8B, frozen LLMs + DeBERTa, distinct-author decoding
#
# Version 1 (public LB 0.475): calibrated SVM + Qwen3-8B-Base plain and chunk-centred heads.
# Versions 2-6 add:
# * **Position-0-free pooling.** The first token is an attention sink with huge activations; mean pooling
#   now skips it (and skips BOS where the tokenizer adds one).
# * **More backbones**: Qwen3.5-9B, Gemma-4-12B and Qwen3-14B-Base next to Qwen3-8B-Base, each with
#   plain heads and chunk-centred heads on its best early layers.
# * **Test-time standardisation** for plain heads: the scaler is fitted on the test features, removing the
#   global shift between training prompts and unseen prompts (+0.5 to +1.0 balanced accuracy in simulation).
# * A 4-view TF-IDF logistic regression next to the SVM.
# * **A LoRA fine-tune of Qwen3-8B-Base**, trained inside this notebook (first 24 layers, LoRA r=16 on every
#   linear layer, multi-layer pooled head). The strongest single branch: 0.485 / 0.463 on a held-out prompt fold
#   for seeds 42 / 7, 0.489 averaged. Version 4 trains the two seeds in parallel, one per T4.
# * **A LoRA fine-tune of Gemma-4-12B** (same recipe, input embedding trimmed to the tokens that occur so it
#   fits a T4): 0.472 alone, but it agrees with the Qwen LoRAs on only ~63% of passages; with both Qwen seeds 0.498.
# * **A frozen DeBERTa-v3-large** (version 6): mean pool of layer 23 and stop-word/punctuation pool of layer 24
#   (0.464 alone), after Lucas Boesen's notebook. Full 5-fold CV of the frozen + text blend: 0.491 -> 0.515.
# * **Distinct-author decoding** (version 6): exact marginals within topic clusters of 2-6 passages, under the
#   constraint that one prompt's answers come from different models (Kirill Tymchishin's dynamic program).
#
# Validation: prompt-grouped 5-fold CV, with the hidden test simulated as 2-3 passages per unseen prompt
# (the structure that matched every leaderboard result so far). Blend weights come from that simulation.
#
# | Setup (simulated 2 / 3 passages per prompt) | k=2 | k=3 |
# |---|---|---|
# | Version 1: SVM + Qwen3-8B plain + centred | 0.500 | 0.510 |
# | SVM + Qwen3.5-9B plain + centred | 0.532 | 0.529 |
# | Version 2: frozen backbones + text, tuned weights | 0.528 | 0.542 |
# | Version 3 (fold 0, 20 random pools): + LoRA seed 42, weight 2-3 vs without | 0.542 vs 0.514 | 0.528 vs 0.528 |
# | Version 4 (same pools): + LoRA seeds 42 and 7 averaged (seed 7 alone: 0.526 / 0.526) | 0.537 | 0.529 |
# | Version 5 (same pools): + LoRA Gemma-4-12B (half the LoRA branch), LoRA weight 3 | 0.556 | 0.531 |
# | Version 6 (same pools, k = 1/2/3/4): + distinct-author decoding | 0.486 / 0.558 / 0.537 / 0.532 | |
# | Version 6: + DeBERTa-v3-large plain 2 / centred 1 | 0.502 / 0.560 / 0.556 / 0.550 | |
#
# Public LB: version 1 0.475, version 2 0.494, version 3 0.519, version 4 0.517.
#
# Single backbones, four best layers, plain heads with test standardisation (full 5-fold OOF):
# Qwen3.5-9B 0.468, Gemma-4-12B 0.465, Qwen3-8B 0.464, Qwen3-14B 0.461. Text: SVM 0.372, 4-view TF-IDF 0.385.
#
# Settings: GPU T4 x2, internet off. Inputs: competition data, `qwen-lm/qwen-3/transformers/8b-base`,
# `qwen-lm/qwen-3/transformers/14b-base`, `google/gemma-4/transformers/gemma-4-12b`,
# dataset `bbucxi/qwen35-9b-safetensors`, kernel output `lucasboesen/name-that-llm-extract-encoders2` (DeBERTa-v3-large).
#
# Credits: the frozen DeBERTa encoder with style pooling (and its weights) from [Lucas Boesen](https://www.kaggle.com/code/lucasboesen/lora-x-adaptive-centering);
# the exact distinct-author decoder from [Kirill Tymchishin](https://www.kaggle.com/code/kirilltym/0-520-conditional-author-decoding);
# the Qwen3.5-9B / Gemma-4 direction, position-0-free pooling, test standardisation, the 4-view
# TF-IDF and the LoRA recipe (first 24 layers, LayerNorm-pooled multi-layer head) come from [Ahmed Berat Özer's pipeline](https://www.kaggle.com/code/ahmedberatozer/name-that-llm-d);
# the Qwen3-14B backbone from [Rudra's Qwen fusion](https://www.kaggle.com/code/rudrabhaskar/0-490-highest-public-notebook-qwen3-fusion)
# and [Vladislav Lavrentev's ensemble](https://www.kaggle.com/code/lightningv08/name-that-llm-qwen-ensemble-0-516).

# %%
import gc
import glob
import json
import os
import re
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import hstack
from scipy.spatial.distance import squareform
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

USE_GPU = os.getenv('NTL_NO_GPU') is None  # local smoke tests without a GPU set NTL_NO_GPU=1
SEED = 42
INNER_FOLDS = 3
CENTRE_CHUNKS = (2, 3, 4, 6)  # train prompts are centred within random chunks of each size, stacked
MIN_CLUSTER = 2  # singleton clusters keep plain heads: centring one passage erases it
CLUSTER_THRESH = 0.9  # average-linkage cosine distance cut; ARI ≈ 0.95 vs true prompts on train
HEAD_C = 0.002
MAX_LEN, BATCH = 512, 8
# backbone -> config match, views (mean layer "L<n>" or token-std "std<n>") used by plain and centred heads
# Views are each backbone's four best layers by prompt-grouped CV (exp010).
BACKBONES = {
    'qwen35-9b': dict(match=dict(model_type='qwen3_5'), views=['L2', 'L3', 'L17', 'L18']),
    'qwen3-8b-base': dict(match=dict(model_type='qwen3', hidden_size=4096, num_hidden_layers=36), views=['L3', 'L5', 'L8', 'L22']),
    'gemma4-12b': dict(match=dict(path='gemma-4-12b'), views=['L14', 'L16', 'L20', 'L32']),
    'qwen3-14b-base': dict(match=dict(model_type='qwen3', hidden_size=5120, num_hidden_layers=40), views=['L4', 'L5', 'L6', 'L24']),
}
# Frozen encoders: two best views by prompt-grouped CV (exp017), heads at C=0.005. ELECTRA-large (0.433) and the
# desklib detector (0.431) added nothing on top of DeBERTa in simulation, so their views are left empty.
ENC_VIEWS = {'debv3l': ['mean23', 'style24'], 'electl': [], 'desk': []}
ENC_C = 0.005
# Log-space blend weights, from coordinate ascent on the 2-3-passages-per-prompt simulation (exp011).
WEIGHTS = {'svm': 0.5, 'tfidf4': 1.0,
           'qwen35-9b|plain': 1.0, 'qwen35-9b|centred': 1.0,
           'qwen3-8b-base|plain': 0.5, 'qwen3-8b-base|centred': 0.25,
           'gemma4-12b|plain': 1.0, 'gemma4-12b|centred': 1.0,
           'qwen3-14b-base|plain': 1.5, 'qwen3-14b-base|centred': 1.0,
           'debv3l|plain': 2.0, 'debv3l|centred': 1.0,
           'lora': 3.0}
OUT = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('outputs')
OUT.mkdir(parents=True, exist_ok=True)
LABELS = np.array(sorted([
    'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra',
    'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash',
    'claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5',
    'qwen3.8-max', 'glm-5.3', 'glm-5.3-flash', 'kimi-k3']))
K = len(LABELS)
T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:6.0f}s] {msg}', flush=True)


DATA = next(p for p in [Path('/kaggle/input/competitions/name-that-llm'), Path('/kaggle/input/name-that-llm'),
                        Path('data'), Path('../../data')] if (p / 'train.csv').exists())
train = pd.read_csv(DATA / 'train.csv', dtype=str)
test = pd.read_csv(DATA / 'test.csv', dtype=str)
test['text'] = test['text'].fillna('')
assert set(train.model) == set(LABELS) and train.id.is_unique and test.id.is_unique
# Plain numpy arrays: pandas 3 Arrow-backed strings do not support fancy indexing in sklearn/joblib.
texts, groups = train.text.to_numpy(dtype=object), train.prompt_id.to_numpy(dtype=str)
test_texts, test_ids = test.text.to_numpy(dtype=object), test.id.to_numpy(dtype=str)
y = train.model.map({label: i for i, label in enumerate(LABELS)}).to_numpy()
log(f'data {DATA} | train {train.shape} | test {test.shape}')

# %% [markdown]
# ## Topic clusters
# Average-linkage clustering of content-word TF-IDF; each cluster approximates one unseen prompt.

# %%
def topic_clusters(texts_, thresh=CLUSTER_THRESH):
    if len(texts_) < 2:
        return np.ones(len(texts_), dtype=int)
    X = TfidfVectorizer(stop_words='english', sublinear_tf=True).fit_transform(texts_)
    D = np.clip(1 - (X @ X.T).toarray(), 0, None)
    np.fill_diagonal(D, 0)
    return fcluster(linkage(squareform(D, checks=False), method='average'), thresh, criterion='distance')


test_clusters = topic_clusters(test_texts)
single = np.bincount(test_clusters)[test_clusters] < MIN_CLUSTER
log(f'test clusters {test_clusters.max()} | rows centred {(~single).mean():.3f}')

# %% [markdown]
# ## Frozen backbone features
# Only the layers that are read get loaded. fp16 weights are split across both T4s; rows that come out
# non-finite are recomputed under bf16 autocast.

# %%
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


def extract(path, views, all_texts):
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    mean_layers = sorted({int(v[1:]) for v in views if v.startswith('L')})
    std_layers = sorted({int(v[3:]) for v in views if v.startswith('std')})
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = 'right'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(path)
    tcfg = cfg.get_text_config() if hasattr(cfg, 'get_text_config') else cfg
    depth = max(mean_layers + std_layers)
    tcfg.num_hidden_layers = depth
    if getattr(tcfg, 'layer_types', None) is not None:
        tcfg.layer_types = tcfg.layer_types[:depth]
    model = AutoModel.from_pretrained(path, config=cfg, dtype=torch.float16, device_map='auto').eval()
    if hasattr(model, 'language_model'):
        model = model.language_model
    add_bos = tok.bos_token_id is not None and tok('a')['input_ids'][:1] == [tok.bos_token_id]
    first = model.get_input_embeddings().weight.device
    order = np.argsort([-len(t) for t in all_texts])
    feats = {v: np.zeros((len(all_texts), tcfg.hidden_size), dtype=np.float32) for v in views}

    @torch.inference_mode()
    def run(rows, dtype):
        for b in range(0, len(rows), BATCH):
            idx = rows[b:b + BATCH]
            enc = tok([all_texts[i] for i in idx], return_tensors='pt', padding=True, truncation=True,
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
                    feats[f'L{L}'][idx] = mu.cpu().numpy()
                if L in std_layers:
                    var = (((h - mu[:, None]) ** 2) * mm).sum(1) / mm.sum(1).clamp(min=1)
                    feats[f'std{L}'][idx] = var.sqrt().cpu().numpy()
            del hs

    run(order, torch.float16)
    bad = np.where(~np.all([np.isfinite(f).all(1) for f in feats.values()], axis=0))[0]
    if len(bad):
        log(f'{len(bad)} non-finite rows; recomputing under bf16 autocast')
        run(bad, torch.bfloat16)
    for f in feats.values():
        np.nan_to_num(f, copy=False, posinf=0, neginf=0)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return feats

# %% [markdown]
# ## Heads
# Plain heads: StandardScaler + strongly regularised logistic regression per view; the test side is
# standardised with test statistics. Centred heads: training prompts centred within random chunks of
# 2/3/4/6 passages (stacked), test passages centred within their topic cluster; singletons keep plain.
# Log-probabilities are averaged over views.

# %%
def center(X, groups_):
    X = X.copy()
    for g in np.unique(groups_):
        i = groups_ == g
        X[i] -= X[i].mean(0)
    return X


def random_chunks(groups_, size, rng):
    """Split every group into random chunks of `size` members; returns a chunk label per row."""
    chunk = np.empty(len(groups_), dtype=object)
    for g in np.unique(groups_):
        members = rng.permutation(np.where(groups_ == g)[0])
        for c, start in enumerate(range(0, len(members), size)):
            chunk[members[start:start + size]] = f'{g}_{c}'
    return chunk


def view_heads(X_tr, X_te, C=HEAD_C):
    sc = StandardScaler().fit(X_tr)
    plain = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(X_tr), y)
    te_std = (X_te - X_te.mean(0)) / (X_te.std(0) + 1e-6) if len(X_te) >= 50 else sc.transform(X_te)
    lp_plain = plain.predict_log_proba(te_std)
    rng = np.random.default_rng(SEED)
    chunkings = [random_chunks(groups, s, rng) for s in CENTRE_CHUNKS]
    Xc = np.concatenate([center(X_tr, ch) for ch in chunkings])
    sc_c = StandardScaler().fit(Xc)
    cen = LogisticRegression(C=C, max_iter=3000).fit(sc_c.transform(Xc), np.tile(y, len(chunkings)))
    lp_cen = cen.predict_log_proba(sc_c.transform(center(X_te, test_clusters)))
    lp_cen[single] = lp_plain[single]
    return lp_plain, lp_cen


COMP = {}
if USE_GPU:
    all_texts = list(texts) + list(test_texts)
    for name, spec in BACKBONES.items():
        try:
            path = find_dir(spec['match'])
            log(f'{name}: {path}')
            feats = extract(path, spec['views'], all_texts)
            log(f'{name}: features done')
            parts = Parallel(n_jobs=4)(delayed(view_heads)(f[:len(train)], f[len(train):]) for f in feats.values())
            COMP[f'{name}|plain'] = np.mean([p for p, _ in parts], 0)
            COMP[f'{name}|centred'] = np.mean([c for _, c in parts], 0)
            log(f'{name}: heads done')
            del feats, parts
            gc.collect()
        except Exception:
            log(f'!! {name} failed, skipped\n{traceback.format_exc()}')

# %% [markdown]
# ## Frozen bidirectional encoders
# DeBERTa-v3-large, ELECTRA-large discriminator and the desklib AI-text detector (a DeBERTa-v3-large fine-tune),
# fp32, masked mean over all tokens ("mean") or over stop-word and punctuation tokens only ("style"). Weights come
# from Lucas Boesen's public kernel outputs; the idea and the style pooling from his
# [LoRA x Adaptive Centering](https://www.kaggle.com/code/lucasboesen/lora-x-adaptive-centering).
# Same plain and centred heads as the decoder backbones.

# %%
ENCODERS = {'debv3l': dict(dir='deberta-v3-large', views=ENC_VIEWS['debv3l']),
            'electl': dict(dir='electra-large-discriminator', views=ENC_VIEWS['electl']),
            'desk': dict(dir='desklib-detector', views=ENC_VIEWS['desk'])}


def extract_encoder(path, views, all_texts, bs=16, max_len=512):
    import torch
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModel.from_pretrained(path, dtype=torch.float32).to('cuda:0').eval()
    func = frozenset(ENGLISH_STOP_WORDS)
    smask = torch.tensor([(t.strip().lower() in func) or bool(re.fullmatch(r'\s*[^\w\s]+\s*', t))
                          for t in (tok.decode([i]) for i in range(len(tok)))], device='cuda:0')
    feats = {v: np.zeros((len(all_texts), model.config.hidden_size), np.float32) for v in views}
    order = np.argsort([len(t) for t in all_texts])
    with torch.inference_mode():
        for b0 in range(0, len(order), bs):
            idx = order[b0:b0 + bs]
            enc = tok([all_texts[i] for i in idx], padding=True, truncation=True, max_length=max_len,
                      return_tensors='pt').to('cuda:0')
            hs = model(**enc, output_hidden_states=True).hidden_states
            m = enc['attention_mask'].unsqueeze(-1).float()
            ms = m * smask[enc['input_ids']].unsqueeze(-1).float()
            for v in views:
                w = ms if v.startswith('style') else m
                L = int(re.sub(r'\D', '', v))
                feats[v][idx] = ((hs[L].float() * w).sum(1) / w.sum(1).clamp(min=1)).cpu().numpy()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return {v: np.nan_to_num(f) for v, f in feats.items()}


if USE_GPU:
    for name, spec in ENCODERS.items():
        if not spec['views']:
            continue
        try:
            hits = sorted(glob.glob(f'/kaggle/input/**/{spec["dir"]}/config.json', recursive=True))
            assert hits, f'attach the kernel output holding {spec["dir"]}'
            path = os.path.dirname(hits[0])
            log(f'{name}: {path}')
            feats = extract_encoder(path, spec['views'], all_texts)
            parts = Parallel(n_jobs=4)(delayed(view_heads)(f[:len(train)], f[len(train):], ENC_C) for f in feats.values())
            COMP[f'{name}|plain'] = np.mean([p for p, _ in parts], 0)
            COMP[f'{name}|centred'] = np.mean([c for _, c in parts], 0)
            log(f'{name}: heads done')
            del feats, parts
            gc.collect()
        except Exception:
            log(f'!! {name} failed, skipped\n{traceback.format_exc()}')

# %% [markdown]
# ## LoRA fine-tuned Gemma-4-12B and Qwen3-8B-Base
# Trained here on all training passages, one run per T4 at a time (about 95 minutes for the three runs): LoRA r=16,
# alpha 32 on every linear layer of the first 24 blocks of a frozen fp16 base, and a LayerNorm + linear head over
# position-0-free mean pools of 8 layers. 3 epochs, cosine schedule, gradient checkpointing. Held-out prompt fold:
# Qwen3-8B 0.485 / 0.463 (seeds 42 / 7), Gemma-4-12B 0.472, Qwen3-14B (16 layers, not used) 0.432. 5 epochs overfit
# (0.456). The branch is the weighted mean of the runs' log-probabilities: Gemma 1/2, each Qwen seed 1/4.

# %%
LORA = dict(r=16, alpha=32, dropout=0.05, lr=1e-4, head_lr=1e-3, wd=0.01, epochs=3, warmup=0.1, batch=8, accum=2,
            max_len=448, head_dropout=0.1)
# Layers kept and layers pooled per base; depth is bounded by T4 memory (the input embedding is trimmed to the
# token ids that occur, which saves 1-2 GB).
LORA_BACKBONES = {'qwen3-8b-base': dict(depth=24, pool_layers=[2, 4, 6, 8, 12, 16, 20, 24]),
                  'gemma4-12b': dict(depth=24, pool_layers=[2, 4, 8, 12, 14, 16, 20, 24])}
# (base, seed, weight) runs, longest first; the LoRA branch is their weighted mean log-probability.
LORA_RUNS = [('gemma4-12b', 42, 1.0), ('qwen3-8b-base', 42, 0.5), ('qwen3-8b-base', 7, 0.5)]


def lora_train_predict(model_dir, spec, texts_fit, y_fit, texts_pred, device, seed, load_lock):
    import math

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    torch.cuda.set_device(device)  # per thread
    torch.cuda.manual_seed(seed)

    class LoRALinear(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.lora_A = nn.Parameter(torch.empty(LORA['r'], base.in_features, device=base.weight.device))
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, LORA['r'], device=base.weight.device))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            self.drop = nn.Dropout(LORA['dropout'])

        def forward(self, x):
            return self.base(x) + F.linear(F.linear(self.drop(x), self.lora_A), self.lora_B) * (LORA['alpha'] / LORA['r'])

    pool_layers = spec['pool_layers']
    with load_lock:  # one load at a time: host RAM, and the CPU generator that seeds the head
        tok = AutoTokenizer.from_pretrained(model_dir)
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        bos = [tok.bos_token_id] if tok.bos_token_id is not None and tok('a')['input_ids'][:1] == [tok.bos_token_id] else []

        def encode(ts):
            ids = tok(list(ts), add_special_tokens=False, truncation=True, max_length=LORA['max_len'] - 1 - len(bos))['input_ids']
            return [bos + x + [tok.eos_token_id] for x in ids]

        ids_fit, ids_pred = encode(texts_fit), encode(texts_pred)
        cfg = AutoConfig.from_pretrained(model_dir)
        tcfg = cfg.get_text_config() if hasattr(cfg, 'get_text_config') else cfg
        tcfg.num_hidden_layers = spec['depth']
        if getattr(tcfg, 'layer_types', None) is not None:
            tcfg.layer_types = tcfg.layer_types[:spec['depth']]
        full = AutoModel.from_pretrained(model_dir, config=cfg, dtype=torch.float16, device_map={'': device})
        backbone = full.language_model if hasattr(full, 'language_model') else full
        del full
        gc.collect()
        for p in backbone.parameters():
            p.requires_grad_(False)
        # keep only the token ids that occur; every vocab-sized embedding is trimmed the same way
        used = np.unique(np.concatenate([np.concatenate(ids_fit), np.concatenate(ids_pred), [pad]]))
        vocab = backbone.get_input_embeddings().num_embeddings
        remap = np.full(max(vocab, used.max() + 1), -1)
        remap[used] = np.arange(len(used))
        keep = torch.as_tensor(used, device=device)
        for m in backbone.modules():
            if isinstance(m, nn.Embedding) and m.num_embeddings == vocab:
                m.weight = nn.Parameter(m.weight.data[keep].clone(), requires_grad=False)
                m.num_embeddings, m.padding_idx = len(used), None
        ids_fit, ids_pred = [remap[x].tolist() for x in ids_fit], [remap[x].tolist() for x in ids_pred]
        pad = int(remap[pad])
        torch.cuda.empty_cache()
        for layer in backbone.layers:  # LoRA on every linear layer of every kept block
            for name, mod in list(layer.named_modules()):
                if isinstance(mod, nn.Linear):
                    parent = layer.get_submodule(name.rsplit('.', 1)[0]) if '.' in name else layer
                    setattr(parent, name.rsplit('.', 1)[-1], LoRALinear(mod))
        backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        torch.default_generator.manual_seed(seed)
        norms = nn.ModuleList([nn.LayerNorm(tcfg.hidden_size) for _ in pool_layers]).to(device)
        head = nn.Sequential(nn.Dropout(LORA['head_dropout']), nn.Linear(tcfg.hidden_size * len(pool_layers), K)).to(device)
        log(f'lora {model_dir.rstrip("/").split("/")[-2]} seed {seed} on {device}: vocab {vocab} -> {len(used)}, '
            f'mem {torch.cuda.memory_allocated(device) / 2**30:.1f} GiB')
    lora_params = [p for n, p in backbone.named_parameters() if 'lora_' in n]
    head_params = list(norms.parameters()) + list(head.parameters())

    def collate(ids, rows):
        L = max(len(ids[i]) for i in rows)
        x = torch.full((len(rows), L), pad, dtype=torch.long)
        m = torch.zeros((len(rows), L), dtype=torch.long)
        for r, i in enumerate(rows):
            x[r, :len(ids[i])] = torch.tensor(ids[i])
            m[r, :len(ids[i])] = 1
        return x.to(device), m.to(device)

    def forward(x, m):
        hs = backbone(input_ids=x, attention_mask=m, output_hidden_states=True, use_cache=False).hidden_states
        mm = m.unsqueeze(-1).float()
        mm[:, 0] = 0  # position 0 is an attention sink
        z = torch.cat([nrm((hs[L].float() * mm).sum(1) / mm.sum(1).clamp(min=1))
                       for nrm, L in zip(norms, pool_layers)], -1)
        return head(z)

    opt = torch.optim.AdamW([{'params': lora_params, 'lr': LORA['lr']}, {'params': head_params, 'lr': LORA['head_lr']}],
                            weight_decay=LORA['wd'])
    total = math.ceil(len(ids_fit) / LORA['batch'] / LORA['accum']) * LORA['epochs']
    warm = int(total * LORA['warmup'])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    scaler = torch.amp.GradScaler('cuda')
    rng = np.random.default_rng(seed)
    lengths = np.array([len(x) for x in ids_fit])
    for ep in range(LORA['epochs']):
        backbone.train(), norms.train(), head.train()
        order = rng.permutation(len(ids_fit))
        batches = []
        for s in range(0, len(order), LORA['batch'] * 16):  # length-grouped random batches
            chunk = sorted(order[s:s + LORA['batch'] * 16], key=lambda i: lengths[i])
            batches += [chunk[b:b + LORA['batch']] for b in range(0, len(chunk), LORA['batch'])]
        batches = [batches[i] for i in rng.permutation(len(batches))]
        seen, run_loss = 0, 0.0
        for bi, rows in enumerate(batches):
            x, m = collate(ids_fit, rows)
            with torch.autocast('cuda', dtype=torch.float16):
                logits = forward(x, m)
            loss = F.cross_entropy(logits.float(), torch.tensor(y_fit[rows], device=device)) / LORA['accum']
            scaler.scale(loss).backward()
            run_loss, seen = run_loss + loss.item() * LORA['accum'] * len(rows), seen + len(rows)
            if (bi + 1) % LORA['accum'] == 0 or bi == len(batches) - 1:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
        log(f'lora {model_dir.rstrip("/").split("/")[-2]} seed {seed} epoch {ep}: train loss {run_loss / seen:.4f}')

    backbone.eval(), norms.eval(), head.eval()
    out = np.zeros((len(ids_pred), K), dtype=np.float32)
    order = np.argsort([-len(x) for x in ids_pred])
    with torch.inference_mode():
        for b in range(0, len(order), 16):
            rows = order[b:b + 16]
            x, m = collate(ids_pred, rows)
            with torch.autocast('cuda', dtype=torch.float16):
                out[rows] = F.log_softmax(forward(x, m).float(), -1).cpu().numpy()
    del backbone, norms, head, opt
    gc.collect()
    torch.cuda.empty_cache()
    return out


def lora_run(run, devices, load_lock):
    name, seed, _ = run
    device = devices.get()  # a free T4; returned when the run ends
    try:
        lp = lora_train_predict(find_dir(BACKBONES[name]['match']), LORA_BACKBONES[name], texts, y, test_texts,
                                device, seed, load_lock)
        log(f'lora {name} seed {seed} done')
        return lp
    except Exception:
        log(f'!! LoRA {name} seed {seed} failed, skipped\n{traceback.format_exc()}')
    finally:
        devices.put(device)


if USE_GPU and WEIGHTS.get('lora', 0) > 0:
    import queue
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import torch
    try:
        devices, lock = queue.Queue(), threading.Lock()
        for d in range(torch.cuda.device_count()):
            devices.put(f'cuda:{d}')
        with ThreadPoolExecutor(torch.cuda.device_count()) as ex:  # one run per T4 at a time
            outs = list(ex.map(lambda r: lora_run(r, devices, lock), LORA_RUNS))
        done = [(lp, w) for lp, (_, _, w) in zip(outs, LORA_RUNS) if lp is not None]
        if done:
            COMP['lora'] = sum(w * lp for lp, w in done) / sum(w for _, w in done)
        log(f'lora done: {len(done)} of {len(LORA_RUNS)} runs')
    except Exception:
        log(f'!! LoRA branch failed, skipped\n{traceback.format_exc()}')

# %% [markdown]
# ## Text branches
# SVM: case-sensitive char 1-5 + word 1-2 TF-IDF + style counts, sigmoid calibration on inner
# prompt-grouped folds. 4-view TF-IDF LR: char 3-5, word 1-3, word-shape text and function-word text.

# %%
class StyleCounts(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for t in X:
            n, w = len(t), t.split()
            rows.append([np.log1p(n), np.log1p(len(w)), t.count('\n') / max(n, 1) * 100, t.count('\n\n'),
                         t.count('—'), t.count('–'), t.count(','), t.count('.'), t.count(';'), t.count(':'),
                         t.count('"'), t.count("'"), t.count('’'), t.count('“'), t.count('*'), t.count('#'),
                         t.count('('), t.count('-'), sum(c.isupper() for c in t) / max(n, 1),
                         np.mean([len(x) for x in w]) if w else 0, len(re.findall(r'[.!?]', t)) / max(len(w), 1),
                         t.count('!'), t.count('?'), t.count('…'), t.count('...')])
        return np.asarray(rows, dtype=np.float64)


def make_svm():
    feats = FeatureUnion([
        ('char', TfidfVectorizer(analyzer='char', ngram_range=(1, 5), sublinear_tf=True, lowercase=False,
                                 min_df=2, max_features=300_000)),
        ('word', TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=False, min_df=2,
                                 token_pattern=r'\S+')),
        ('style', make_pipeline(StyleCounts(), StandardScaler())),
    ], transformer_weights={'char': 1.0, 'word': 1.0, 'style': 0.3})
    return Pipeline([('feats', feats), ('svm', LinearSVC(C=1.0, max_iter=5000, random_state=SEED))])


inner = list(GroupKFold(INNER_FOLDS).split(texts, y, groups))
svm = CalibratedClassifierCV(make_svm(), method='sigmoid', cv=inner, ensemble=False).fit(texts, y)
COMP['svm'] = np.log(np.clip(svm.predict_proba(test_texts), 1e-12, 1))
log('svm done')

FUNCTION_WORDS = set((
    'a about above after again against all am an and any are as at be because been before being below between both '
    'but by can could did do does doing down during each few for from further had has have having he her here hers '
    'herself him himself his how i if in into is it its itself just me more most my myself no nor not now of off on '
    'once only or other our ours ourselves out over own same she should so some such than that the their theirs them '
    'themselves then there these they this those through to too under until up very was we were what when where which '
    'while who whom why will with would you your yours yourself yourselves yet even still never always every rather '
    'perhaps almost quite simply truly deeply instead whether though although thus hence therefore however').split())
shape_text = lambda t: re.sub(r"[^\W\d_]+", lambda m: 'X' if m[0].isupper() else 'x', t)
function_text = lambda t: ' '.join(w.lower() if w.lower() in FUNCTION_WORDS or not w.isalnum() else 'CONTENT'
                                   for w in re.findall(r"\w+|[^\w\s]", t))
if WEIGHTS.get('tfidf4', 0) > 0:
    A, B = [], []
    for fn, opts, w in [(lambda t: t, dict(analyzer='char', ngram_range=(3, 5), max_features=250000), 1.0),
                        (lambda t: t, dict(analyzer='word', ngram_range=(1, 3), max_features=180000,
                                           token_pattern=r"(?u)\b\w+\b|[^\w\s]"), 0.7),
                        (shape_text, dict(analyzer='char', ngram_range=(2, 6), max_features=60000), 0.5),
                        (function_text, dict(analyzer='word', ngram_range=(1, 3), max_features=50000, token_pattern=r"\S+"), 0.5)]:
        v = TfidfVectorizer(min_df=2, sublinear_tf=True, lowercase=False, **opts)
        A.append(v.fit_transform([fn(t) for t in texts]) * w)
        B.append(v.transform([fn(t) for t in test_texts]) * w)
    COMP['tfidf4'] = LogisticRegression(C=20, max_iter=3000).fit(hstack(A).tocsr(), y).predict_log_proba(hstack(B).tocsr())
    del A, B
    log('tfidf4 done')

# %% [markdown]
# ## Blend, distinct-author decoding, submission
# Weighted sum of log-probabilities; branches that failed to run drop out. Then, inside every topic cluster of 2-6
# test passages, the posterior (at temperature 0.25) is replaced by its exact marginals under the constraint that the
# passages have distinct authors (one answer per model per prompt). Dynamic program from
# [Kirill Tymchishin's conditional author decoding](https://www.kaggle.com/code/kirilltym/0-520-conditional-author-decoding).
# Simulated gain at 1 / 2 / 3 / 4 passages per prompt: -0.1 / +0.2 / +0.7 / +1.4.

# %%
DECODE_T, DECODE_MAX = 0.25, 6


def exclusive_marginals(p):
    """Marginals of p (n passages x K authors) given that the n passages have distinct authors."""
    p = p / p.sum(1, keepdims=True)
    n, k = p.shape
    if n <= 1:
        return p.copy()
    full = (1 << n) - 1
    f, b = np.zeros((k + 1, 1 << n)), np.zeros((k + 1, 1 << n))
    f[0, 0] = b[k, 0] = 1.0
    for c in range(k):  # forward: authors < c assigned to the passage subset `mask`
        f[c + 1] = f[c]
        for mask in range(1, full + 1):
            for i in range(n):
                if mask & 1 << i:
                    f[c + 1, mask] += p[i, c] * f[c, mask ^ 1 << i]
    for c in range(k - 1, -1, -1):  # backward: authors >= c
        b[c] = b[c + 1]
        for mask in range(1, full + 1):
            for i in range(n):
                if mask & 1 << i:
                    b[c, mask] += p[i, c] * b[c + 1, mask ^ 1 << i]
    z = f[k, full]
    if z <= np.finfo(float).tiny:
        return p.copy()
    q = np.zeros_like(p)
    for i in range(n):
        rest = full ^ 1 << i
        for c in range(k):
            s = rest
            while True:
                q[i, c] += p[i, c] * f[c, s] * b[c + 1, rest ^ s] / z
                if s == 0:
                    break
                s = s - 1 & rest
    return q / q.sum(1, keepdims=True)


def distinct_author_decode(S, groups_):
    P = np.exp(DECODE_T * (S - S.max(1, keepdims=True)))
    P /= P.sum(1, keepdims=True)
    for g in np.unique(groups_):
        m = np.flatnonzero(groups_ == g)
        if 1 < len(m) <= DECODE_MAX:
            P[m] = exclusive_marginals(P[m])
    return P


used = {k: w for k, w in WEIGHTS.items() if k in COMP and w > 0}
log(f'blend weights {used}')
logP = sum(w * COMP[k] for k, w in used.items())
pred = distinct_author_decode(logP, test_clusters).argmax(1)
log(f'distinct-author decoding changed {(pred != logP.argmax(1)).sum()} of {len(pred)} predictions')
sub = pd.DataFrame({'id': test_ids, 'model': LABELS[pred]})
assert list(sub.columns) == ['id', 'model'] and sub.id.is_unique and len(sub) == len(test)
assert sub.model.isin(LABELS).all() and sub.notna().all().all()
sub.to_parquet(OUT / 'submission.parquet', index=False)
np.savez_compressed(OUT / 'test_logp.npz', labels=LABELS, ids=test_ids, clusters=test_clusters, **COMP)
log(f'wrote {len(sub)} rows; prediction histogram {np.bincount(pred, minlength=K).tolist()}')
print(sub.head().to_string(index=False))
