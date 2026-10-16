# %% [markdown]
# # Name That LLM v5 (version 2): multi-backbone frozen heads + LoRA, small-group centring
#
# Version 1 (public LB 0.475): calibrated SVM + Qwen3-8B-Base plain and chunk-centred heads.
# Version 2 adds:
# * **Position-0-free pooling.** The first token is an attention sink with huge activations; mean pooling
#   now skips it (and skips BOS where the tokenizer adds one). Token-std pooling at a few layers.
# * **More backbones**: Qwen3.5-9B, Gemma-4-12B and Qwen3-14B-Base next to Qwen3-8B-Base, each with
#   plain heads and chunk-centred heads on its best early layers.
# * **Test-time standardisation** for plain heads: the scaler is fitted on the test features, removing the
#   global shift between training prompts and unseen prompts (+0.5 to +1.0 balanced accuracy in simulation).
# * A 4-view TF-IDF logistic regression next to the SVM.
# * The code for a LoRA fine-tuned Qwen3-8B-Base branch is included but switched off (weight 0) until its
#   checkpoint is published.
#
# Validation: prompt-grouped 5-fold CV, with the hidden test simulated as 2-3 passages per unseen prompt
# (the structure that matched every leaderboard result so far). Blend weights come from that simulation.
#
# | Setup (simulated 2 / 3 passages per prompt) | k=2 | k=3 |
# |---|---|---|
# | Version 1: SVM + Qwen3-8B plain + centred | 0.500 | 0.510 |
# | SVM + Qwen3.5-9B plain + centred | 0.532 | 0.529 |
# | Version 2: all branches, tuned weights | 0.528 | 0.542 |
#
# Single backbones, four best layers, plain heads with test standardisation (full 5-fold OOF):
# Qwen3.5-9B 0.468, Gemma-4-12B 0.465, Qwen3-8B 0.464, Qwen3-14B 0.461. Text: SVM 0.372, 4-view TF-IDF 0.385.
#
# Settings: GPU T4 x2, internet off. Inputs: competition data, `qwen-lm/qwen-3/transformers/8b-base`,
# `qwen-lm/qwen-3/transformers/14b-base`, `google/gemma-4/transformers/gemma-4-12b`,
# dataset `bbucxi/qwen35-9b-safetensors`.
#
# Credits: the Qwen3.5-9B / Gemma-4 direction, position-0-free pooling, test standardisation and the
# 4-view TF-IDF come from [Ahmed Berat Özer's pipeline](https://www.kaggle.com/code/ahmedberatozer/name-that-llm-d);
# the Qwen3-14B and token-std views from [Rudra's Qwen fusion](https://www.kaggle.com/code/rudrabhaskar/0-490-highest-public-notebook-qwen3-fusion)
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
# Log-space blend weights, from coordinate ascent on the 2-3-passages-per-prompt simulation (exp011).
WEIGHTS = {'svm': 0.5, 'tfidf4': 1.0,
           'qwen35-9b|plain': 1.0, 'qwen35-9b|centred': 1.0,
           'qwen3-8b-base|plain': 0.5, 'qwen3-8b-base|centred': 0.25,
           'gemma4-12b|plain': 1.0, 'gemma4-12b|centred': 1.0,
           'qwen3-14b-base|plain': 1.5, 'qwen3-14b-base|centred': 1.0,
           'lora': 0.0}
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


def view_heads(X_tr, X_te):
    sc = StandardScaler().fit(X_tr)
    plain = LogisticRegression(C=HEAD_C, max_iter=3000).fit(sc.transform(X_tr), y)
    te_std = (X_te - X_te.mean(0)) / (X_te.std(0) + 1e-6) if len(X_te) >= 50 else sc.transform(X_te)
    lp_plain = plain.predict_log_proba(te_std)
    rng = np.random.default_rng(SEED)
    chunkings = [random_chunks(groups, s, rng) for s in CENTRE_CHUNKS]
    Xc = np.concatenate([center(X_tr, ch) for ch in chunkings])
    sc_c = StandardScaler().fit(Xc)
    cen = LogisticRegression(C=HEAD_C, max_iter=3000).fit(sc_c.transform(Xc), np.tile(y, len(chunkings)))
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
# ## LoRA fine-tuned Qwen3-8B-Base
# Trained by `qasminumber/ntl-lora` on all training data: LoRA r=16 on every linear layer of the first
# 24 blocks, LayerNorm + linear head over position-0-free mean pools of layers 2-24. Merged into the base
# weights here (W += B·A·alpha/r).

# %%
def lora_logp(ckpt, cfg_json, model_dir, texts_):
    import torch
    import torch.nn.functional as F
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    a = json.loads(Path(cfg_json).read_text())
    assert a['labels'] == LABELS.tolist()
    state = torch.load(ckpt, map_location='cpu')
    cfg = AutoConfig.from_pretrained(model_dir)
    cfg.num_hidden_layers = a['depth']
    model = AutoModel.from_pretrained(model_dir, config=cfg, dtype=torch.float16, device_map={'': 'cuda:0'}).eval()
    mods = dict(model.named_modules())
    scale = a['alpha'] / a['r']
    with torch.no_grad():
        for k in [k for k in state if k.endswith('.lora_A')]:
            name = k[len('backbone.'):-len('.lora_A')]
            A = state[k].float().cuda()
            B = state[k.replace('.lora_A', '.lora_B')].float().cuda()
            W = mods[name].weight
            W.add_(((B @ A) * scale).to(W.dtype))
    H = cfg.hidden_size
    norms = [torch.nn.LayerNorm(H).cuda() for _ in a['pool_layers']]
    for i, n in enumerate(norms):
        n.load_state_dict({'weight': state[f'norms.{i}.weight'], 'bias': state[f'norms.{i}.bias']})
    Wh, bh = state['head.1.weight'].cuda(), state['head.1.bias'].cuda()
    tok = AutoTokenizer.from_pretrained(model_dir)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = tok(list(texts_), add_special_tokens=False, truncation=True, max_length=a['max_len'] - 1)['input_ids']
    ids = [x + [tok.eos_token_id] for x in ids]
    order = np.argsort([-len(x) for x in ids])
    out = np.zeros((len(ids), K), dtype=np.float32)
    with torch.inference_mode():
        for b in range(0, len(order), 16):
            rows = order[b:b + 16]
            L = max(len(ids[i]) for i in rows)
            x = torch.full((len(rows), L), pad, dtype=torch.long)
            m = torch.zeros((len(rows), L), dtype=torch.long)
            for r, i in enumerate(rows):
                x[r, :len(ids[i])] = torch.tensor(ids[i])
                m[r, :len(ids[i])] = 1
            x, m = x.cuda(), m.cuda()
            with torch.autocast('cuda', dtype=torch.float16):
                hs = model(input_ids=x, attention_mask=m, output_hidden_states=True, use_cache=False).hidden_states
            mm = m.unsqueeze(-1).float()
            mm[:, 0] = 0
            z = torch.cat([nrm((hs[Lp].float() * mm).sum(1) / mm.sum(1).clamp(min=1))
                           for nrm, Lp in zip(norms, a['pool_layers'])], -1)
            out[rows] = F.log_softmax(z @ Wh.T + bh, -1).cpu().numpy()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


if USE_GPU and WEIGHTS.get('lora', 0) > 0:
    try:
        ckpt = sorted(glob.glob('/kaggle/input/**/lora_full.pt', recursive=True))[0]
        COMP['lora'] = lora_logp(ckpt, ckpt.replace('.pt', '.json'), find_dir(BACKBONES['qwen3-8b-base']['match']), test_texts)
        log('lora done')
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
# ## Blend and write the submission
# Weighted sum of log-probabilities; branches that failed to run drop out.

# %%
used = {k: w for k, w in WEIGHTS.items() if k in COMP and w > 0}
log(f'blend weights {used}')
logP = sum(w * COMP[k] for k, w in used.items())
pred = logP.argmax(1)
sub = pd.DataFrame({'id': test_ids, 'model': LABELS[pred]})
assert list(sub.columns) == ['id', 'model'] and sub.id.is_unique and len(sub) == len(test)
assert sub.model.isin(LABELS).all() and sub.notna().all().all()
sub.to_parquet(OUT / 'submission.parquet', index=False)
np.savez_compressed(OUT / 'test_logp.npz', labels=LABELS, ids=test_ids, clusters=test_clusters, **COMP)
log(f'wrote {len(sub)} rows; prediction histogram {np.bincount(pred, minlength=K).tolist()}')
print(sub.head().to_string(index=False))
