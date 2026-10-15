# %% [markdown]
# # Name That LLM v4: SVM + small-group-centred Qwen3-1.7B heads
#
# * SVM branch as in v1: sigmoid-calibrated LinearSVC over char/word TF-IDF and style counts.
# * Qwen branch: mean-pooled Qwen3-1.7B-Base hidden states (layers 14/17/20/22) are centred within
#   their prompt group before the logistic head, so topic cancels and style offsets remain.
#   Test groups are topic clusters recovered from the text.
# * New in v4: LB results (v2 0.427, v3 0.444) fit a test with only ~2-3 passages per prompt. Train
#   prompts are therefore centred within random chunks of 2/3/4/6 passages (stacked), which matches
#   small test groups; centring now applies from cluster size 2; assignment is dropped (neutral on LB).
#
# Simulated test with 2 / 3 / 6 passages per prompt: plain 0.439 / 0.448 / 0.435,
# v3-style 0.435 / 0.478 / 0.507, v4 0.456 / 0.487 / 0.517 (exp003).
# Interactive runs also do 5-fold prompt-grouped CV; the hidden scoring rerun skips CV.
#
# Settings: GPU T4 x2, internet off, inputs = competition data + `qwen-lm/qwen-3/transformers/1.7b-base`.

# %%
import gc
import glob
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

IS_RERUN = bool(os.getenv('KAGGLE_IS_COMPETITION_RERUN'))
RUN_CV = not IS_RERUN
USE_QWEN = os.getenv('NTL_NO_QWEN') is None  # local smoke tests without a GPU set NTL_NO_QWEN=1
SEED = 42
N_FOLDS, INNER_FOLDS = 5, 3
HEAD_LAYERS = (17, 20)
SAVE_LAYERS = (8, 12, 14, 16, 17, 18, 19, 20, 21, 22, 24, 26, 28)
QWEN_C = 0.005
CENTRED_LAYERS, CENTRED_C = (14, 17, 20, 22), 0.002
CENTRE_CHUNKS = (2, 3, 4, 6)  # train prompts are centred within random chunks of each size, stacked
MIN_CLUSTER = 2  # singleton clusters keep plain heads: centring one passage erases it
SVM_WEIGHT = 0.5
CLUSTER_THRESH = 0.9  # average-linkage cosine distance cut; ARI ≈ 0.95 vs true prompts on train
MAX_LEN, BATCH = 512, 16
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
folds = list(GroupKFold(N_FOLDS).split(texts, y, groups))
log(f'data {DATA} | train {train.shape} | test {test.shape} | rerun {IS_RERUN}')

# %% [markdown]
# ## Frozen Qwen3-1.7B-Base embeddings
# Mean-pooled hidden states (padding excluded), one model copy per GPU, fp16 with an fp32 redo for
# any row that comes out non-finite.

# %%
def find_qwen_dir():
    for cfg in sorted(glob.glob('/kaggle/input/**/config.json', recursive=True)):
        try:
            c = json.load(open(cfg))
        except (OSError, ValueError):
            continue
        if (c.get('model_type') == 'qwen3' and c.get('hidden_size') == 2048
                and c.get('num_hidden_layers') == 28 and 'base' in cfg.lower()):
            return os.path.dirname(cfg)
    raise FileNotFoundError('Attach qwen-lm/qwen-3/transformers/1.7b-base')


def embed(texts, model_dir):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir)
    tok.padding_side = 'right'
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    n_gpu = torch.cuda.device_count()
    assert n_gpu > 0, 'Enable a GPU accelerator'
    lengths = np.array([len(ids) for ids in tok(texts, add_special_tokens=False)['input_ids']])
    order = np.argsort(-lengths)  # longest first: any OOM shows up immediately
    out = np.zeros((len(texts), len(SAVE_LAYERS), 2048), dtype=np.float32)

    def run(device, rows, dtype):
        model = AutoModel.from_pretrained(model_dir, dtype=dtype).to(device).eval()
        for b in range(0, len(rows), BATCH):
            idx = rows[b:b + BATCH]
            enc = tok([texts[i] for i in idx], return_tensors='pt', padding=True, truncation=True,
                      max_length=MAX_LEN, add_special_tokens=False).to(device)
            with torch.inference_mode():
                hs = model(**enc, output_hidden_states=True).hidden_states
                m = enc['attention_mask'].unsqueeze(-1).float()
                pooled = torch.stack([(hs[L].float() * m).sum(1) / m.sum(1) for L in SAVE_LAYERS], 1)
            out[idx] = pooled.cpu().numpy()
        del model
        torch.cuda.empty_cache()

    with ThreadPoolExecutor(n_gpu) as pool:
        jobs = [pool.submit(run, f'cuda:{g}', order[g::n_gpu], torch.float16) for g in range(n_gpu)]
        for j in jobs:
            j.result()
    bad = np.where(~np.isfinite(out).all(axis=(1, 2)))[0]
    if len(bad):
        log(f'{len(bad)} non-finite fp16 rows; recomputing in fp32')
        run('cuda:0', bad, torch.float32)
    assert np.isfinite(out).all()
    log(f'embedded {len(texts)} texts on {n_gpu} GPU(s); max tokens {lengths.max()}')
    return out


if USE_QWEN:
    qwen_dir = find_qwen_dir()
    log(f'qwen {qwen_dir}')
    E = embed(list(texts) + list(test_texts), qwen_dir)
    E_tr, E_te = E[:len(train)], E[len(train):]
    del E
    gc.collect()

# %% [markdown]
# ## Branches
# Qwen: StandardScaler + strongly regularised logistic head per layer, probabilities averaged.
# SVM: case-sensitive char 1–5 + word 1–2 TF-IDF + style counts, sigmoid calibration on inner
# prompt-grouped folds (whole pipeline refit per inner fold).

# %%
def qwen_proba(E_fit, y_fit, E_pred):
    if not USE_QWEN:
        return np.full((len(E_pred), K), 1 / K)
    P = np.zeros((len(E_pred), K))
    for L in HEAD_LAYERS:
        j = SAVE_LAYERS.index(L)
        head = make_pipeline(StandardScaler(), LogisticRegression(C=QWEN_C, max_iter=5000))
        head.fit(E_fit[:, j], y_fit)
        assert list(head.classes_) == list(range(K))
        P += head.predict_proba(E_pred[:, j]) / len(HEAD_LAYERS)
    return P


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


def qwen_centred_proba(E_fit, y_fit, groups_fit, E_pred, clusters_pred, plain_pred):
    """Heads on group-centred embeddings; rows in clusters smaller than MIN_CLUSTER keep `plain_pred`.
    Training rows are centred within random chunks of each CENTRE_CHUNKS size and stacked."""
    if not USE_QWEN:
        return plain_pred
    rng = np.random.default_rng(SEED)
    chunkings = [random_chunks(groups_fit, size, rng) for size in CENTRE_CHUNKS]
    y_stack = np.tile(y_fit, len(chunkings))
    P = np.zeros((len(E_pred), K))
    for L in CENTRED_LAYERS:
        j = SAVE_LAYERS.index(L)
        head = make_pipeline(StandardScaler(), LogisticRegression(C=CENTRED_C, max_iter=3000))
        head.fit(np.concatenate([center(E_fit[:, j], ch) for ch in chunkings]), y_stack)
        assert list(head.classes_) == list(range(K))
        P += head.predict_proba(center(E_pred[:, j], clusters_pred)) / len(CENTRED_LAYERS)
    small = np.unique(clusters_pred, return_inverse=True, return_counts=True)
    small = small[2][small[1]] < MIN_CLUSTER
    P[small] = plain_pred[small]
    return P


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


def svm_proba(texts_fit, y_fit, groups_fit, texts_pred):
    inner = list(GroupKFold(INNER_FOLDS).split(texts_fit, y_fit, groups_fit))
    cal = CalibratedClassifierCV(make_svm(), method='sigmoid', cv=inner, ensemble=False)
    cal.fit(texts_fit, y_fit)
    assert list(cal.classes_) == list(range(K))
    return cal.predict_proba(texts_pred)


def blend(p_svm, p_qwen):
    """Weighted mean of log-probabilities (unnormalised; row shifts do not change argmax or assignment)."""
    return SVM_WEIGHT * np.log(np.clip(p_svm, 1e-12, 1)) + (1 - SVM_WEIGHT) * np.log(np.clip(p_qwen, 1e-12, 1))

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


# %% [markdown]
# ## Prompt-grouped 5-fold CV (interactive runs only)

# %%
def bal_acc(P, idx=slice(None)):
    return balanced_accuracy_score(y[idx], P[idx].argmax(1))


if RUN_CV:
    # Validation rows are centred within random 3-passage chunks of their text-recovered cluster,
    # mimicking the ~2-3 passages per prompt the LB points to.
    train_clusters = topic_clusters(texts)
    val_groups = random_chunks(train_clusters, 3, np.random.default_rng(SEED + 1))
    svm_parts = Parallel(n_jobs=min(N_FOLDS, os.cpu_count() or 1))(
        delayed(svm_proba)(texts[f], y[f], groups[f], texts[v]) for f, v in folds)
    oof_svm, oof_qwen, oof_qwen_c = (np.zeros((len(train), K)) for _ in range(3))
    fold_id = np.zeros(len(train), dtype=int)
    for i, ((f, v), p) in enumerate(zip(folds, svm_parts)):
        oof_svm[v] = p
        oof_qwen[v] = qwen_proba(E_tr[f], y[f], E_tr[v]) if USE_QWEN else 1 / K
        oof_qwen_c[v] = (qwen_centred_proba(E_tr[f], y[f], groups[f], E_tr[v], val_groups[v], oof_qwen[v])
                         if USE_QWEN else 1 / K)
        fold_id[v] = i
        log(f'fold {i}: svm {bal_acc(oof_svm, v):.4f} qwen {bal_acc(oof_qwen, v):.4f} '
            f'qwen_centred {bal_acc(oof_qwen_c, v):.4f} blend {bal_acc(blend(oof_svm, oof_qwen_c), v):.4f}')
    oof_logp = blend(oof_svm, oof_qwen_c)
    lab = np.array([m.split('-')[0] for m in LABELS])
    metrics = {'svm': bal_acc(oof_svm), 'qwen': bal_acc(oof_qwen), 'qwen_centred': bal_acc(oof_qwen_c),
               'blend_plain': bal_acc(blend(oof_svm, oof_qwen)), 'blend_centred_groups_of_3': bal_acc(oof_logp),
               'lab_accuracy': float((lab[oof_logp.argmax(1)] == lab[y]).mean())}
    log(json.dumps(metrics, indent=1))
    recall = pd.Series([(oof_logp.argmax(1)[y == k] == k).mean() for k in range(K)], index=LABELS)
    print(recall.sort_values().round(3).to_string())
    np.savez_compressed(OUT / 'oof.npz', labels=LABELS, y=y, ids=train.id.to_numpy(dtype=str), prompt_id=groups,
                        fold=fold_id, svm=oof_svm, qwen=oof_qwen, qwen_centred=oof_qwen_c,
                        train_clusters=train_clusters)
    (OUT / 'cv_metrics.json').write_text(json.dumps(metrics, indent=2))
    if USE_QWEN:
        np.save(OUT / 'train_qwen17b_layers.npy', E_tr.astype(np.float16))
        (OUT / 'train_qwen17b_layers.json').write_text(json.dumps({'layers': SAVE_LAYERS, 'ids': train.id.tolist()}))

# %% [markdown]
# ## Fit on all training data and write the submission

# %%
test_clusters = topic_clusters(test_texts)
sizes = np.bincount(test_clusters)[1:]
p_svm = svm_proba(texts, y, groups, test_texts)
p_qwen = qwen_proba(E_tr, y, E_te) if USE_QWEN else np.full((len(test), K), 1 / K)
p_qwen_c = qwen_centred_proba(E_tr, y, groups, E_te, test_clusters, p_qwen) if USE_QWEN else p_qwen
logP = blend(p_svm, p_qwen_c)
pred = logP.argmax(1)
log(f'test clusters {len(sizes)} | max size {sizes.max()} | singletons {(sizes == 1).sum()} | '
    f'rows centred {(np.bincount(test_clusters)[test_clusters] >= MIN_CLUSTER).mean():.3f}')
sub = pd.DataFrame({'id': test_ids, 'model': LABELS[pred]})
assert list(sub.columns) == ['id', 'model'] and sub.id.is_unique and len(sub) == len(test)
assert sub.model.isin(LABELS).all() and sub.notna().all().all()
sub.to_parquet(OUT / 'submission.parquet', index=False)
np.savez_compressed(OUT / 'test_proba.npz', labels=LABELS, ids=test_ids, svm=p_svm, qwen=p_qwen,
                    qwen_centred=p_qwen_c, clusters=test_clusters)
log(f'wrote {len(sub)} rows')
print(sub.head().to_string(index=False))
