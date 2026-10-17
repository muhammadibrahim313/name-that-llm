"""exp018: the k-sim on all five folds instead of fold 0 only.

build: for every fold with LoRA holdouts from both backbones, centred heads are fitted on the other four folds,
and 10 random pools of k passages per prompt (k = 1..4) are drawn from that fold's 30 prompts. Every blend
component's log-probabilities on every pool are saved to pools.pkl, so weights can be scored without refitting.
score: blends from argv JSON ({"name": {component: weight, ..., "T": 0.25}}) scored per k, with exact
distinct-author decoding inside TF-IDF clusters, as in V5 v6.
"""
import importlib.util
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'external' / 'runs'
EXP = ROOT / 'experiments'
HERE = Path(__file__).parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(EXP / 'exp011_multi_backbone_blend'))
from ntl.postprocess import topic_clusters  # noqa: E402
from run import center, fit_centred, load_view  # noqa: E402

_spec = importlib.util.spec_from_file_location('exp016', EXP / 'exp016_exact_decoding' / 'run.py')
exp016 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp016)

V2 = json.loads((EXP / 'exp011_multi_backbone_blend' / 'results.json').read_text())
ENC = {'debv3l': ['mean23', 'style24']}
ENC_C, HEAD_C = 0.005, 0.002
LORA_FILES = {
    'q8': {0: RUNS / 'lora1' / 'holdout_0_ep2.npz', **{f: RUNS / 'lora4' / f'holdout_{f}_ep2.npz' for f in range(1, 5)}},
    'gemma': {0: RUNS / 'lora3' / 'holdout_0_backbonegemma_ep2.npz',
              **{f: RUNS / 'lora4' / f'holdout_{f}_backbonegemma_ep2.npz' for f in range(1, 5)}},
}
# V5 v6 as submitted: lora = 0.5 gemma + 0.5 q8 (two seeds there, one here) at weight 3
V6 = {**V2['weights'], 'debv3l|plain': 2.0, 'debv3l|centred': 1.0, 'lora_q8': 1.5, 'lora_gemma': 1.5, 'T': 0.25}


def build(seeds=10):
    z = np.load(RUNS / 'v1' / 'oof.npz', allow_pickle=True)
    y, prompts, folds, ids = z['y'], z['prompt_id'], z['fold'], z['ids']
    pos = {i: n for n, i in enumerate(ids)}
    texts = pd.read_csv(ROOT / 'data' / 'train.csv').set_index('id').loc[ids].text.to_numpy(dtype=object)
    log = lambda P: np.log(np.clip(P, 1e-12, 1))
    full = {'svm': log(z['svm']), 'tfidf4': log(np.load(EXP / 'exp009_text_views' / 'oof_tfidf4_C20.npy'))}
    for name, views in V2['chosen'].items():
        oof = np.load(EXP / 'exp010_layer_scan_v2' / f'oof_{name}.npz')
        full[f'{name}|plain'] = np.mean([oof[f'{v}|teststd'] for v in views], 0)
    enc_oof = np.load(EXP / 'exp017_encoders' / 'oof_encoders.npz')
    for key, views in ENC.items():
        full[f'{key}|plain'] = np.mean([enc_oof[f'{key}|{v}|C{ENC_C}'] for v in views], 0)
    full['stats'] = np.load(EXP / 'exp019_family_specialists' / 'oof_stats.npy')  # surface statistics LR (exp019b)
    lora_folds = set(range(5))
    for b, files in LORA_FILES.items():
        L = np.full((len(y), 18), np.nan, np.float32)
        for f, p in files.items():
            if not p.exists():
                print('missing', p)
                lora_folds.discard(f)
                continue
            h = np.load(p)
            rows = np.array([pos[i] for i in h['ids']])
            assert set(folds[rows]) == {f}, (p, set(folds[rows]))
            L[rows] = h['logp']
            print(f'lora {b} fold {f}: holdout bacc {balanced_accuracy_score(y[rows], h["logp"].argmax(1)):.4f}')
        full[f'lora_{b}'] = L
    lora_folds = sorted(lora_folds)
    print('folds with both LoRA holdouts:', lora_folds)

    X = {(n, v): load_view(n, v) for n, vs in V2['chosen'].items() for v in vs}
    for key, views in ENC.items():
        e = np.load(RUNS / 'encoders' / f'enc_{key}_train.npz')
        order = np.array([{i: n for n, i in enumerate(e['ids'])}[i] for i in ids])
        X.update({(key, v): e[v][order].astype(np.float32) for v in views})
    branches = {**V2['chosen'], **ENC}
    jobs = [(nv, f) for nv in X for f in range(5)]
    fits = Parallel(n_jobs=8, verbose=5)(delayed(fit_centred)(X[nv], y, prompts, folds, f, ENC_C if nv[0] in ENC else HEAD_C)
                                         for nv, f in jobs)
    fit = dict(zip(jobs, fits))

    def make_pool(scope, kp, idx):
        """Every row's centred head is the one fitted without its fold; clusters are formed over the whole pool."""
        g = topic_clusters(texts[idx], 0.9)
        single = np.bincount(g)[g] < 2
        comps = {k: v[idx].astype(np.float32) for k, v in full.items()}
        for name, views in branches.items():
            cen = np.zeros((len(idx), 18))
            for f in np.unique(folds[idx]):
                m = folds[idx] == f
                cen[m] = np.mean([fit[(name, v), f][1].predict_log_proba(
                    fit[(name, v), f][0].transform(center(X[name, v][idx], g)[m])) for v in views], 0)
            cen[single] = comps[f'{name}|plain'][single]
            comps[f'{name}|centred'] = cen.astype(np.float32)
        ari = adjusted_rand_score(prompts[idx], g)
        return dict(scope=scope, k=kp, idx=idx, g=g, comps=comps, ari=ari)

    pools = []
    # scope = fold f: 30 prompts per pool, as the earlier fold-0 sims; scope 'all': all 150 prompts in one pool,
    # closer to the hidden test's ~1,500 prompts, where topic clusters mix more often
    for scope in [*range(5), 'all']:
        rows_s = np.arange(len(y)) if scope == 'all' else np.flatnonzero(folds == scope)
        for kp in (1, 2, 3, 4):
            for seed in range(seeds):
                r = np.random.default_rng(1000 + 100 * (5 if scope == 'all' else scope) + seed)
                idx = np.concatenate([r.choice(rows_s[prompts[rows_s] == p], size=kp, replace=False)
                                      for p in np.unique(prompts[rows_s])])
                pools.append(make_pool(scope, kp, idx))
        print('pools done for', scope, 'cluster ARI by k',
              {kp: round(float(np.mean([p['ari'] for p in pools if p['scope'] == scope and p['k'] == kp])), 3)
               for kp in (1, 2, 3, 4)}, flush=True)
    with open(HERE / 'pools.pkl', 'wb') as fh:
        pickle.dump(dict(y=y, folds=folds, full=full, pools=pools, lora_folds=lora_folds), fh)


def score_pool(p, y, w):
    import warnings
    warnings.filterwarnings('ignore', 'y_pred contains classes')
    S = sum(wt * p['comps'][k] for k, wt in w.items() if k != 'T' and wt)
    if np.isnan(S).any():  # a LoRA holdout is missing for some row of this pool
        return None
    P = exp016.decode(S, p['g'], w.get('T', 0.25)) if w.get('T', 0.25) > 0 else S
    return p['scope'] == 'all', p['k'], balanced_accuracy_score(y[p['idx']], P.argmax(1))


def score(blends):
    """Per blend: mean balanced accuracy by k for 30-prompt pools (every fold with the components) and for
    150-prompt pools; 'k23' is the mean of k = 2 and 3."""
    with open(HERE / 'pools.pkl', 'rb') as fh:
        D = pickle.load(fh)
    out = {}
    for name, w in blends.items():
        w = {**V6, **w} if w.pop('_from_v6', True) else w
        res = [r for r in Parallel(n_jobs=8)(delayed(score_pool)(p, D['y'], w) for p in D['pools']) if r is not None]
        out[name] = {}
        for big, label in ((False, 'p30'), (True, 'p150')):
            per_k = {k: round(float(np.mean([s for b, kk, s in res if b == big and kk == k])), 4)
                     for k in (1, 2, 3, 4) if any(b == big and kk == k for b, kk, _ in res)}
            if per_k:
                n = sum(b == big for b, _, _ in res)
                out[name][label] = dict(per_k=per_k, k23=round((per_k[2] + per_k[3]) / 2, 4), pools=n)
        print(f'{name:36s} ' + ' | '.join(f'{lab} k23 {v["k23"]:.4f} {v["per_k"]} ({v["pools"]} pools)'
                                          for lab, v in out[name].items()), flush=True)
    return out


if __name__ == '__main__':
    if sys.argv[1] == 'build':
        build()
    else:
        res = score(json.loads(sys.argv[1]))
        tag = sys.argv[2] if len(sys.argv) > 2 else 'score'
        (HERE / f'{tag}.json').write_text(json.dumps(res, indent=1))
