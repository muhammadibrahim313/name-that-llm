"""exp016: exact distinct-author marginal decoding within test groups (kirilltym's DP, used by the public 0.532).

Fold-0 k-sim of the V5 v5 blend (as exp015). For each TF-IDF cluster of 2..6 passages, replace the posterior by its
marginals under the constraint that the passages have distinct authors; optionally at a temperature T.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'external' / 'runs'
EXP = ROOT / 'experiments'
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(EXP / 'exp011_multi_backbone_blend'))
from ntl.postprocess import topic_clusters  # noqa: E402
from run import center, fit_centred, load_view  # noqa: E402

V2 = json.loads((EXP / 'exp011_multi_backbone_blend' / 'results.json').read_text())


def exclusive_marginals(p):
    p = p / p.sum(1, keepdims=True)
    n, k = p.shape
    if n <= 1:
        return p.copy()
    full = (1 << n) - 1
    f = np.zeros((k + 1, 1 << n))
    b = np.zeros_like(f)
    f[0, 0] = b[k, 0] = 1.0
    for c in range(k):
        f[c + 1] = f[c]
        for mask in range(1, full + 1):
            for i in range(n):
                if mask & 1 << i:
                    f[c + 1, mask] += p[i, c] * f[c, mask ^ 1 << i]
    for c in range(k - 1, -1, -1):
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
        rem = full ^ 1 << i
        for c in range(k):
            s = rem
            while True:
                q[i, c] += p[i, c] * f[c, s] * b[c + 1, rem ^ s] / z
                if s == 0:
                    break
                s = s - 1 & rem
    return q / q.sum(1, keepdims=True)


def decode(S, g, T=1.0, max_group=6):
    P = np.exp(T * (S - S.max(1, keepdims=True)))
    P /= P.sum(1, keepdims=True)
    Q = P.copy()
    for grp in np.unique(g):
        m = np.flatnonzero(g == grp)
        if 1 < len(m) <= max_group:
            Q[m] = exclusive_marginals(P[m])
    return Q


def main(seeds=20):
    z = np.load(RUNS / 'v1' / 'oof.npz', allow_pickle=True)
    y, prompts, folds, ids = z['y'], z['prompt_id'], z['fold'], z['ids']
    pos = {i: n for n, i in enumerate(ids)}
    h = {k: np.load(p) for k, p in {'s42': RUNS / 'lora1' / 'holdout_0_ep2.npz', 's7': RUNS / 'lora2' / 'holdout_0_seed7_ep2.npz',
                                     'gem': RUNS / 'lora3' / 'holdout_0_backbonegemma_ep2.npz'}.items()}
    rows0 = np.array([pos[i] for i in h['s42']['ids']])
    fold = folds[rows0[0]]
    lora = np.zeros((len(y), 18))
    lora[rows0] = ((h['s42']['logp'] + h['s7']['logp']) / 2 + h['gem']['logp']) / 2
    log = lambda P: np.log(np.clip(P, 1e-12, 1))
    texts = pd.read_csv(ROOT / 'data' / 'train.csv').set_index('id').loc[ids].text.to_numpy(dtype=object)
    w = V2['weights']
    plain = {'svm': log(z['svm']), 'tfidf4': log(np.load(EXP / 'exp009_text_views' / 'oof_tfidf4_C20.npy'))}
    for name, views in V2['chosen'].items():
        oof = np.load(EXP / 'exp010_layer_scan_v2' / f'oof_{name}.npz')
        plain[f'{name}|plain'] = np.mean([oof[f'{v}|teststd'] for v in views], 0)
    jobs = [(n, v) for n, vs in V2['chosen'].items() for v in vs]
    fits = Parallel(n_jobs=5)(delayed(fit_centred)(load_view(n, v), y, prompts, folds, fold, 0.002) for n, v in jobs)
    X0 = {(n, v): load_view(n, v)[rows0] for n, v in jobs}
    fold_prompts = np.unique(prompts[rows0])
    res = {}
    for kp in (1, 2, 3, 4):
        for seed in range(seeds):
            r = np.random.default_rng(1000 + seed)
            keep = np.concatenate([r.choice(np.where(prompts[rows0] == p)[0], size=kp, replace=False) for p in fold_prompts])
            idx = rows0[keep]
            g = topic_clusters(texts[idx], 0.9)
            single = np.bincount(g)[g] < 2
            S = sum(w[k] * plain[k][idx] for k in plain)
            for name, views in V2['chosen'].items():
                cen = np.mean([fits[jobs.index((name, v))][1].predict_log_proba(
                    fits[jobs.index((name, v))][0].transform(center(X0[name, v][keep], g))) for v in views], 0)
                cen[single] = plain[f'{name}|plain'][idx][single]
                S = S + w[f'{name}|centred'] * cen
            S = S + 3 * lora[idx]
            res.setdefault(f'k={kp} none', []).append(balanced_accuracy_score(y[idx], S.argmax(1)))
            for T in (1.0, 0.5, 0.25, 0.1):
                res.setdefault(f'k={kp} exact T={T}', []).append(balanced_accuracy_score(y[idx], decode(S, g, T).argmax(1)))
            res.setdefault(f'k={kp} exact T=0.25 true groups', []).append(
                balanced_accuracy_score(y[idx], decode(S, prompts[idx], 0.25).argmax(1)))
    out = {k: round(float(np.mean(v)), 4) for k, v in res.items()}
    for k, v in out.items():
        print(k, v)
    (Path(__file__).parent / 'results.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
