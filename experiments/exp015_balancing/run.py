"""exp015: Sinkhorn marginal balancing of the final V5 v5 posterior (idea from lucasboesen/lora-x-adaptive-centering).

Same fold-0 k-sim as exp012/run_many.py (20 random pools of k passages per prompt), V5 v5 blend: frozen plain +
centred branches, text branches, LoRA = ((s42 + s7) / 2 + gemma) / 2 at weight 3. Balancing rescales class
columns of the pool posterior toward (1 - a) * current mass + a * uniform mass, 50 Sinkhorn iterations.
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


def balance(S, a, iters=50):
    P = np.exp(S - S.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    target = (1 - a) * P.sum(0) + a * np.full(P.shape[1], len(P) / P.shape[1])
    for _ in range(iters):
        P *= (target / (P.sum(0) + 1e-12))[None, :]
        P /= P.sum(1, keepdims=True) + 1e-12
    return P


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
    for kp in (1, 2, 3, 18):
        for seed in range(seeds if kp < 18 else 1):
            r = np.random.default_rng(1000 + seed)
            keep = np.concatenate([r.choice(np.where(prompts[rows0] == p)[0], size=min(kp, int((prompts[rows0] == p).sum())),
                                            replace=False) for p in fold_prompts])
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
            for a in (0.25, 0.5, 1.0):
                res.setdefault(f'k={kp} a={a}', []).append(balanced_accuracy_score(y[idx], balance(S, a).argmax(1)))
            for T in (0.5,):  # balancing on a softer posterior
                for a in (0.5, 1.0):
                    res.setdefault(f'k={kp} T={T} a={a}', []).append(balanced_accuracy_score(y[idx], balance(S * T, a).argmax(1)))
    out = {k: round(float(np.mean(v)), 4) for k, v in res.items()}
    for k, v in out.items():
        print(k, v)
    (Path(__file__).parent / 'results.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
