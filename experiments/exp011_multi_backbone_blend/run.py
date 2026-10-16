"""exp011: multi-backbone blend under the k-per-prompt test simulation.

Per backbone: the top-N views from exp010 (by test-std plain OOF). Plain branch = mean of their test-std
OOF log-probs. Centred branch = chunk-centred heads (train chunks 2/3/4/6) applied to validation rows
centred within recovered topic clusters of the kept rows; singletons fall back to plain.
Text branches: V1 calibrated SVM OOF and exp009 4-view TF-IDF LR OOF.
Blend weights are found by coordinate ascent on the mean bacc over k=2,3 and 3 seeds, on a coarse grid.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'external' / 'runs'
EXP = ROOT / 'experiments'
HERE = Path(__file__).parent
sys.path.insert(0, str(ROOT / 'src'))
from ntl.postprocess import topic_clusters  # noqa: E402

CHUNKS = (2, 3, 4, 6)


def center(X, g):
    X = X.copy()
    for c in np.unique(g):
        i = g == c
        X[i] -= X[i].mean(0)
    return X


def random_chunks(groups, size, rng):
    chunk = np.empty(len(groups), dtype=object)
    for g in np.unique(groups):
        mem = rng.permutation(np.where(groups == g)[0])
        for c, s in enumerate(range(0, len(mem), size)):
            chunk[mem[s:s + size]] = f'{g}_{c}'
    return chunk


def fit_centred(X, y, prompts, folds, k, C):
    f = folds != k
    rng = np.random.default_rng(k)
    chunkings = [random_chunks(prompts[f], s, rng) for s in CHUNKS]
    Xc = np.concatenate([center(X[f], ch) for ch in chunkings])
    sc = StandardScaler().fit(Xc)
    lr = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(Xc), np.tile(y[f], len(chunkings)))
    return sc, lr


def load_view(name, view):
    meta = json.loads((RUNS / 'embed2' / f'train_{name}.json').read_text())
    if view.startswith('std'):
        A = np.load(RUNS / 'embed2' / f'train_{name}_std.npy', mmap_mode='r')
        return np.asarray(A[:, meta['std_layers'].index(int(view[3:]))], dtype=np.float32)
    A = np.load(RUNS / 'embed2' / f'train_{name}_mean.npy', mmap_mode='r')
    return np.asarray(A[:, meta['mean_layers'].index(int(view[1:]))], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default='qwen35-9b,qwen3-8b-base,gemma4-12b,qwen3-14b-base')
    ap.add_argument('--top', type=int, default=4)
    ap.add_argument('--C', type=float, default=0.002)
    ap.add_argument('--seeds', type=int, default=3)
    args = ap.parse_args()
    z = np.load(RUNS / 'v1' / 'oof.npz', allow_pickle=True)
    y, prompts, folds = z['y'], z['prompt_id'], z['fold']
    texts = pd.read_csv(ROOT / 'data' / 'train.csv').set_index('id').loc[z['ids']].text.to_numpy(dtype=object)
    log = lambda P: np.log(np.clip(P, 1e-12, 1))
    scan = json.loads((EXP / 'exp010_layer_scan_v2' / 'results.json').read_text())
    models = [m for m in args.models.split(',') if m in scan]

    # simulated test pools
    pools = []
    for kp in (2, 3):
        for seed in range(args.seeds):
            r = np.random.default_rng(100 + seed)
            keep = np.zeros(len(y), bool)
            for p in np.unique(prompts):
                mem = np.where(prompts == p)[0]
                keep[r.choice(mem, size=min(kp, len(mem)), replace=False)] = True
            idx = np.where(keep)[0]
            g = topic_clusters(texts[idx], 0.9)
            pools.append((kp, seed, idx, g, np.bincount(g)[g] < 2))

    branches = {'svm': log(z['svm'])}
    tf = EXP / 'exp009_text_views' / 'oof_tfidf4_C20.npy'
    if tf.exists():
        branches['tfidf4'] = log(np.load(tf))
    plain, centred, chosen = {}, {}, {}
    for name in models:
        views = sorted(scan[name], key=lambda v: -scan[name][v][1])[:args.top]
        chosen[name] = views
        oof = np.load(EXP / 'exp010_layer_scan_v2' / f'oof_{name}.npz')
        plain[name] = np.mean([oof[f'{v}|teststd'] for v in views], 0)
        print(name, 'views', views, 'plain bacc', round(balanced_accuracy_score(y, plain[name].argmax(1)), 4), flush=True)
        cen = [np.zeros((len(p[2]), 18)) for p in pools]
        for v in views:
            cache = HERE / 'cache' / f'cen_{name}_{v}_C{args.C}_s{args.seeds}.npz'
            if cache.exists():
                cz = np.load(cache)
                for pi in range(len(pools)):
                    cen[pi] += cz[f'p{pi}'] / len(views)
                continue
            X = load_view(name, v)
            fits = Parallel(n_jobs=5)(delayed(fit_centred)(X, y, prompts, folds, k, args.C) for k in range(5))
            per_view = []
            for pi, (kp, seed, idx, g, single) in enumerate(pools):
                Xc = center(X[idx], g)
                P = np.zeros((len(idx), 18))
                for k, (sc, lr) in enumerate(fits):
                    m = folds[idx] == k
                    P[m] = lr.predict_log_proba(sc.transform(Xc[m]))
                per_view.append(P)
                cen[pi] += P / len(views)
            cache.parent.mkdir(exist_ok=True)
            np.savez_compressed(cache, **{f'p{pi}': P for pi, P in enumerate(per_view)})
            print(name, v, 'centred cached', flush=True)
        for pi, (kp, seed, idx, g, single) in enumerate(pools):
            cen[pi][single] = plain[name][idx][single]
        centred[name] = cen

    def score(w):
        out = []
        for pi, (kp, seed, idx, g, single) in enumerate(pools):
            S = sum(w[b] * branches[b][idx] for b in branches)
            S = S + sum(w[f'{n}|plain'] * plain[n][idx] + w[f'{n}|centred'] * centred[n][pi] for n in models)
            out.append(balanced_accuracy_score(y[idx], S.argmax(1)))
        return float(np.mean(out)), {f'k={kp}': float(np.mean([o for o, p in zip(out, pools) if p[0] == kp])) for kp in (2, 3)}

    keys = list(branches) + [f'{n}|{t}' for n in models for t in ('plain', 'centred')]
    w = {k: 1.0 for k in keys}
    best, detail = score(w)
    print('equal weights', round(best, 4), detail, flush=True)
    grid = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0)
    for it in range(3):
        improved = False
        for k_ in keys:
            for val in grid:
                trial = dict(w, **{k_: val})
                s, d = score(trial)
                if s > best + 1e-4:
                    best, detail, w, improved = s, d, trial, True
        print(f'round {it}: {round(best, 4)} {detail} {w}', flush=True)
        if not improved:
            break
    # single-backbone references
    ref = {}
    for n in models:
        ww = {k: 0.0 for k in keys}
        ww.update({'svm': 1.0, f'{n}|plain': 1.0, f'{n}|centred': 1.0})
        ref[n] = score(ww)
    print('svm + one backbone (equal):', json.dumps(ref), flush=True)
    (HERE / 'results.json').write_text(json.dumps({'chosen': chosen, 'weights': w, 'score': best, 'detail': detail,
                                                   'single_backbone': ref}, indent=1))


if __name__ == '__main__':
    main()
