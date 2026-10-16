"""exp010: per-layer plain heads for the ntl-embed2 features (position-0-excluded mean and token-std pooling).

For every (model, view) it saves prompt-grouped 5-fold OOF log-probabilities, with the training scaler
("train") and with validation statistics ("test-std", fold-wide stats as in exp008).
Output: oof_<model>.npz with keys '<view>|train' and '<view>|teststd', plus a results JSON.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'external' / 'runs'
HERE = Path(__file__).parent


def fold_preds(X, y, folds, k, C):
    f, v = folds != k, folds == k
    sc = StandardScaler().fit(X[f])
    lr = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(X[f]), y[f])
    tv = (X[v] - X[v].mean(0)) / (X[v].std(0) + 1e-6)
    return k, lr.predict_log_proba(sc.transform(X[v])), lr.predict_log_proba(tv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default='qwen35-9b,qwen3-8b-base,gemma4-12b,qwen3-14b-base')
    ap.add_argument('--C', type=float, default=0.002)
    ap.add_argument('--jobs', type=int, default=5)
    args = ap.parse_args()
    z = np.load(RUNS / 'v1' / 'oof.npz', allow_pickle=True)
    y, folds, ids = z['y'], z['fold'], list(z['ids'])
    res = json.loads((HERE / 'results.json').read_text()) if (HERE / 'results.json').exists() else {}
    for name in args.models.split(','):
        meta_path = RUNS / 'embed2' / f'train_{name}.json'
        if not meta_path.exists():
            print('missing', name)
            continue
        meta = json.loads(meta_path.read_text())
        assert meta['ids'] == ids
        views = {}
        M = np.load(RUNS / 'embed2' / f'train_{name}_mean.npy', mmap_mode='r')
        S = np.load(RUNS / 'embed2' / f'train_{name}_std.npy', mmap_mode='r')
        for j, L in enumerate(meta['mean_layers']):
            views[f'L{L}'] = np.asarray(M[:, j], dtype=np.float32)
        for j, L in enumerate(meta['std_layers']):
            views[f'std{L}'] = np.asarray(S[:, j], dtype=np.float32)
        out, scores = {}, {}
        for view, X in views.items():
            parts = Parallel(n_jobs=args.jobs)(delayed(fold_preds)(X, y, folds, k, args.C) for k in range(5))
            Pt, Ps = np.zeros((len(y), 18)), np.zeros((len(y), 18))
            for k, a, b in parts:
                Pt[folds == k], Ps[folds == k] = a, b
            out[f'{view}|train'], out[f'{view}|teststd'] = Pt.astype(np.float32), Ps.astype(np.float32)
            scores[view] = (round(balanced_accuracy_score(y, Pt.argmax(1)), 4), round(balanced_accuracy_score(y, Ps.argmax(1)), 4))
            print(name, view, scores[view], flush=True)
        np.savez_compressed(HERE / f'oof_{name}.npz', **out)
        res = json.loads((HERE / 'results.json').read_text()) if (HERE / 'results.json').exists() else {}
        res[name] = scores
        (HERE / 'results.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
