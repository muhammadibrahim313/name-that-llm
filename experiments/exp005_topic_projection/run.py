"""exp005: remove the topic subspace from embeddings, per passage (no test groups needed).

The LB suggests test prompts have only ~2-3 passages each, so group-based tricks have little to work
with. Nuisance attribute projection: within each training fold, take the per-prompt mean embeddings
(topic directions), find their top-m principal directions, and project them out of every embedding
before the head. Validation passages are projected with the fold's basis only.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]


def topic_basis(X, groups, m):
    """Top-m right singular vectors of the centred prompt-mean matrix."""
    means = np.stack([X[groups == g].mean(0) for g in np.unique(groups)])
    means -= means.mean(0)
    _, _, vt = np.linalg.svd(means, full_matrices=False)
    return vt[:m]


def project_out(X, V):
    return X - (X @ V.T) @ V


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=str(ROOT / 'external' / 'runs' / 'v1'))
    ap.add_argument('--emb', default='train_qwen17b_layers')
    ap.add_argument('--layers', default='14,17,20,22')
    ap.add_argument('--m', default='0,10,25,50,100,140')
    ap.add_argument('--C', type=float, default=0.002)
    args = ap.parse_args()
    run = Path(args.run)
    z = np.load(Path(args.run.replace(run.name, 'v1')) / 'oof.npz' if not (run / 'oof.npz').exists()
                else run / 'oof.npz', allow_pickle=True)
    y, prompts, folds, svm = z['y'], z['prompt_id'], z['fold'], z['svm']
    meta = json.loads((run / f'{args.emb}.json').read_text())
    assert list(meta['ids']) == list(z['ids'])
    E = np.load(run / f'{args.emb}.npy', mmap_mode='r')
    layers = [int(L) for L in args.layers.split(',')]
    log = lambda P: np.log(np.clip(P, 1e-12, 1))
    res = {}
    for m in map(int, args.m.split(',')):
        P = np.zeros((len(y), 18))
        for L in layers:
            X = np.asarray(E[:, meta['layers'].index(L)], dtype=np.float32)
            for k in np.unique(folds):
                f, v = folds != k, folds == k
                Xf, Xv = X[f], X[v]
                if m:
                    V = topic_basis(Xf, prompts[f], m)
                    Xf, Xv = project_out(Xf, V), project_out(Xv, V)
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=args.C, max_iter=3000)).fit(Xf, y[f])
                P[v] += clf.predict_proba(Xv) / len(layers)
        res[f'm={m}'] = {'qwen': balanced_accuracy_score(y, P.argmax(1)),
                         'blend': balanced_accuracy_score(y, (0.5 * log(svm) + 0.5 * log(P)).argmax(1))}
        print(f'm={m}', json.dumps({k: round(v, 4) for k, v in res[f"m={m}"].items()}), flush=True)
        np.save(Path(__file__).parent / f'oof_{args.emb}_m{m}.npy', P)
    (Path(__file__).parent / f'results_{args.emb}_C{args.C}.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
