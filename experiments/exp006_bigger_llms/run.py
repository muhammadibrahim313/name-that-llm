"""exp006: are bigger frozen base LLMs better feature extractors? Per-layer scan.

For each embedding file (train rows, layers, hidden), fit StandardScaler + LogisticRegression per layer on
the V1 prompt-grouped folds and report OOF balanced accuracy, then the mean of the best few layers
alone and log-blended with the V1 SVM OOF.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'external' / 'runs'


def layer_oof(X, y, folds, C):
    P = np.zeros((len(y), 18))
    for k in np.unique(folds):
        f, v = folds != k, folds == k
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X[f], y[f])
        P[v] = clf.predict_proba(X[v])
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--emb', default='embed1/train_qwen3-4b-base,embed1/train_qwen3-8b-base,v1/train_qwen17b_layers')
    ap.add_argument('--C', type=float, default=0.002)
    ap.add_argument('--top', type=int, default=4)
    args = ap.parse_args()
    z = np.load(RUNS / 'v1' / 'oof.npz', allow_pickle=True)
    y, folds, svm = z['y'], z['fold'], z['svm']
    log = lambda P: np.log(np.clip(P, 1e-12, 1))
    ba = lambda P: balanced_accuracy_score(y, P.argmax(1))
    res = {}
    for name in args.emb.split(','):
        meta = json.loads((RUNS / f'{name}.json').read_text())
        assert list(meta['ids']) == list(z['ids'])
        E = np.load(RUNS / f'{name}.npy', mmap_mode='r')
        layers = meta['layers']
        P = Parallel(n_jobs=4)(delayed(layer_oof)(np.asarray(E[:, j], dtype=np.float32), y, folds, args.C)
                               for j in range(len(layers)))
        scores = {L: ba(p) for L, p in zip(layers, P)}
        best = sorted(scores, key=scores.get, reverse=True)[:args.top]
        Pm = np.mean([P[layers.index(L)] for L in best], axis=0)
        res[name] = {'per_layer': {int(L): round(s, 4) for L, s in scores.items()}, 'best_layers': sorted(best),
                     'top_mean': ba(Pm), 'top_mean_blend_svm': ba(0.5 * log(svm) + 0.5 * log(Pm))}
        print(name, json.dumps(res[name]), flush=True)
        np.save(Path(__file__).parent / f'oof_{name.replace("/", "_")}_top{args.top}.npy', Pm)
    (Path(__file__).parent / f'results_C{args.C}.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
