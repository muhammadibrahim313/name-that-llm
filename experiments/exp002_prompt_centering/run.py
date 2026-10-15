"""exp002: prompt-centred Qwen3-1.7B embedding heads.

Answers to the same prompt share topic; subtracting the group mean embedding removes it and keeps
each model's stylistic offset. Train groups are prompt_id; for validation passages the groups are
either the true prompts or text-recovered clusters (what the test allows), optionally after dropping
models to mimic unequal test counts. Uses the embedding cache and fold ids saved by the V1 run.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from ntl.postprocess import topic_clusters  # noqa: E402


def center(X, groups):
    X = X.copy()
    for g in np.unique(groups):
        i = groups == g
        X[i] -= X[i].mean(0)
    return X


def head_oof(X, y, folds, C, groups_fit=None, groups_val=None):
    """OOF probabilities; centres fit rows by groups_fit and validation rows by groups_val if given."""
    P = np.zeros((len(y), 18))
    for k in np.unique(folds):
        f, v = folds != k, folds == k
        Xf, Xv = X[f], X[v]
        if groups_fit is not None:
            Xf, Xv = center(Xf, groups_fit[f]), center(Xv, groups_val[v])
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(Xf, y[f])
        P[v] = clf.predict_proba(Xv)
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=str(ROOT / 'external' / 'runs' / 'v1'))
    ap.add_argument('--layers', default='17,20')
    ap.add_argument('--C', default='0.002,0.005,0.01')
    args = ap.parse_args()
    run = Path(args.run)
    z = np.load(run / 'oof.npz', allow_pickle=True)
    y, prompts, folds, svm = z['y'], z['prompt_id'], z['fold'], z['svm']
    meta = json.loads((run / 'train_qwen17b_layers.json').read_text())
    assert list(meta['ids']) == list(z['ids'])
    E = np.load(run / 'train_qwen17b_layers.npy', mmap_mode='r')
    texts = pd.read_csv(ROOT / 'data' / 'train.csv').set_index('id').loc[z['ids']].text.to_numpy(dtype=object)
    clusters = topic_clusters(texts, 0.9)
    ba = lambda P, m=slice(None): balanced_accuracy_score(y[m], P[m].argmax(1))

    res = {}
    for L in map(int, args.layers.split(',')):
        X = np.asarray(E[:, meta['layers'].index(L)], dtype=np.float32)
        for C in map(float, args.C.split(',')):
            plain = head_oof(X, y, folds, C)
            cen_true = head_oof(X, y, folds, C, prompts, prompts)
            cen_clu = head_oof(X, y, folds, C, prompts, clusters)
            res[f'L{L}_C{C}'] = {'plain': ba(plain), 'centred_true_groups': ba(cen_true),
                                 'centred_clusters': ba(cen_clu)}
            print(f'L{L} C={C}', json.dumps(res[f'L{L}_C{C}']), flush=True)
            np.save(Path(__file__).parent / f'oof_L{L}_C{C}_centred_clusters.npy', cen_clu)
            np.save(Path(__file__).parent / f'oof_L{L}_C{C}_plain.npy', plain)
    (Path(__file__).parent / 'results.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
