"""exp007: plain vs small-group-centred heads for any embedding file, under the LB-matched test structure.

Test simulation: each prompt keeps k random passages (LB results point to k ≈ 2-3), topic clusters are
recovered from the kept texts, and validation embeddings are centred within those clusters. Centred
heads are trained on train prompts split into random chunks of mixed sizes. Singleton clusters fall
back to plain heads. Both are log-blended with the V1 SVM OOF.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'external' / 'runs'
sys.path.insert(0, str(ROOT / 'src'))
from ntl.postprocess import topic_clusters  # noqa: E402


def center(X, groups):
    X = X.copy()
    for g in np.unique(groups):
        i = groups == g
        X[i] -= X[i].mean(0)
    return X


def random_chunks(groups, size, rng):
    chunk = np.empty(len(groups), dtype=object)
    for g in np.unique(groups):
        members = rng.permutation(np.where(groups == g)[0])
        for c, start in enumerate(range(0, len(members), size)):
            chunk[members[start:start + size]] = f'{g}_{c}'
    return chunk


def fit_heads(X, y, prompts, folds, k, C, chunk_sizes):
    """Plain and chunk-centred heads for fold k of one layer."""
    f = folds != k
    rng = np.random.default_rng(k)
    plain = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(X[f], y[f])
    chunkings = [random_chunks(prompts[f], s, rng) for s in chunk_sizes]
    Xc = np.concatenate([center(X[f], ch) for ch in chunkings])
    centred = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000)).fit(
        Xc, np.tile(y[f], len(chunkings)))
    return plain, centred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--emb', default='embed1/train_qwen3-8b-base')
    ap.add_argument('--layers', default='4,6,8,22')
    ap.add_argument('--C', type=float, default=0.002)
    ap.add_argument('--chunks', default='2,3,4,6')
    ap.add_argument('--per_prompt', default='2,3')
    ap.add_argument('--seeds', type=int, default=3)
    args = ap.parse_args()
    z = np.load(RUNS / 'v1' / 'oof.npz', allow_pickle=True)
    y, prompts, folds, svm = z['y'], z['prompt_id'], z['fold'], z['svm']
    meta = json.loads((RUNS / f'{args.emb}.json').read_text())
    assert list(meta['ids']) == list(z['ids'])
    E = np.load(RUNS / f'{args.emb}.npy', mmap_mode='r')
    layers = [int(L) for L in args.layers.split(',')]
    chunk_sizes = [int(s) for s in args.chunks.split(',')]
    X = {L: np.asarray(E[:, meta['layers'].index(L)], dtype=np.float32) for L in layers}
    texts = pd.read_csv(ROOT / 'data' / 'train.csv').set_index('id').loc[z['ids']].text.to_numpy(dtype=object)
    log = lambda P: np.log(np.clip(P, 1e-12, 1))
    jobs = [(L, k) for L in layers for k in np.unique(folds)]
    fitted = Parallel(n_jobs=4)(delayed(fit_heads)(X[L], y, prompts, folds, k, args.C, chunk_sizes) for L, k in jobs)
    heads = dict(zip(jobs, fitted))

    res = {}
    for kp in map(int, args.per_prompt.split(',')):
        rows = []
        for seed in range(args.seeds):
            r = np.random.default_rng(100 + seed)
            keep = np.zeros(len(y), bool)
            for p in np.unique(prompts):
                members = np.where(prompts == p)[0]
                keep[r.choice(members, size=min(kp, len(members)), replace=False)] = True
            idx = np.where(keep)[0]
            g = topic_clusters(texts[idx], 0.9)
            single = np.bincount(g)[g] < 2
            Pp, Pc = np.zeros((len(idx), 18)), np.zeros((len(idx), 18))
            for L in layers:
                Xc = center(X[L][idx], g)
                for k in np.unique(folds):
                    m = folds[idx] == k
                    plain, centred = heads[L, k]
                    Pp[m] += plain.predict_proba(X[L][idx][m]) / len(layers)
                    Pc[m] += centred.predict_proba(Xc[m]) / len(layers)
            Pc[single] = Pp[single]
            yk, sk = y[idx], log(svm[idx])
            ba = lambda S: balanced_accuracy_score(yk, S.argmax(1))
            rows.append({'plain': ba(log(Pp)), 'centred': ba(log(Pc)),
                         'plain_blend': ba(0.5 * sk + 0.5 * log(Pp)), 'centred_blend': ba(0.5 * sk + 0.5 * log(Pc)),
                         'centred_blend_w0.3': ba(0.3 * sk + 0.7 * log(Pc)),
                         'three_way': ba(0.4 * sk + 0.3 * log(Pp) + 0.3 * log(Pc)),
                         'three_way_eq': ba((sk + log(Pp) + log(Pc)) / 3)})
        res[f'k={kp}'] = pd.DataFrame(rows).mean().round(4).to_dict()
        print(args.emb, f'k={kp}', json.dumps(res[f'k={kp}']), flush=True)
    name = f'results_{args.emb.replace("/", "_")}_L{args.layers.replace(",", "-")}_C{args.C}.json'
    (Path(__file__).parent / name).write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
