"""exp003: full V3 candidate pipeline under simulated test conditions.

Per seed, each model keeps a random 40-100% of its validation passages (test counts are unequal).
The kept passages are clustered from text alone; Qwen embeddings are centred within those clusters;
prompt-centred heads (trained on full train-fold prompts) score them; the SVM OOF from V1 is
blended in log space; finally models are assigned jointly per cluster.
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
from ntl.postprocess import assign, topic_clusters  # noqa: E402


def center(X, groups):
    X = X.copy()
    for g in np.unique(groups):
        i = groups == g
        X[i] -= X[i].mean(0)
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=str(ROOT / 'external' / 'runs' / 'v1'))
    ap.add_argument('--layers', default='17,20')
    ap.add_argument('--C', type=float, default=0.002)
    ap.add_argument('--seeds', type=int, default=6)
    ap.add_argument('--train_drop', action='store_true', help='also drop models when centring train prompts')
    ap.add_argument('--min_size', type=int, default=1, help='clusters smaller than this keep plain predictions')
    ap.add_argument('--per_prompt', type=int, default=0,
                    help='if > 0, keep exactly this many random passages per prompt instead of per-model dropout')
    ap.add_argument('--train_k', default='',
                    help='comma-separated chunk sizes: centre train prompts within random chunks of each size '
                         '(matches small test groups); empty = centre over whole prompts')
    ap.add_argument('--train_reps', type=int, default=3, help='random chunkings per chunk size')
    args = ap.parse_args()
    run = Path(args.run)
    z = np.load(run / 'oof.npz', allow_pickle=True)
    y, prompts, folds, svm, qwen_plain = z['y'], z['prompt_id'], z['fold'], z['svm'], z['qwen']
    meta = json.loads((run / 'train_qwen17b_layers.json').read_text())
    E = np.load(run / 'train_qwen17b_layers.npy', mmap_mode='r')
    layers = [int(L) for L in args.layers.split(',')]
    X = {L: np.asarray(E[:, meta['layers'].index(L)], dtype=np.float32) for L in layers}
    texts = pd.read_csv(ROOT / 'data' / 'train.csv').set_index('id').loc[z['ids']].text.to_numpy(dtype=object)
    log = lambda P: np.log(np.clip(P, 1e-12, 1))

    # Centred heads per fold, trained once (train side always has full prompts unless --train_drop).
    rng = np.random.default_rng(7)
    heads = {}
    for k in np.unique(folds):
        f = folds != k
        keep_f = np.ones(f.sum(), bool)
        if args.train_drop:
            keep_f = rng.random(f.sum()) < rng.uniform(0.4, 1.0, 18)[y[f]]
        chunkings = [prompts[f][keep_f]]
        if args.train_k:
            chunkings = []
            for size in map(int, args.train_k.split(',')):
                for _ in range(args.train_reps):
                    chunk = np.empty(keep_f.sum(), dtype=object)
                    for p in np.unique(prompts[f][keep_f]):
                        members = rng.permutation(np.where(prompts[f][keep_f] == p)[0])
                        for c, start in enumerate(range(0, len(members), size)):
                            chunk[members[start:start + size]] = f'{p}_{c}'
                    chunkings.append(chunk)
        for L in layers:
            Xf = np.concatenate([center(X[L][f][keep_f], ch) for ch in chunkings])
            heads[k, L] = make_pipeline(StandardScaler(), LogisticRegression(C=args.C, max_iter=3000)).fit(
                Xf, np.tile(y[f][keep_f], len(chunkings)))

    rows = []
    for seed in range(args.seeds):
        r = np.random.default_rng(100 + seed)
        if args.per_prompt:
            keep = np.zeros(len(y), bool)
            for p in np.unique(prompts):
                members = np.where(prompts == p)[0]
                keep[r.choice(members, size=min(args.per_prompt, len(members)), replace=False)] = True
        else:
            keep = r.random(len(y)) < r.uniform(0.4, 1.0, size=18)[y]
        idx = np.where(keep)[0]
        g = topic_clusters(texts[idx], 0.9)
        qc = np.zeros((len(idx), 18))
        for L in layers:
            Xc = center(X[L][idx], g)  # centre across all kept passages by recovered cluster
            for k in np.unique(folds):
                m = folds[idx] == k
                qc[m] += heads[k, L].predict_proba(Xc[m]) / len(layers)
        small = np.bincount(g)[g] < args.min_size
        qc[small] = qwen_plain[idx][small]
        yk = y[idx]
        base = 0.5 * log(svm[idx]) + 0.5 * log(qwen_plain[idx])
        cen = 0.5 * log(svm[idx]) + 0.5 * log(qc)
        svm_c = center(log(svm[idx]), g)  # per-class score centring within cluster ≈ centred linear features
        svm_c[small] = log(svm[idx])[small]
        cen2 = 0.5 * svm_c + 0.5 * log(qc)
        ba = lambda S: balanced_accuracy_score(yk, S.argmax(1))
        rows.append({
            'plain_blend_argmax': ba(base), 'plain_blend_assign': balanced_accuracy_score(yk, assign(base, g)),
            'centred_qwen_argmax': ba(log(qc)), 'centred_blend_argmax': ba(cen),
            'centred_blend_assign': balanced_accuracy_score(yk, assign(cen, g)),
            'centred_qwen_only_assign': balanced_accuracy_score(yk, assign(log(qc), g)),
            'centred_both_argmax': ba(cen2), 'centred_both_assign': balanced_accuracy_score(yk, assign(cen2, g)),
        })
        print(seed, json.dumps({k: round(v, 4) for k, v in rows[-1].items()}), flush=True)
    mean = pd.DataFrame(rows).mean().round(4).to_dict()
    print('MEAN', json.dumps(mean, indent=1))
    name = (f'results_C{args.C}_L{args.layers.replace(",", "-")}{"_traindrop" if args.train_drop else ""}'
            f'_min{args.min_size}{f"_k{args.per_prompt}" if args.per_prompt else ""}'
            f'{f"_tk{args.train_k.replace(",", "-")}" if args.train_k else ""}.json')
    (Path(__file__).parent / name).write_text(json.dumps(mean, indent=1))


if __name__ == '__main__':
    main()
