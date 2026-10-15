"""exp001: does per-prompt joint assignment beat independent argmax?

Uses OOF probabilities from a V1 run (outputs/oof.npz by default). Test passages come from unseen
prompts, each answered at most once per model, so within a prompt group we can solve an assignment
problem over log-probabilities instead of predicting each passage independently.

Measured:
  1. oracle groups (true prompt_id), all models present
  2. oracle groups with models randomly dropped (test per-model counts are unequal)
  3. recovered groups: topic clustering of the texts, no prompt_id
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]


def assign(logp, groups, capacity_per_prompt=1):
    """Within each group, give every model at most `capacity` passages, maximising total log-prob."""
    pred = logp.argmax(1)
    K = logp.shape[1]
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        cap = max(capacity_per_prompt, int(np.ceil(len(idx) / K)))
        cost = -np.repeat(logp[idx], cap, axis=1)  # column c -> model c // cap
        rows, cols = linear_sum_assignment(cost)
        pred[idx[rows]] = cols // cap
    return pred


def topic_clusters(texts, thresh):
    X = TfidfVectorizer(stop_words='english', sublinear_tf=True, min_df=1).fit_transform(texts)
    D = np.clip(1 - (X @ X.T).toarray(), 0, None)
    np.fill_diagonal(D, 0)
    return fcluster(linkage(squareform(D, checks=False), method='average'), thresh, criterion='distance')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--oof', default=str(ROOT / 'outputs' / 'oof.npz'))
    ap.add_argument('--branch', default='blend', choices=['svm', 'qwen', 'blend'])
    ap.add_argument('--seeds', type=int, default=20)
    args = ap.parse_args()

    z = np.load(args.oof, allow_pickle=True)
    y, prompts = z['y'], z['prompt_id']
    P = {'svm': z['svm'], 'qwen': z['qwen'], 'blend': 0.5 * z['svm'] + 0.5 * z['qwen']}[args.branch]
    logp = np.log(np.clip(P, 1e-9, 1))
    train = pd.read_csv(ROOT / 'data' / 'train.csv').set_index('id').loc[z['ids']]
    ba = lambda pred, m=slice(None): balanced_accuracy_score(y[m], pred[m])
    res = {'branch': args.branch, 'argmax': ba(logp.argmax(1)), 'oracle_assign': ba(assign(logp, prompts))}

    # Unequal per-model counts: each model keeps a random share (40-100%) of its passages.
    rng = np.random.default_rng(0)
    drop = {'argmax': [], 'oracle_assign': []}
    for _ in range(args.seeds):
        keep_rate = rng.uniform(0.4, 1.0, size=P.shape[1])
        keep = rng.random(len(y)) < keep_rate[y]
        drop['argmax'].append(ba(logp.argmax(1), keep))
        drop['oracle_assign'].append(balanced_accuracy_score(y[keep], assign(logp[keep], prompts[keep])))
    res['dropped_argmax'] = float(np.mean(drop['argmax']))
    res['dropped_oracle_assign'] = float(np.mean(drop['oracle_assign']))

    # Recovered groups from text alone.
    texts = train.text.to_numpy(dtype=object)
    for thresh in [0.7, 0.8, 0.85, 0.9, 0.95]:
        g = topic_clusters(texts, thresh)
        sizes = np.bincount(g)[1:]
        res[f'cluster_{thresh}'] = {
            'n_clusters': int(len(sizes)), 'ARI_vs_prompt': adjusted_rand_score(prompts, g),
            'max_size': int(sizes.max()), 'singletons': int((sizes == 1).sum()),
            'assign_BA': ba(assign(logp, g)),
        }

    # Realistic test conditions: clusters recovered from text AND unequal per-model counts.
    for thresh in [0.85, 0.9, 0.92]:
        rows = []
        for seed in range(min(args.seeds, 8)):
            r = np.random.default_rng(100 + seed)
            keep = r.random(len(y)) < r.uniform(0.4, 1.0, size=P.shape[1])[y]
            g = topic_clusters(texts[keep], thresh)
            rows.append((balanced_accuracy_score(y[keep], logp[keep].argmax(1)),
                         balanced_accuracy_score(y[keep], assign(logp[keep], g)),
                         adjusted_rand_score(prompts[keep], g)))
        a, b, c = np.mean(rows, axis=0)
        res[f'dropped_cluster_{thresh}'] = {'argmax': a, 'assign': b, 'ARI': c}
    print(json.dumps(res, indent=1))
    out = Path(__file__).parent / f'results_{args.branch}.json'
    out.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
