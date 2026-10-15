"""exp004: which test structures make per-cluster assignment help, do nothing, or hurt?

V2 (assignment) scored 0.427 on the public LB vs 0.429 for V1, although exp001 predicted +10 points
for "every prompt keeps 40-100% of its models". Here each prompt keeps only k random passages, which
shrinks clusters and makes topic clusters merge different prompts.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from ntl.postprocess import assign, topic_clusters  # noqa: E402


def main():
    z = np.load(ROOT / 'external' / 'runs' / 'v1' / 'oof.npz', allow_pickle=True)
    y, prompts = z['y'], z['prompt_id']
    logp = 0.5 * np.log(np.clip(z['svm'], 1e-12, 1)) + 0.5 * np.log(np.clip(z['qwen'], 1e-12, 1))
    texts = pd.read_csv(ROOT / 'data' / 'train.csv').set_index('id').loc[z['ids']].text.to_numpy(dtype=object)
    res = {}
    for k in [2, 3, 4, 6, 9, 12]:
        rows = []
        for seed in range(5):
            r = np.random.default_rng(seed)
            keep = np.zeros(len(y), bool)
            for p in np.unique(prompts):
                idx = np.where(prompts == p)[0]
                keep[r.choice(idx, size=min(k, len(idx)), replace=False)] = True
            i = np.where(keep)[0]
            g = topic_clusters(texts[i], 0.9)
            pure = assign(logp[i], prompts[i])
            rows.append({'argmax': balanced_accuracy_score(y[i], logp[i].argmax(1)),
                         'assign_clusters': balanced_accuracy_score(y[i], assign(logp[i], g)),
                         'assign_true_prompts': balanced_accuracy_score(y[i], pure),
                         'ARI': adjusted_rand_score(prompts[i], g), 'n_clusters': len(np.unique(g))})
        res[f'k={k}'] = pd.DataFrame(rows).mean().round(4).to_dict()
        print(f'k={k}', json.dumps(res[f'k={k}']), flush=True)
    (Path(__file__).parent / 'results.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
