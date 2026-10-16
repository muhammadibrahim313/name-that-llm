"""exp012: weight of the LoRA fine-tuned Qwen3-8B in the V5 v2 blend, from its fold-0 holdout predictions.

Only fold 0 has LoRA predictions, so every score here is on fold-0 rows: full coverage with plain branches,
and the k-per-prompt simulation (pools from exp011, restricted to fold 0) with centred branches.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'external' / 'runs'
EXP = ROOT / 'experiments'
sys.path.insert(0, str(ROOT / 'src'))
from ntl.postprocess import topic_clusters  # noqa: E402

V2 = json.loads((EXP / 'exp011_multi_backbone_blend' / 'results.json').read_text())


def main(path):
    z = np.load(RUNS / 'v1' / 'oof.npz', allow_pickle=True)
    y, prompts, folds, ids = z['y'], z['prompt_id'], z['fold'], z['ids']
    h = np.load(path)
    lora = np.full((len(y), 18), np.nan)
    pos = {i: n for n, i in enumerate(ids)}
    lora[[pos[i] for i in h['ids']]] = h['logp']
    f0 = ~np.isnan(lora[:, 0])
    assert (folds[f0] == folds[f0][0]).all()
    print('LoRA alone, fold rows:', round(balanced_accuracy_score(y[f0], lora[f0].argmax(1)), 4))
    log = lambda P: np.log(np.clip(P, 1e-12, 1))
    texts = pd.read_csv(ROOT / 'data' / 'train.csv').set_index('id').loc[ids].text.to_numpy(dtype=object)
    w = V2['weights']
    plain = {'svm': log(z['svm']), 'tfidf4': log(np.load(EXP / 'exp009_text_views' / 'oof_tfidf4_C20.npy'))}
    for name, views in V2['chosen'].items():
        oof = np.load(EXP / 'exp010_layer_scan_v2' / f'oof_{name}.npz')
        plain[f'{name}|plain'] = np.mean([oof[f'{v}|teststd'] for v in views], 0)
    base_full = sum(w[k] * plain[k] for k in plain)
    ba = lambda S, m: balanced_accuracy_score(y[m], S[m].argmax(1))
    print('fold rows, full coverage, plain branches only:')
    for lw in (0, 0.5, 1, 2, 3, 4, 6):
        print(f'  lora weight {lw}: {ba(base_full + lw * np.nan_to_num(lora), f0):.4f}')

    # k-sim restricted to the LoRA fold, with the cached centred branches
    print('k-sim on fold rows (centred branches included):')
    rows = {}
    pi = 0
    for kp in (2, 3):
        for seed in range(3):
            r = np.random.default_rng(100 + seed)
            keep = np.zeros(len(y), bool)
            for p in np.unique(prompts):
                mem = np.where(prompts == p)[0]
                keep[r.choice(mem, size=min(kp, len(mem)), replace=False)] = True
            idx = np.where(keep)[0]
            g = topic_clusters(texts[idx], 0.9)
            single = np.bincount(g)[g] < 2
            S = sum(w[k] * plain[k][idx] for k in plain)
            for name, views in V2['chosen'].items():
                cen = np.mean([np.load(EXP / 'exp011_multi_backbone_blend' / 'cache' / f'cen_{name}_{v}_C0.002_s3.npz')[f'p{pi}']
                               for v in views], 0)
                cen[single] = plain[f'{name}|plain'][idx][single]
                S = S + w[f'{name}|centred'] * cen
            m = f0[idx]
            for lw in (0, 1, 2, 3, 4, 6):
                rows.setdefault((kp, lw), []).append(
                    balanced_accuracy_score(y[idx][m], (S + lw * np.nan_to_num(lora[idx]))[m].argmax(1)))
            pi += 1
    for (kp, lw), v in sorted(rows.items()):
        print(f'  k={kp} lora weight {lw}: {np.mean(v):.4f}')


if __name__ == '__main__':
    main(sys.argv[1])
