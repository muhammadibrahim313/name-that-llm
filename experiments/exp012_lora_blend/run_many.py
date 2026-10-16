"""exp012b: LoRA weight in the V5 v2 blend on fold 0, k-sim with many random pools.

Centred heads are fitted once on folds 1-4 and applied to 20 random k-per-prompt pools of fold-0 prompts
(clusters recovered from the kept texts), so the small-pool noise of run.py averages out.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'external' / 'runs'
EXP = ROOT / 'experiments'
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(EXP / 'exp011_multi_backbone_blend'))
from ntl.postprocess import topic_clusters  # noqa: E402
from run import center, fit_centred, load_view  # noqa: E402

V2 = json.loads((EXP / 'exp011_multi_backbone_blend' / 'results.json').read_text())


def main(path, seeds=20):
    z = np.load(RUNS / 'v1' / 'oof.npz', allow_pickle=True)
    y, prompts, folds, ids = z['y'], z['prompt_id'], z['fold'], z['ids']
    h = np.load(path)
    pos = {i: n for n, i in enumerate(ids)}
    rows0 = np.array([pos[i] for i in h['ids']])
    fold = folds[rows0[0]]
    lora = np.zeros((len(y), 18))
    lora[rows0] = h['logp']
    log = lambda P: np.log(np.clip(P, 1e-12, 1))
    texts = pd.read_csv(ROOT / 'data' / 'train.csv').set_index('id').loc[ids].text.to_numpy(dtype=object)
    w = V2['weights']
    plain = {'svm': log(z['svm']), 'tfidf4': log(np.load(EXP / 'exp009_text_views' / 'oof_tfidf4_C20.npy'))}
    for name, views in V2['chosen'].items():
        oof = np.load(EXP / 'exp010_layer_scan_v2' / f'oof_{name}.npz')
        plain[f'{name}|plain'] = np.mean([oof[f'{v}|teststd'] for v in views], 0)
    jobs = [(n, v) for n, vs in V2['chosen'].items() for v in vs]
    fits = Parallel(n_jobs=5)(delayed(fit_centred)(load_view(n, v), y, prompts, folds, fold, 0.002) for n, v in jobs)
    X0 = {(n, v): load_view(n, v)[rows0] for n, v in jobs}
    fold_prompts = np.unique(prompts[rows0])
    res = {}
    for kp in (2, 3):
        for seed in range(seeds):
            r = np.random.default_rng(1000 + seed)
            keep = np.concatenate([r.choice(np.where(prompts[rows0] == p)[0], size=kp, replace=False) for p in fold_prompts])
            idx = rows0[keep]
            g = topic_clusters(texts[idx], 0.9)
            single = np.bincount(g)[g] < 2
            P = sum(w[k] * plain[k][idx] for k in plain)
            C = 0
            for name, views in V2['chosen'].items():
                cen = np.mean([fits[jobs.index((name, v))][1].predict_log_proba(
                    fits[jobs.index((name, v))][0].transform(center(X0[name, v][keep], g))) for v in views], 0)
                cen[single] = plain[f'{name}|plain'][idx][single]
                C = C + w[f'{name}|centred'] * cen
            for lw in (0, 1, 2, 3, 4):
                for variant, S in (('plain', P), ('plain+centred', P + C)):
                    res.setdefault(f'k={kp} {variant} lora={lw}', []).append(
                        balanced_accuracy_score(y[idx], (S + lw * lora[idx]).argmax(1)))
            res.setdefault(f'k={kp} lora alone', []).append(balanced_accuracy_score(y[idx], lora[idx].argmax(1)))
    out = {k: round(float(np.mean(v)), 4) for k, v in res.items()}
    for k, v in out.items():
        print(k, v)
    (Path(__file__).parent / 'results_many.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
