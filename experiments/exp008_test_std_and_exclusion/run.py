"""exp008: two transductive tricks from the top public notebooks, under the k-per-prompt simulation.

* test-std: plain heads see validation features standardised with validation statistics instead of the
  training scaler (removes the global shift between train and unseen prompts).
* logit exclusion: inside a recovered topic group, subtract alpha x the mean blended score of the other
  members (a soft "each model answers a prompt once").
Uses the V5 setup: Qwen3-8B layers 4/6/8/22, plain + chunk-centred heads, V1 SVM OOF, 0.4/0.3/0.3 blend.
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
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments' / 'exp007_centred_any_embedding'))
from ntl.postprocess import topic_clusters  # noqa: E402
from run import center, fit_heads  # noqa: E402

LAYERS, C, CHUNKS = (4, 6, 8, 22), 0.002, (2, 3, 4, 6)
log = lambda P: np.log(np.clip(P, 1e-12, 1))


def head_logp(pipe, X):
    return pipe[-1].predict_log_proba(X)


def std_with(X, ref):
    return (X - ref.mean(0)) / (ref.std(0) + 1e-6)


def exclusion(z, g, alpha):
    z = z.copy()
    z0 = z.copy()
    for c in np.unique(g):
        m = np.where(g == c)[0]
        if len(m) > 1:
            z[m] = z0[m] - alpha * (z0[m].sum(0) - z0[m]) / (len(m) - 1)
    return z


def main():
    z = np.load(RUNS / 'v1' / 'oof.npz', allow_pickle=True)
    y, prompts, folds, svm = z['y'], z['prompt_id'], z['fold'], z['svm']
    meta = json.loads((RUNS / 'embed1/train_qwen3-8b-base.json').read_text())
    E = np.load(RUNS / 'embed1/train_qwen3-8b-base.npy', mmap_mode='r')
    X = {L: np.asarray(E[:, meta['layers'].index(L)], dtype=np.float32) for L in LAYERS}
    texts = pd.read_csv(ROOT / 'data' / 'train.csv').set_index('id').loc[z['ids']].text.to_numpy(dtype=object)
    jobs = [(L, k) for L in LAYERS for k in np.unique(folds)]
    heads = dict(zip(jobs, Parallel(n_jobs=4)(delayed(fit_heads)(X[L], y, prompts, folds, k, C, CHUNKS) for L, k in jobs)))

    res = {}
    for kp in (2, 3):
        rows = []
        for seed in range(3):
            r = np.random.default_rng(100 + seed)
            keep = np.zeros(len(y), bool)
            for p in np.unique(prompts):
                mem = np.where(prompts == p)[0]
                keep[r.choice(mem, size=min(kp, len(mem)), replace=False)] = True
            idx = np.where(keep)[0]
            g = topic_clusters(texts[idx], 0.9)
            single = np.bincount(g)[g] < 2
            n = len(idx)
            Pp, Pfold, Pkept, Pc = (np.zeros((n, 18)) for _ in range(4))
            for L in LAYERS:
                Xc = center(X[L][idx], g)
                for k in np.unique(folds):
                    m = folds[idx] == k
                    plain, centred = heads[L, k]
                    Xv = X[L][idx][m]
                    Pp[m] += plain.predict_log_proba(Xv) / len(LAYERS)
                    Pfold[m] += head_logp(plain, std_with(Xv, X[L][folds == k])) / len(LAYERS)
                    Pkept[m] += head_logp(plain, std_with(Xv, Xv)) / len(LAYERS)
                    Pc[m] += centred.predict_log_proba(Xc[m]) / len(LAYERS)
            Pc[single] = Pp[single]
            yk, sk = y[idx], log(svm[idx])
            ba = lambda S: balanced_accuracy_score(yk, S.argmax(1))
            row = {'plain': ba(Pp), 'plain_teststd_fold': ba(Pfold), 'plain_teststd_kept': ba(Pkept)}
            for nm, P in (('v5', Pp), ('teststd_fold', Pfold), ('teststd_kept', Pkept)):
                Pc_ = Pc.copy()
                Pc_[single] = P[single]
                blend = 0.4 * sk + 0.3 * P + 0.3 * Pc_
                row[f'three_way_{nm}'] = ba(blend)
                for a in (0.1, 0.2, 0.3):
                    row[f'three_way_{nm}_excl{a}'] = ba(exclusion(blend, g, a))
            rows.append(row)
        res[f'k={kp}'] = pd.DataFrame(rows).mean().round(4).to_dict()
        print(f'k={kp}', json.dumps(res[f'k={kp}'], indent=1), flush=True)
    (Path(__file__).parent / 'results.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
