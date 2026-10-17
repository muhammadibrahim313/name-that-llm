"""exp019: within-family specialists for the classes the blend mixes up (GLM pair, GPT, Gemini, Claude).

For each family, plain heads (test-std, as in the global blend) are fitted on that family's training rows only, per
frozen view, prompt-grouped 5-fold OOF. They re-rank inside the family while keeping the family's total mass:
S'[F] = logsumexp(S[F]) + log_softmax(S[F] + lam * log p_spec(.|F)).
Reported: within-family accuracy (argmax restricted to the true family) and full balanced accuracy of the
full-coverage plain blend, before and after.
"""
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.special import log_softmax, logsumexp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'external' / 'runs'
EXP = ROOT / 'experiments'
HERE = Path(__file__).parent
sys.path.insert(0, str(EXP / 'exp011_multi_backbone_blend'))
from run import load_view  # noqa: E402

LABELS = sorted(['gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra',
                 'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash',
                 'claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5',
                 'qwen3.8-max', 'glm-5.3', 'glm-5.3-flash', 'kimi-k3'])
FAMILIES = {'glm': ['glm-5.3', 'glm-5.3-flash'],
            'gpt': ['gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra'],
            'gemini': ['gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash'],
            'claude': ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5'],
            'claude+glm': ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5',
                           'glm-5.3', 'glm-5.3-flash']}
V2 = json.loads((EXP / 'exp011_multi_backbone_blend' / 'results.json').read_text())


def spec_oof(X, y, folds, cls, C):
    """Family head OOF: scaler on all fit rows, LR on the family's fit rows, test-std on the whole held-out fold."""
    out = np.zeros((len(y), len(cls)), np.float32)
    lab = {c: i for i, c in enumerate(cls)}
    for k in range(5):
        f, v = folds != k, folds == k
        fam = f & np.isin(y, cls)
        sc = StandardScaler().fit(X[f])
        lr = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(X[fam]), [lab[c] for c in y[fam]])
        Xv = X[v]
        out[v] = lr.predict_log_proba((Xv - Xv.mean(0)) / (Xv.std(0) + 1e-6))
    return out


def main():
    import pickle
    D = pickle.load(open(EXP / 'exp018_five_fold_sim' / 'pools.pkl', 'rb'))
    y, folds, F = D['y'], D['folds'], D['full']
    W = {**V2['weights'], 'debv3l|plain': 2.0}
    S = sum(w * F[k] for k, w in W.items() if k in F and '|centred' not in k)
    print('global plain blend', round(balanced_accuracy_score(y, S.argmax(1)), 4))
    views = [(n, v) for n, vs in V2['chosen'].items() for v in vs]
    X = {nv: load_view(*nv) for nv in views}
    res = {}
    for fam, names in FAMILIES.items():
        cls = [LABELS.index(c) for c in names]
        for C in (0.002, 0.01):
            parts = Parallel(n_jobs=8)(delayed(spec_oof)(X[nv], y, folds, cls, C) for nv in views)
            # per-backbone mean over its views, then the global blend's backbone weights
            spec = 0
            for name, vs in V2['chosen'].items():
                spec = spec + W[f'{name}|plain'] * np.mean([parts[views.index((name, v))] for v in vs], 0)
            spec = log_softmax(spec, 1)
            rows = np.isin(y, cls)
            within_g = (np.array(cls)[S[rows][:, cls].argmax(1)] == y[rows]).mean()
            within_s = (np.array(cls)[spec[rows].argmax(1)] == y[rows]).mean()
            line = f'{fam:10s} C={C}: within-family acc global {within_g:.3f} specialist {within_s:.3f} |'
            for lam in (0.5, 1, 2, 4):
                S2 = S.copy()
                S2[:, cls] = logsumexp(S[:, cls], 1, keepdims=True) + log_softmax(S[:, cls] + lam * spec, 1)
                within = (np.array(cls)[S2[rows][:, cls].argmax(1)] == y[rows]).mean()
                ba = balanced_accuracy_score(y, S2.argmax(1))
                res[f'{fam}|C{C}|lam{lam}'] = (round(float(within), 4), round(float(ba), 4))
                line += f' lam {lam}: within {within:.3f} bacc {ba:.4f}'
            print(line, flush=True)
            np.save(HERE / f'spec_{fam}_C{C}.npy', spec)
    (HERE / 'results.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
