"""exp017: frozen bidirectional encoders (DeBERTa-v3-large, ELECTRA-large, desklib detector) as extra branches.

Step 1 (scan): prompt-grouped 5-fold OOF for every pooled view, plain heads with test-std, C in (0.002, 0.005).
Step 2 (blend): top views per encoder as plain + chunk-centred branches added to the V5 v5 blend, fold-0 k-sim
(20 pools, k = 1..4), with the LoRA branch and exact distinct-author decoding (T 0.25), weights on a small grid.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'external' / 'runs'
EXP = ROOT / 'experiments'
HERE = Path(__file__).parent
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(EXP / 'exp011_multi_backbone_blend'))
from ntl.postprocess import topic_clusters  # noqa: E402
from run import center, fit_centred, load_view  # noqa: E402

sys.path.insert(0, str(EXP / 'exp016_exact_decoding'))
ENCODERS = ('debv3l', 'electl', 'desk')


def fold_preds(X, y, folds, k, C):
    f, v = folds != k, folds == k
    sc = StandardScaler().fit(X[f])
    lr = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(X[f]), y[f])
    Xv = X[v]
    return lr.predict_log_proba((Xv - Xv.mean(0)) / (Xv.std(0) + 1e-6))


def enc_views(key, ids):
    z = np.load(RUNS / 'encoders' / f'enc_{key}_train.npz')
    pos = {i: n for n, i in enumerate(z['ids'])}
    order = np.array([pos[i] for i in ids])
    return {v: z[v][order].astype(np.float32) for v in z.files if v != 'ids'}


def scan():
    z = np.load(RUNS / 'v1' / 'oof.npz', allow_pickle=True)
    y, folds, ids = z['y'], z['fold'], z['ids']
    res, oofs = {}, {}
    for key in ENCODERS:
        views = enc_views(key, ids)
        for v, X in views.items():
            for C in (0.002, 0.005):
                parts = Parallel(n_jobs=5)(delayed(fold_preds)(X, y, folds, k, C) for k in range(5))
                P = np.zeros((len(y), 18), np.float32)
                for k, p in enumerate(parts):
                    P[folds == k] = p
                res[f'{key}|{v}|C{C}'] = round(balanced_accuracy_score(y, P.argmax(1)), 4)
                oofs[f'{key}|{v}|C{C}'] = P
                print(f'{key} {v} C={C}: {res[f"{key}|{v}|C{C}"]}', flush=True)
    np.savez_compressed(HERE / 'oof_encoders.npz', **oofs)
    (HERE / 'scan.json').write_text(json.dumps(res, indent=1))




def blend(top=2, seeds=20, combos=None):
    from run import center as _c  # noqa: F401  (exp011 helpers already imported)
    sys.path.insert(0, str(EXP / 'exp016_exact_decoding'))
    import importlib.util
    spec = importlib.util.spec_from_file_location('exp016', EXP / 'exp016_exact_decoding' / 'run.py')
    exp016 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exp016)
    decode = exp016.decode
    scanres = json.loads((HERE / 'scan.json').read_text())
    oofs = np.load(HERE / 'oof_encoders.npz')
    V2 = json.loads((EXP / 'exp011_multi_backbone_blend' / 'results.json').read_text())
    z = np.load(RUNS / 'v1' / 'oof.npz', allow_pickle=True)
    y, prompts, folds, ids = z['y'], z['prompt_id'], z['fold'], z['ids']
    pos = {i: n for n, i in enumerate(ids)}
    h = {k: np.load(p) for k, p in {'s42': RUNS / 'lora1' / 'holdout_0_ep2.npz', 's7': RUNS / 'lora2' / 'holdout_0_seed7_ep2.npz',
                                     'gem': RUNS / 'lora3' / 'holdout_0_backbonegemma_ep2.npz'}.items()}
    rows0 = np.array([pos[i] for i in h['s42']['ids']])
    fold = folds[rows0[0]]
    lora = np.zeros((len(y), 18))
    lora[rows0] = ((h['s42']['logp'] + h['s7']['logp']) / 2 + h['gem']['logp']) / 2
    log = lambda P: np.log(np.clip(P, 1e-12, 1))
    texts = pd.read_csv(ROOT / 'data' / 'train.csv').set_index('id').loc[ids].text.to_numpy(dtype=object)
    w = dict(V2['weights'])
    plain = {'svm': log(z['svm']), 'tfidf4': log(np.load(EXP / 'exp009_text_views' / 'oof_tfidf4_C20.npy'))}
    for name, views in V2['chosen'].items():
        oof = np.load(EXP / 'exp010_layer_scan_v2' / f'oof_{name}.npz')
        plain[f'{name}|plain'] = np.mean([oof[f'{v}|teststd'] for v in views], 0)
    chosen = {}
    for key in ENCODERS:
        cands = sorted(((v, k) for k, v in scanres.items() if k.startswith(key + '|')), reverse=True)[:top]
        chosen[key] = [(k.split('|')[1], float(k.split('|')[2][1:])) for _, k in cands]
        plain[f'{key}|plain'] = np.mean([oofs[k] for _, k in cands], 0)
        print(key, 'views', chosen[key], 'plain OOF', round(balanced_accuracy_score(y, plain[f'{key}|plain'].argmax(1)), 4))
    feats = {key: enc_views(key, ids) for key in ENCODERS}
    jobs = [(n, v) for n, vs in V2['chosen'].items() for v in vs]
    enc_jobs = [(key, v, C) for key in ENCODERS for v, C in chosen[key]]
    fits = Parallel(n_jobs=5)(delayed(fit_centred)(load_view(n, v), y, prompts, folds, fold, 0.002) for n, v in jobs)
    efits = Parallel(n_jobs=5)(delayed(fit_centred)(feats[k][v], y, prompts, folds, fold, C) for k, v, C in enc_jobs)
    X0 = {(n, v): load_view(n, v)[rows0] for n, v in jobs}
    fold_prompts = np.unique(prompts[rows0])

    # full coverage, plain branches only (no LoRA), all 2699 rows
    base = sum(w[k] * plain[k] for k in plain if '|plain' in k and k.split('|')[0] in V2['chosen'] or k in ('svm', 'tfidf4'))
    print('full coverage plain, no encoders', round(balanced_accuracy_score(y, base.argmax(1)), 4))
    for key in ENCODERS:
        for ew in (0.5, 1.0, 2.0):
            print(f'  + {key} plain w={ew}', round(balanced_accuracy_score(y, (base + ew * plain[f'{key}|plain']).argmax(1)), 4))
    for ew in (0.5, 1.0):
        S = base + ew * sum(plain[f'{key}|plain'] for key in ENCODERS)
        print(f'  + all three plain w={ew}', round(balanced_accuracy_score(y, S.argmax(1)), 4))

    pools = []
    for kp in (1, 2, 3, 4):
        for seed in range(seeds):
            r = np.random.default_rng(1000 + seed)
            keep = np.concatenate([r.choice(np.where(prompts[rows0] == p)[0], size=kp, replace=False) for p in fold_prompts])
            idx = rows0[keep]
            g = topic_clusters(texts[idx], 0.9)
            single = np.bincount(g)[g] < 2
            S = sum(w[k] * plain[k][idx] for k in plain if not k.split('|')[0] in ENCODERS)
            for name, views in V2['chosen'].items():
                cen = np.mean([fits[jobs.index((name, v))][1].predict_log_proba(
                    fits[jobs.index((name, v))][0].transform(center(X0[name, v][keep], g))) for v in views], 0)
                cen[single] = plain[f'{name}|plain'][idx][single]
                S = S + w[f'{name}|centred'] * cen
            S = S + 3 * lora[idx]
            E = {}
            for key in ENCODERS:
                cen = np.mean([efits[enc_jobs.index((key, v, C))][1].predict_log_proba(
                    efits[enc_jobs.index((key, v, C))][0].transform(center(feats[key][v][idx], g))) for v, C in chosen[key]], 0)
                cen[single] = plain[f'{key}|plain'][idx][single]
                E[key] = (plain[f'{key}|plain'][idx], cen)
            pools.append((kp, idx, g, S, E))

    def score(ew):
        res = {}
        for kp, idx, g, S, E in pools:
            T = S + sum(ew[key][0] * E[key][0] + ew[key][1] * E[key][1] for key in ENCODERS)
            res.setdefault(kp, []).append(balanced_accuracy_score(y[idx], decode(T, g, 0.25).argmax(1)))
        return {kp: round(float(np.mean(v)), 4) for kp, v in res.items()}

    zero = {key: (0, 0) for key in ENCODERS}
    if combos:
        out = {}
        for c in combos:
            ew = {key: tuple(c.get(key, (0, 0))) for key in ENCODERS}
            r = score(ew)
            out[json.dumps(c)] = r
            print('k-sim', c, r, 'mean', round(np.mean(list(r.values())), 4), flush=True)
        (HERE / 'blend_combos.json').write_text(json.dumps(out, indent=1))
        return
    out = {'none': score(zero)}
    print('k-sim none', out['none'], flush=True)
    for key in ENCODERS:
        for pw, cw in ((0.5, 0), (1, 0), (0.5, 0.5), (1, 1), (1.5, 1)):
            ew = dict(zero)
            ew[key] = (pw, cw)
            r = score(ew)
            out[f'{key} {pw}/{cw}'] = r
            print(f'k-sim {key} plain {pw} centred {cw}', r, 'mean', round(np.mean(list(r.values())), 4), flush=True)
    for pw, cw in ((0.5, 0), (0.5, 0.5), (1, 0.5), (1, 1)):
        r = score({key: (pw, cw) for key in ENCODERS})
        out[f'all {pw}/{cw}'] = r
        print(f'k-sim all three plain {pw} centred {cw}', r, 'mean', round(np.mean(list(r.values())), 4), flush=True)
    (HERE / 'blend.json').write_text(json.dumps({'chosen': chosen, 'results': out}, indent=1))


if __name__ == '__main__':
    scan() if sys.argv[1:] == ['scan'] else blend(combos=json.loads(sys.argv[1]) if sys.argv[1:] else None)
