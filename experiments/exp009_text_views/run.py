"""exp009: 4-view TF-IDF logistic regression (char 3-5, word 1-3, word-shape text, function-word text) vs the
V1 calibrated SVM, alone and blended with the V5 plain Qwen3-8B OOF. Same prompt-grouped folds."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / 'external' / 'runs'
FUNCTION_WORDS = set((
    'a about above after again against all am an and any are as at be because been before being below between both '
    'but by can could did do does doing down during each few for from further had has have having he her here hers '
    'herself him himself his how i if in into is it its itself just me more most my myself no nor not now of off on '
    'once only or other our ours ourselves out over own same she should so some such than that the their theirs them '
    'themselves then there these they this those through to too under until up very was we were what when where which '
    'while who whom why will with would you your yours yourself yourselves yet even still never always every rather '
    'perhaps almost quite simply truly deeply instead whether though although thus hence therefore however').split())
shape_text = lambda t: re.sub(r"[^\W\d_]+", lambda m: 'X' if m[0].isupper() else 'x', t)
function_text = lambda t: ' '.join(w.lower() if w.lower() in FUNCTION_WORDS or not w.isalnum() else 'CONTENT'
                                   for w in re.findall(r"\w+|[^\w\s]", t))
VIEWS = [(lambda t: t, dict(analyzer='char', ngram_range=(3, 5), max_features=250000), 1.0),
         (lambda t: t, dict(analyzer='word', ngram_range=(1, 3), max_features=180000, token_pattern=r"(?u)\b\w+\b|[^\w\s]"), 0.7),
         (shape_text, dict(analyzer='char', ngram_range=(2, 6), max_features=60000), 0.5),
         (function_text, dict(analyzer='word', ngram_range=(1, 3), max_features=50000, token_pattern=r"\S+"), 0.5)]


def tfidf4(tr, te, y, C):
    A, B = [], []
    for fn, opts, w in VIEWS:
        v = TfidfVectorizer(min_df=2, sublinear_tf=True, lowercase=False, **opts)
        A.append(v.fit_transform([fn(t) for t in tr]) * w)
        B.append(v.transform([fn(t) for t in te]) * w)
    return LogisticRegression(C=C, max_iter=3000).fit(hstack(A).tocsr(), y).predict_proba(hstack(B).tocsr())


def main():
    z = np.load(RUNS / 'v5' / 'oof.npz', allow_pickle=True)
    y, folds = z['y'], z['fold']
    v1 = np.load(RUNS / 'v1' / 'oof.npz', allow_pickle=True)
    assert list(v1['ids']) == list(z['ids'])
    texts = pd.read_csv(ROOT / 'data' / 'train.csv').set_index('id').loc[z['ids']].text.to_numpy(dtype=object)
    log = lambda P: np.log(np.clip(P, 1e-12, 1))
    ba = lambda S: round(balanced_accuracy_score(y, S.argmax(1)), 4)
    res = {}
    for C in (20, 50):
        parts = Parallel(n_jobs=5)(delayed(tfidf4)(texts[folds != k], texts[folds == k], y[folds != k], C) for k in range(5))
        P = np.zeros((len(y), 18))
        for k, p in enumerate(parts):
            P[folds == k] = p
        np.save(Path(__file__).parent / f'oof_tfidf4_C{C}.npy', P)
        svm, q = log(z['svm']), log(z['qwen'])
        res[f'C={C}'] = {'tfidf4': ba(P), 'svm': ba(svm), 'svm+qwen': ba(0.5 * svm + 0.5 * q),
                         'tfidf4+qwen': ba(0.5 * log(P) + 0.5 * q),
                         'svm+tfidf4+qwen': ba(0.25 * svm + 0.25 * log(P) + 0.5 * q),
                         'svm+tfidf4': ba(0.5 * svm + 0.5 * log(P))}
        print(C, res[f'C={C}'], flush=True)
    (Path(__file__).parent / 'results.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
