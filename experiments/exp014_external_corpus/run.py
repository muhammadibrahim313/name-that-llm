"""exp014: does the external 18-model corpus (olegzholobov/name-that-llm-response-corpus, 40-250-word view) help?

Text-only probe: char 1-5 + word 1-2 TF-IDF LinearSVC, prompt-grouped 5-fold on train; external passages are
added to every fold's training set (flattened to one paragraph, markdown marks removed) with a row weight.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parents[2]


def flatten(t):
    t = re.sub(r'^\s{0,3}(#+|[-*+]|\d+[.)])\s+', '', t, flags=re.M)
    t = re.sub(r'\*\*|__|`', '', t)
    return re.sub(r'\s+', ' ', t).strip()


def main():
    tr = pd.read_csv(ROOT / 'data' / 'train.csv')
    labels = sorted(tr.model.unique())
    y = tr.model.map({m: i for i, m in enumerate(labels)}).to_numpy()
    w = pd.read_parquet(ROOT / 'external' / 'ext_corpus' / 'external_short_wide.parquet')
    ext = w.melt(id_vars=['id', 'prompt'], var_name='model', value_name='text').dropna(subset=['text'])
    ext['flat'] = ext.text.map(flatten)
    ext['one_par'] = ~ext.text.str.strip().str.contains('\n')
    ext_y = ext.model.map({m: i for i, m in enumerate(labels)}).to_numpy()
    print('external', len(ext), 'one paragraph', ext.one_par.sum())
    folds = list(GroupKFold(5).split(tr.text, y, tr.prompt_id))
    variants = {'train only': None, 'ext w=1': (np.ones(len(ext), bool), 1.0), 'ext w=0.3': (np.ones(len(ext), bool), 0.3),
                'ext one-paragraph w=1': (ext.one_par.to_numpy(), 1.0)}
    for name, v in variants.items():
        pred = np.zeros(len(tr), int)
        for fit, val in folds:
            texts = list(tr.text.iloc[fit])
            yy, sw = list(y[fit]), [1.0] * len(fit)
            if v is not None:
                m, wt = v
                texts += list(ext.flat[m])
                yy += list(ext_y[m])
                sw += [wt] * int(m.sum())
            yy, sw = np.array(yy), np.array(sw)
            cw = len(yy) / (18 * np.bincount(yy, weights=sw, minlength=18))
            sw = sw * cw[yy]
            vc = TfidfVectorizer(analyzer='char', ngram_range=(1, 5), sublinear_tf=True, min_df=2, max_features=300000)
            vw = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=200000)
            X = hstack([vc.fit_transform(texts), vw.fit_transform(texts)]).tocsr()
            Xv = hstack([vc.transform(tr.text.iloc[val]), vw.transform(tr.text.iloc[val])]).tocsr()
            clf = LinearSVC(C=0.3).fit(X, yy, sample_weight=sw)
            pred[val] = clf.predict(Xv)
        print(f'{name}: {balanced_accuracy_score(y, pred):.4f}', flush=True)


if __name__ == '__main__':
    main()
