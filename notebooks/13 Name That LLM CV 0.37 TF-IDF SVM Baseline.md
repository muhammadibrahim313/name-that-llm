# Name That LLM CV 0.37 TF-IDF SVM Baseline

Source: https://www.kaggle.com/code/dariushafshar/name-that-llm-cv-0-37-tf-idf-svm-baseline

Public source download: https://www.kaggle.com/kernels/scriptcontent/358474796/download

Captured: 15 October 2026

Notebook Markdown, code cells, and saved textual outputs are reproduced below. Embedded plot/image outputs, where present, remain available on the original notebook page.

## Notebook content

```python
# Name That LLM | char+word TF-IDF + style SVM | grouped CV 0.3685
import os, re, numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler

import glob
_h = glob.glob('/kaggle/input/**/train.csv', recursive=True)
D = os.path.dirname(_h[0]) if _h else 'data'
print('data dir', D)
OUT = '/kaggle/working' if os.path.exists('/kaggle/working') else '.'
train, test = pd.read_csv(f'{D}/train.csv'), pd.read_csv(f'{D}/test.csv')

def style(t):
    L = len(t); w = t.split()
    return [np.log1p(L), np.log1p(len(w)), t.count('\n')/max(L,1)*100, t.count('\n\n'), t.count('—'), t.count('–'),
            t.count(','), t.count('.'), t.count(';'), t.count(':'), t.count('"'), t.count("'"), t.count('’'), t.count('“'),
            t.count('*'), t.count('#'), t.count('('), t.count('-'), sum(c.isupper() for c in t)/max(L,1),
            np.mean([len(x) for x in w]) if w else 0, len(re.findall(r'[.!?]', t))/max(len(w),1),
            t.count('!'), t.count('?'), t.count('…'), t.count('...')]

char = TfidfVectorizer(analyzer='char', ngram_range=(1,5), sublinear_tf=True, lowercase=False, min_df=2, max_features=300000)
word = TfidfVectorizer(analyzer='word', ngram_range=(1,2), sublinear_tf=True, lowercase=False, min_df=2, token_pattern=r'\S+')
S_tr, S_te = (np.array([style(t) for t in d.text]) for d in (train, test))
sc = StandardScaler().fit(S_tr)
X_tr = sp.hstack([char.fit_transform(train.text), word.fit_transform(train.text), sp.csr_matrix(sc.transform(S_tr)*0.3)]).tocsr()
X_te = sp.hstack([char.transform(test.text), word.transform(test.text), sp.csr_matrix(sc.transform(S_te)*0.3)]).tocsr()
pred = LinearSVC(C=1).fit(X_tr, train.model).predict(X_te)
sub = pd.DataFrame({'id': test.id.astype(str), 'model': pred.astype(str)})
sub.to_parquet(f'{OUT}/submission.parquet', index=False)
print(sub.shape, sub.model.value_counts().to_dict())
```
