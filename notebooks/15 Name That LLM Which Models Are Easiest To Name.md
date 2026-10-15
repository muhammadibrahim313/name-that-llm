# Name That LLM Which Models Are Easiest To Name

Source: https://www.kaggle.com/code/dariushafshar/name-that-llm-which-models-are-easiest-to-name

Public source download: https://www.kaggle.com/kernels/scriptcontent/358475838/download

Captured: 15 October 2026

Notebook Markdown, code cells, and saved textual outputs are reproduced below. Embedded plot/image outputs, where present, remain available on the original notebook page.

## Notebook content

```python
# Name That LLM | Which models are easiest to name? Style fingerprints (CV 0.3685)
import glob, pandas as pd
d = glob.glob('/kaggle/input/**/model_style_fingerprints.csv', recursive=True)
base = d[0].rsplit('/',1)[0] if d else '../dataset'
fp = pd.read_csv(f'{base}/model_style_fingerprints.csv', index_col=0)
cm = pd.read_csv(f'{base}/confusion_matrix.csv', index_col=0)
recall = (pd.Series({m: cm.loc[m, m] / cm.loc[m].sum() for m in cm.index})).sort_values()
print('Per-model recall under grouped CV (chance 0.056):'); print(recall.round(3).to_string())
print('\nMost confused pairs (true -> predicted, count):')
off = cm.stack(); off = off[[a != b for a, b in off.index]].sort_values(ascending=False).head(10); print(off.to_string())
z = (fp - fp.mean()) / fp.std()
print('\nSignature feature per model (largest |z|):')
for m in fp.index:
    f = z.loc[m].abs().idxmax(); print(f'{m:28s} {f:16s} z={z.loc[m, f]:+.2f}')
```
