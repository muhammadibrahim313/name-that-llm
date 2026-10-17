"""Build kaggle/ntl-combo/main.py: the public 0.552 pipeline (zbigniewkirchner/ntl-v6, Apache 2.0) and our V5
pipeline run one after the other as scripts, then their log-prob blend and ours are combined.

Usage: python scripts/build_combo.py  (then scripts/py2nb.py kaggle/ntl-combo/main.py kaggle/ntl-combo/ntl-combo.ipynb)
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF_NB = ROOT / 'external' / 'public_nb' / 'zbigniewkirchner_ntl-v6' / 'ntl-v6.ipynb'
OURS = ROOT / 'kaggle' / 'name-that-llm-v5' / 'main.py'
DST = ROOT / 'kaggle' / 'ntl-combo' / 'main.py'

REF_SAVE = '''

# ------------------------------------------------ ntl-combo: keep the raw blend and the Claude-gate scores
np.savez('/kaggle/temp/ref_out.npz', ids=test['id'].to_numpy(dtype=str), LOGIT=LOGIT,
         DC_TE=DC_TE if DC_TE is not None else np.zeros(0), LC_TE=LC_TE if LC_TE is not None else np.zeros(0))
print('ntl-combo: saved ref_out.npz', flush=True)
'''

HEADER = '''# %% [markdown]
# # Name That LLM: combo
# Two complete pipelines, run one after the other on the same GPUs, then blended in log space.
#
# 1. **Reference:** [zbigniewkirchner/ntl-v6](https://www.kaggle.com/code/zbigniewkirchner/ntl-v6) (public LB 0.552, Apache 2.0),
#    unchanged except that it also saves its raw blend (`LOGIT`) and its Claude-gate scores. It builds on Lucas Boesen's
#    LoRA x Adaptive Centering and credits Vladislav Lavrentev, kirilltym, pjmathematician and seyitkaangunes.
# 2. **Ours:** [qasminumber/name-that-llm-v5](https://www.kaggle.com/code/qasminumber/name-that-llm-v5) version 6 (public LB 0.516):
#    frozen Qwen3.5-9B / Qwen3-8B / Gemma-4-12B / Qwen3-14B heads (plain + chunk-centred), DeBERTa-v3-large, SVM and
#    TF-IDF, and LoRA fine-tunes of Gemma-4-12B and Qwen3-8B trained in the notebook.
#
# Final logits = reference `LOGIT` + BETA x log_softmax(0.25 x our blend), then two punctuation rules (curly quotes are
# never Claude or GLM in train, 0 of 1,049; two or more em dashes are Gemini in 1 of 600), the reference's partial
# Sinkhorn balancing, and its Claude gate. If either pipeline fails, the other one's output is used alone.

# %%
import os
os.makedirs('/kaggle/temp/ref', exist_ok=True)
os.makedirs('/kaggle/temp/ours', exist_ok=True)
'''

RUN = '''# %%
import subprocess
import sys
import time

STATUS = {}
for name in ('ref', 'ours'):
    t0 = time.time()
    proc = subprocess.Popen([sys.executable, f'/kaggle/temp/{name}.py'], cwd=f'/kaggle/temp/{name}',
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        print(f'[{name}] {line}', end='', flush=True)
    STATUS[name] = proc.wait()
    print(f'===== {name} exit code {STATUS[name]} after {time.time() - t0:.0f}s', flush=True)
'''

COMBINE = '''# %%
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax

BETA, OURS_T = 0.5, 0.25           # our blend enters as one calibrated member at weight BETA
PUNCT_PEN = 2.0                    # log penalty of the two punctuation rules
BALANCE_ALPHA = 0.5                # reference value
CLAUDE_GATE_LAM, CLAUDE_LORA_LAM = 1.5, 1.0   # reference values
LABELS = np.array(sorted([
    'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra',
    'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash',
    'claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5',
    'qwen3.8-max', 'glm-5.3', 'glm-5.3-flash', 'kimi-k3']))
K = len(LABELS)
DATA = next(p for p in [Path('/kaggle/input/competitions/name-that-llm'), Path('/kaggle/input/name-that-llm')]
            if (p / 'test.csv').exists())
test = pd.read_csv(DATA / 'test.csv', dtype=str)
test['text'] = test['text'].fillna('')
ids = test['id'].to_numpy(dtype=str)

L = np.zeros((len(test), K))
ref = ours = None
if Path('/kaggle/temp/ref_out.npz').exists():
    ref = np.load('/kaggle/temp/ref_out.npz', allow_pickle=True)
    assert (ref['ids'].astype(str) == ids).all() and ref['LOGIT'].shape == L.shape
    L += ref['LOGIT']
if Path('/kaggle/working/test_logp.npz').exists():
    ours = np.load('/kaggle/working/test_logp.npz', allow_pickle=True)
    assert (ours['ids'].astype(str) == ids).all() and list(ours['labels']) == list(LABELS)
    if 'logP' in ours.files:
        L += (BETA if ref is not None else 1.0) * log_softmax(OURS_T * ours['logP'], 1)
    else:
        ours = None
print('members:', 'reference' if ref is not None else '-', '| ours' if ours is not None else '| -', flush=True)
assert ref is not None or ours is not None, 'both pipelines failed'

curly = test['text'].str.contains('[“”‘’]').to_numpy()
em2 = (test['text'].str.count('—') >= 2).to_numpy()
claude_glm = np.array([l.startswith(('claude', 'glm')) for l in LABELS])
gemini = np.array([l.startswith('gemini') for l in LABELS])
before = L.argmax(1)
L[np.ix_(curly, claude_glm)] -= PUNCT_PEN
L[np.ix_(em2, gemini)] -= PUNCT_PEN
print('punctuation rules changed', int((L.argmax(1) != before).sum()), 'of', len(L), flush=True)

P = np.exp(L - L.max(1, keepdims=True))
P /= P.sum(1, keepdims=True)
if BALANCE_ALPHA > 0 and len(P) >= 2:
    target = (1 - BALANCE_ALPHA) * P.sum(0) + BALANCE_ALPHA * np.full(K, len(P) / K)
    for _ in range(50):
        P *= (target / (P.sum(0) + 1e-12))[None, :]
        P /= P.sum(1, keepdims=True) + 1e-12
pred = P.argmax(1)
if ref is not None and ref['DC_TE'].size:
    cidx = np.array([i for i, l in enumerate(LABELS) if l.startswith('claude')])
    isc = np.isin(pred, cidx)
    s = np.log(np.clip(P[:, cidx], 1e-12, 1)) + CLAUDE_GATE_LAM * ref['DC_TE']
    if ref['LC_TE'].size:
        s = s + CLAUDE_LORA_LAM * ref['LC_TE']
    new = cidx[s.argmax(1)]
    print('claude gate changed', int((new[isc] != pred[isc]).sum()), 'of', int(isc.sum()), 'Claude predictions', flush=True)
    pred[isc] = new[isc]
sub = pd.DataFrame({'id': ids, 'model': LABELS[pred]})
assert sub.id.is_unique and len(sub) == len(test) and sub.model.isin(LABELS).all()
sub.to_parquet('/kaggle/working/submission.parquet', index=False)
print(sub.model.value_counts().to_string())
'''


def main():
    nb = json.loads(REF_NB.read_text())
    ref_code = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
    ours = OURS.read_text()
    old = "np.savez_compressed(OUT / 'test_logp.npz', labels=LABELS, ids=test_ids, clusters=test_clusters, **COMP)"
    assert old in ours
    ours = ours.replace(old, old[:-1] + ', logP=logP)')
    for src in (ref_code, ours):
        assert '%%writefile' not in src
    strip = lambda s: '\n'.join('# ----' + l[4:] if l.startswith('# %%') else l for l in s.splitlines())
    parts = [HEADER, '# %%\n%%writefile /kaggle/temp/ref.py\n' + strip(ref_code) + REF_SAVE,
             '# %%\n%%writefile /kaggle/temp/ours.py\n' + strip(ours), RUN, COMBINE]
    DST.parent.mkdir(parents=True, exist_ok=True)
    DST.write_text('\n\n'.join(p.strip('\n') + '\n' for p in parts))
    print('wrote', DST, len(DST.read_text().splitlines()), 'lines')


if __name__ == '__main__':
    main()
