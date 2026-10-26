"""Build a new version of the public notebook qasminumber/name-that-llm-v5 from the 0.639 public stack.

Base: our private fork of romantamrazov's "Who am I?" (kaggle/ntl-pub-whoami, LB 0.639), which is kirilltym's 0.639
notebook restructured with a fusion config cell. This builder
  * replaces the intro with a credited V5 intro and a leaderboard log,
  * sets the fusion constants of the config cell (one small tweak per version),
  * makes the optional Claude gate fail-safe (a gate error keeps the fused predictions instead of the 0.620 anchor),
  * writes gate-consistent probabilities, so the UltraBERT re-rank starts from the gated predictions.

Usage: python scripts/build_v5_public.py --version 7 --claude-gate --note "Claude gate on"
"""
import argparse
import copy
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'kaggle/ntl-pub-whoami'
OUT = ROOT / 'kaggle/name-that-llm-v5'

DEFAULTS = dict(mix_comp=0.15, atlas_w=0.10, atlas_margin=0.30, helper_w=0.10, claude_gate=False)

INTRO = """# Name That LLM v5 (version {version}): the 0.639 public stack + small fusion tweaks

Versions 1-6 of this notebook were our own pipeline (frozen LLM heads, LoRA fine-tunes, distinct-author decoding;
public LB 0.475 -> 0.519). They are still in the version history. From version 7 on, the notebook runs the
strongest public pipeline, unchanged except for the final fusion settings, and logs what each small change scores.

**This version:** {note}

### Credits (please upvote the originals)
* [Nishant Dahal, *Two-stage LoRA, part two*](https://www.kaggle.com/code/nishantdahal/two-stage-lora-part-two) (0.620):
  n-gram SVC on a 76k public passage pool, Qwen3-14B and Qwen2.5-14B two-stage LoRAs, DeBERTa-v3-large, centred twin, Sinkhorn.
* [fleongg, *NTL Part Two Complement*](https://www.kaggle.com/code/fleongg/ntl-part-two-complement) (0.636): the complementary
  stack (stylegram SVC, LightGBM, frozen-LLM twins, encoders, LoRA heads, token attention, UltraBERT) and the ATLAS fusion.
* [Joseph Adamski, *Teach the Model + 10% ATLAS*](https://www.kaggle.com/code/josephadamski91/teach-the-model-10-atlas): the ATLAS source-likelihood model.
* [Kirill Tymchishin, *0.639 Teach More, Keep the Signature*](https://www.kaggle.com/code/kirilltym/0-639-teach-more-keep-the-signature):
  the synthetic4404 spectral readout heads ([dataset](https://www.kaggle.com/datasets/kirilltym/ntl-spectral-style-heads-paired-4404)).
* [Roman Tamrazov, *Who am I?*](https://www.kaggle.com/code/romantamrazov/name-that-llm-who-am-i): this restructured, fail-safe layout
  and the five-fold UltraBERT consensus re-rank ([UltraBERT checkpoints](https://www.kaggle.com/datasets/pjmathematician/ultrabert-380m-ntl) by pjmathematician).
* The model, adapter and passage datasets attached as inputs, by their authors (Lucas Boesen, Zbigniew Kirchner, Dhruv Tibarewal,
  Travis Nguyen, fleongg, prvsiyan and others).

### Fusion
```
P = MIX_MAIN * softmax(part-two main) + MIX_COMP * softmax(complementary stack)
P = (1 - ATLAS_W) * P + ATLAS_W * ATLAS        on rows whose top-2 margin < ATLAS_MARGIN
P = (1 - HELPER_W) * P + HELPER_W * readouts
P = Sinkhorn(P)  ->  argmax  ->  optional Claude gate  ->  UltraBERT consensus re-rank of uncertain rows
```

### Leaderboard log
| Fusion settings | Public LB |
|---|---|
{log}

Our change to the code: the optional Claude gate is wrapped so that a failure keeps the fused predictions (before, any
error there dropped the whole submission back to the part-two anchor), and the probabilities saved for the re-rank
agree with the gated predictions.
"""

LOG = [
    ('Defaults: main 0.85 / comp 0.15, ATLAS 0.10 at margin 0.30, readouts 0.10, no Claude gate', '0.639'),
    ('comp 0.25 or 0.35, ATLAS margin 0.40, Claude gate (three runs, other notebooks)', '0.620'),
]

GATE_OLD = """        _gpath = Path('/kaggle/working/comp_gates.npz')
        if CLAUDE_GATE and _gpath.exists():
            _g = np.load(_gpath, allow_pickle=False)
            if 'claude' in _g.files:
                _cidx = np.array([LABELS.index(l) for l in _g['claude_labels']])
                _s = np.log(np.clip(P[:, _cidx], 1e-12, 1)) + CLAUDE_GATE_LAM['style'] * _g['claude']
                if 'claude_lora' in _g.files:
                    _s = _s + CLAUDE_GATE_LAM['lora'] * _g['claude_lora']
                _isc = np.isin(pred, _cidx); _new = _cidx[_s.argmax(1)]
                print('claude gate changed', int((_new[_isc] != pred[_isc]).sum()), 'of', int(_isc.sum()), 'Claude predictions', flush=True)
                pred[_isc] = _new[_isc]
                STATUS['claude_gate'] = 'ok'
"""

GATE_NEW = """        _gpath = Path('/kaggle/working/comp_gates.npz')
        if CLAUDE_GATE and _gpath.exists():
            try:   # v5: a gate failure keeps the fused predictions (pred is only changed by the last statement)
                _g = np.load(_gpath, allow_pickle=False)
                if 'claude' in _g.files:
                    _cidx = np.array([LABELS.index(l) for l in _g['claude_labels']])
                    _s = np.log(np.clip(P[:, _cidx], 1e-12, 1)) + CLAUDE_GATE_LAM['style'] * _g['claude']
                    if 'claude_lora' in _g.files:
                        _s = _s + CLAUDE_GATE_LAM['lora'] * _g['claude_lora']
                    assert _s.shape == (len(P), len(_cidx)) and np.isfinite(_s).all(), _s.shape
                    _isc = np.isin(pred, _cidx); _new = _cidx[_s.argmax(1)]
                    print('claude gate changed', int((_new[_isc] != pred[_isc]).sum()), 'of', int(_isc.sum()), 'Claude predictions', flush=True)
                    STATUS['claude_gate'] = 'ok'
                    pred[_isc] = _new[_isc]
            except Exception as e:
                STATUS['claude_gate'] = f'FAILED, fused predictions kept: {e!r}'
                print('WARNING', STATUS['claude_gate'], flush=True)
"""

SAVE_OLD = """        np.savez_compressed('/kaggle/working/enhanced_probabilities.npz', ids=test.id.to_numpy(dtype=str), labels=np.asarray(LABELS),
                            main_raw=_main_raw, complement=_comp, before_atlas=_before_atlas, atlas=_atlas_prob, atlas_rows=_atlas_rows,
                            helper=_hp, before_balancing=_before_balancing, probabilities=P)
"""

SAVE_NEW = """        # v5: probabilities consistent with the (possibly Claude-gated) predictions: swap the old and new class on gated rows,
        # so the UltraBERT re-rank below starts from this submission instead of falling back to it
        _P_gate = P.copy()
        _r = np.flatnonzero(pred != P.argmax(1)); _o = P.argmax(1)[_r]
        _P_gate[_r, _o], _P_gate[_r, pred[_r]] = P[_r, pred[_r]], P[_r, _o]
        assert (_P_gate.argmax(1) == pred).all()
        np.savez_compressed('/kaggle/working/enhanced_probabilities.npz', ids=test.id.to_numpy(dtype=str), labels=np.asarray(LABELS),
                            main_raw=_main_raw, complement=_comp, before_atlas=_before_atlas, atlas=_atlas_prob, atlas_rows=_atlas_rows,
                            helper=_hp, before_balancing=_before_balancing, probabilities=_P_gate, probabilities_pre_gate=P)
"""


def set_const(src, pattern, value):
    new, n = re.subn(pattern, value, src, count=1, flags=re.M)
    assert n == 1, pattern
    return new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', type=int, required=True)
    ap.add_argument('--note', required=True)
    ap.add_argument('--mix-comp', type=float, default=DEFAULTS['mix_comp'])
    ap.add_argument('--atlas-w', type=float, default=DEFAULTS['atlas_w'])
    ap.add_argument('--atlas-margin', type=float, default=DEFAULTS['atlas_margin'])
    ap.add_argument('--helper-w', type=float, default=DEFAULTS['helper_w'])
    ap.add_argument('--claude-gate', action='store_true')
    ap.add_argument('--log', action='append', default=[], help='extra "settings|LB" rows for the leaderboard log')
    a = ap.parse_args()

    nb = json.load(open(BASE / 'ntl-pub-whoami.ipynb'))
    cells = nb['cells']
    src = lambda i: ''.join(cells[i]['source'])
    put = lambda i, s: cells[i].__setitem__('source', s.splitlines(keepends=True))

    log = LOG + [tuple(r.split('|')) for r in a.log] + [(f'**This version:** {a.note}', 'pending')]
    assert cells[0]['cell_type'] == 'markdown' and src(0).startswith('# Name That LLM | Who am I?')
    put(0, INTRO.format(version=a.version, note=a.note, log='\n'.join(f'| {s} | {lb} |' for s, lb in log)))

    c = src(1)
    c = c.replace('# ---- fusion (section C). Defaults = original notebook.', '# ---- fusion. The 0.639 defaults are main 0.85 / comp 0.15, ATLAS 0.10 at margin 0.30, helper 0.10, gate off.')
    c = set_const(c, r'^MIX_MAIN, MIX_COMP = [0-9.]+, [0-9.]+', f'MIX_MAIN, MIX_COMP = {1 - a.mix_comp:.2f}, {a.mix_comp:.2f}')
    c = set_const(c, r'^ATLAS_W, ATLAS_MARGIN = [0-9.]+, [0-9.]+', f'ATLAS_W, ATLAS_MARGIN = {a.atlas_w:.2f}, {a.atlas_margin:.2f}')
    c = set_const(c, r'^HELPER_W = [0-9.]+ ', f'HELPER_W = {a.helper_w:.2f} ')
    c = set_const(c, r'^CLAUDE_GATE = (True|False) ', f'CLAUDE_GATE = {a.claude_gate} ' + ('' if a.claude_gate else ' '))
    c = c.replace('# ---- experiments, all OFF by default (see "How to try for a higher score" at the end)', '# ---- experiments')
    put(1, c)

    f = src(14)
    assert f.count(GATE_OLD) == 1 and f.count(SAVE_OLD) == 1
    put(14, f.replace(GATE_OLD, GATE_NEW).replace(SAVE_OLD, SAVE_NEW))

    nb['metadata'].get('kaggle', {})['title'] = 'Name That LLM v5'
    for cell in cells:
        if cell['cell_type'] == 'code':
            cell['outputs'], cell['execution_count'] = [], None
    json.dump(nb, open(OUT / 'name-that-llm-v5.ipynb', 'w'), indent=1, ensure_ascii=False)

    meta = json.load(open(BASE / 'kernel-metadata.json'))
    meta.update(id='qasminumber/name-that-llm-v5', title='Name That LLM v5', code_file='name-that-llm-v5.ipynb', is_private=False)
    json.dump(meta, open(OUT / 'kernel-metadata.json', 'w'), indent=2)
    print(f'v{a.version}: comp {a.mix_comp} atlas {a.atlas_w}@{a.atlas_margin} helper {a.helper_w} gate {a.claude_gate}')


if __name__ == '__main__':
    main()
