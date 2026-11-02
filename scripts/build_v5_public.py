"""Build a new version of the public notebook qasminumber/name-that-llm-v5 from the 0.639 public stack.

Base: our private fork of romantamrazov's "Who am I?" (kaggle/ntl-pub-whoami, LB 0.639), which is kirilltym's 0.639
notebook restructured with a fusion config cell. This builder
  * replaces the intro with a credited V5 intro and a leaderboard log,
  * sets the fusion constants of the config cell (one small tweak per version),
  * makes the optional Claude gate fail-safe (a gate error keeps the fused predictions instead of the 0.620 anchor),
  * writes gate-consistent probabilities, so the UltraBERT re-rank starts from the gated predictions.

With --base lightning (from version 11) the base is instead our path-fixed fork of lightningv08's notebook
(kaggle/ntl-pub-lightning-q27b, LB 0.641: the 0.639 recipe + a full-text Qwen3.8-27B classifier at 5% on every row);
the builder prepends the credited intro and sets the Qwen share (--qwen-share).

With --base lightning662 (from version 15) the base is lightningv08's 0.662 notebook (V31 + ATLAS 20% + Qwen3.8-27B at
7.5%), forked by scripts/fork_public.py with a run-time input path map, an input check cell and the Qwen share.

Usage: python scripts/build_v5_public.py --version 7 --claude-gate --note "Claude gate on"
       python scripts/build_v5_public.py --version 11 --base lightning --qwen-share 0.10 --note "Qwen3.8-27B share 0.10"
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

LIGHTNING = ROOT / 'kaggle/ntl-pub-lightning-q27b'

INTRO_LIGHTNING = """# Name That LLM v5 (version {version}): the 0.641 recipe, tuning the full-text Qwen3.8-27B share

Versions 1-6 of this notebook were our own pipeline (frozen LLM heads, LoRA fine-tunes, distinct-author decoding;
public LB 0.475 -> 0.519). Versions 7-10 ran the 0.639 public stack with one fusion change each (log below).
From version 11 the notebook is [Vladislav Lavrentev's (lightningv08) notebook](https://www.kaggle.com/code/lightningv08/0-637-lora-llama-qwen3-8-27b),
which adds an independently trained full-text Qwen3.8-27B classifier (NF4, LoRA on the last eight layers) on every
test row to the 0.639 recipe. In our private fork it scored **0.641**. Changes here: the input paths (this older
notebook gets Kaggle's `/kaggle/input/<slug>` mount layout), a check that every input is present, and the Qwen share.

**This version:** {note}

### Credits (please upvote the originals)
* [lightningv08, *LoRA + Llama + Qwen3.8-27B*](https://www.kaggle.com/code/lightningv08/0-637-lora-llama-qwen3-8-27b): this notebook,
  the full-text Qwen3.8-27B classifier and its inference assets.
* [Nishant Dahal, *Two-stage LoRA, part two*](https://www.kaggle.com/code/nishantdahal/two-stage-lora-part-two) (0.620) and
  [fleongg, *NTL Part Two Complement*](https://www.kaggle.com/code/fleongg/ntl-part-two-complement) (0.636): the reference ensemble.
* [Joseph Adamski, *Teach the Model + 10% ATLAS*](https://www.kaggle.com/code/josephadamski91/teach-the-model-10-atlas): ATLAS.
* [Kirill Tymchishin, *0.639 Teach More, Keep the Signature*](https://www.kaggle.com/code/kirilltym/0-639-teach-more-keep-the-signature):
  the synthetic4404 spectral readout heads.
* The model, adapter and passage datasets attached as inputs, by their authors.

### Fusion
```
P = 0.85 * part-two main + 0.15 * complementary stack
P = 0.90 * P + 0.10 * ATLAS                    on rows whose top-2 margin < 0.30
P = 0.90 * P + 0.10 * spectral readouts
P = (1 - QWEN_SHARE) * P + QWEN_SHARE * full-text Qwen3.8-27B      on every row
P = Sinkhorn(P)  ->  argmax
```

### Leaderboard log
| Setting | Public LB |
|---|---|
{log}

---
"""

LOG_LIGHTNING = LOG + [
    ('v7: 0.639 stack + Claude gate alone', '0.628'),
    ('v8: 0.639 stack, comp 0.20', '0.634'),
    ('v9: 0.639 stack, ATLAS margin 0.40', '0.639'),
    ('v10: 0.639 stack, ATLAS weight 0.15', '0.637'),
    ('lightningv08 recipe, Qwen3.8-27B share 0.05 (private fork)', '0.641'),
]

INPUT_CHECK = """# v5: every fixed input must exist (with its recorded size) in this kernel's mount layout. Runs in the 3-row
# preview too, so a path problem fails the commit instead of the hidden scoring run.
_paths = [(c['path'], c.get('expected_bytes')) for c in REQUIRED_INPUT_CHECKS]
_paths += [(p, None) for v in PATHS.values() for p in (v if isinstance(v, list) else [v]) if p.startswith('/kaggle/input/')]
_missing = [p for p, size in _paths if not Path(p).exists() or (size is not None and Path(p).stat().st_size != size)]
print(f'{len(_paths) - len(_missing)} of {len(_paths)} fixed inputs present', flush=True)
assert not _missing, 'missing or resized inputs:\\n' + '\\n'.join(_missing)
"""

SHARE_CHECK ="if share != .05 or fraction != 1.0 or recipe.get('helper_probability_share') != .10:raise ValueError('Expected all-row Qwen5% and Kirill helper10%')"


def build_lightning(a):
    nb = json.load(open(LIGHTNING / 'ntl-pub-lightning-q27b.ipynb'))
    cells = nb['cells']
    src = lambda i: ''.join(cells[i]['source'])
    put = lambda i, s: cells[i].__setitem__('source', s.splitlines(keepends=True))

    r = src(4)
    assert r.count("'qwen_probability_share': 0.05,") == 1
    put(4, r.replace("'qwen_probability_share': 0.05,", f"'qwen_probability_share': {a.qwen_share},"))
    w = src(65)
    assert w.count(SHARE_CHECK) == 1
    put(65, w.replace(SHARE_CHECK, SHARE_CHECK.replace('share != .05', f'share != {a.qwen_share}')))

    # V5 is an older kernel: Kaggle mounts its datasets and notebook outputs at /kaggle/input/<slug>
    # (seen in the v2-v6 logs), not at /kaggle/input/datasets/<owner>/<slug> like a new kernel
    n = 0
    for cell in cells:
        s, k = re.subn(r'/kaggle/input/(?:datasets|notebooks)/[^/\'"\s]+/', '/kaggle/input/', ''.join(cell['source']))
        cell['source'] = s.splitlines(keepends=True)
        n += k
    assert n > 100, n
    check = copy.deepcopy(cells[4])
    check.pop('id', None)
    check['source'] = INPUT_CHECK.splitlines(keepends=True)
    cells.insert(5, check)

    log = LOG_LIGHTNING + [tuple(r.split('|')) for r in a.log] + [(f'**This version:** {a.note}', 'pending')]
    intro = copy.deepcopy(cells[0])
    intro['source'] = INTRO_LIGHTNING.format(version=a.version, note=a.note, log='\n'.join(f'| {s} | {lb} |' for s, lb in log)).splitlines(keepends=True)
    intro.pop('id', None)
    cells.insert(0, intro)

    nb['metadata'].get('kaggle', {})['title'] = 'Name That LLM v5'
    for cell in cells:
        if cell['cell_type'] == 'code':
            cell['outputs'], cell['execution_count'] = [], None
    json.dump(nb, open(OUT / 'name-that-llm-v5.ipynb', 'w'), indent=1, ensure_ascii=False)

    meta = json.load(open(LIGHTNING / 'kernel-metadata.json'))
    meta.update(id='qasminumber/name-that-llm-v5', title='Name That LLM v5', code_file='name-that-llm-v5.ipynb', is_private=False)
    json.dump(meta, open(OUT / 'kernel-metadata.json', 'w'), indent=2)
    print(f'v{a.version}: lightning base, Qwen share {a.qwen_share}')

LIGHTNING662 = ROOT / 'external/public_nb/2026-10-30/0-662-qwen3-8-27b-lora-weighted-ensemble'

INTRO_662 = """# Name That LLM v5 (version {version}): the 0.662 public recipe, tuning the full-text Qwen3.8-27B share

Versions 1-6 of this notebook were our own pipeline (public LB 0.475 -> 0.519). Versions 7-14 ran the 0.639 and 0.641
public stacks with one fusion change each (log below). From version 15 the notebook is
[Vladislav Lavrentev's (lightningv08) *0.662 | Qwen3.8-27B LoRA + Weighted Ensemble*](https://www.kaggle.com/code/lightningv08/0-662-qwen3-8-27b-lora-weighted-ensemble):
mercurydust's V31 ensemble with ATLAS at 20%, plus lightningv08's own full-text Qwen3.8-27B classifier on every row.
Our changes: a first cell that finds where Kaggle mounted each input in this session (inputs appear at
`/kaggle/input/datasets/<owner>/<slug>` in some sessions and at `/kaggle/input/<slug>` in others) and rewrites the
hardcoded paths to match, a cell that checks every input path exists (so a path problem fails the commit run, not the
hidden scoring run), and the Qwen share.

**This version:** {note}

### Credits (please upvote the originals)
* [lightningv08, *0.662 Qwen3.8-27B LoRA + Weighted Ensemble*](https://www.kaggle.com/code/lightningv08/0-662-qwen3-8-27b-lora-weighted-ensemble): this notebook and the Qwen3.8-27B classifier.
* [mercurydust, *Name That LLM-Submission*](https://www.kaggle.com/code/mercurydust/name-that-llm-submission) (V31, 0.660): external rows, family gates, soft balancing, hierarchical typography.
* [Omer Faruk Merey, *0.663 V31 + ATLAS 20%*](https://www.kaggle.com/code/omerfarukmerey/0-663-0-660-v31-atlas-20): ATLAS at 20%.
* [Roman Tamrazov, *Who am I?*](https://www.kaggle.com/code/romantamrazov/name-that-llm-who-am-i) (0.654) and
  [Dhruv Tibarewal, *nlm-v27*](https://www.kaggle.com/code/dhruvtibarewal/nlm-v27) (0.651): the parent ensemble and typography.
* [Joseph Adamski](https://www.kaggle.com/code/josephadamski91/teach-the-model-10-atlas): ATLAS. Kirill Tymchishin, Nishant Dahal, fleongg,
  Lucas Boesen, pjmathematician and the authors of every attached model and dataset.

### Fusion
```
P = 0.85 * core + 0.15 * complementary stack (family gates)
P = 0.80 * P + 0.20 * ATLAS                          on low-margin rows
P = (1 - QWEN_SHARE) * P + QWEN_SHARE * full-text Qwen3.8-27B     on every row
adaptive balancing (0.45)  ->  hierarchical typography  ->  argmax
```

### Leaderboard log
One public score is noisy: identical code has scored up to 0.009 apart (alexchilton's table), so steps of 0.001-0.002 are not evidence.

| Setting | Public LB |
|---|---|
{log}

---
"""

LOG_662 = LOG_LIGHTNING + [
    ('v12/v14: lightningv08 0.641 recipe, Qwen3.8-27B share 0.10', '0.642'),
    ('v13: lightningv08 0.641 recipe, Qwen3.8-27B share 0.20', '0.640'),
    ('lightningv08 0.662 recipe as published (Qwen3.8-27B share 0.075)', '0.662'),
]


def build_lightning662(a):
    import subprocess, sys, tempfile
    log = LOG_662 + [tuple(r.split('|')) for r in a.log] + [(f'**This version:** {a.note}', 'pending')]
    intro = Path(tempfile.mkstemp(suffix='.md')[1])
    intro.write_text(INTRO_662.format(version=a.version, note=a.note, log='\n'.join(f'| {s} | {lb} |' for s, lb in log)))
    subprocess.run([sys.executable, str(ROOT / 'scripts/fork_public.py'), str(LIGHTNING662), str(OUT),
                    '--id', 'qasminumber/name-that-llm-v5', '--title', 'Name That LLM v5', '--public',
                    '--layout', 'new', '--path-map', '--check-inputs', '--intro', str(intro),
                    '--sub', f"'gsq_share': 0.075=>'gsq_share': {a.qwen_share}",
                    '--sub', f"assert config['gsq_share'] == 0.075=>assert config['gsq_share'] == {a.qwen_share}"], check=True)
    print(f'v{a.version}: lightning 0.662 base, Qwen share {a.qwen_share}')


ONESWAP664 = ROOT / 'external/public_nb/2026-11-02/ntl-one-swap'

INTRO_664 = """# Name That LLM v5 (version {version}): the two public 0.664 changes, together

Versions 1-6 of this notebook were our own pipeline (public LB 0.475 -> 0.519), and versions 7-15 ran the 0.639-0.662
public stacks with one fusion change each (log below). From version 16 the notebook is
[bgunshui's *NTL One Swap*](https://www.kaggle.com/code/bgunshui/ntl-one-swap) (0.664) with the two settings of
[Shiner's (judith007) *0.664 Hyperparameter Tuned | Who are U?*](https://www.kaggle.com/code/judith007/0-664-hyperparameter-tuned-who-are-u) (0.664) added.
The two notebooks change different parts of the same pipeline (alexchilton's all-public 0.662-0.663 code), so they combine cleanly:

| Change | From | Where |
|---|---|---|
| 4-view SVC trained on [crtproduction's Open Pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool) (198k passages, train-prompt answers removed) instead of `nlm_pool_v5` (120k) | One Swap | setup cell |
| `--svc_w {svc_w}` (was 1.5): the SVC's decision values are flat, so at 1.5 it barely counts | One Swap | run command |
| Typography evidence coefficient {evidence} (was 1.5) | judith007 | `infer.py` |
| `--sinkhorn {sinkhorn}` (was 0.45): stronger balancing of the predicted class counts | judith007 | run command |

Every input is public and every path is found by glob, so it runs under either Kaggle mount layout. A commit takes about
10 GPU minutes (it writes a placeholder on the 3 visible test rows); a submission runs the full pipeline on the hidden test.

**This version:** {note}

### Fusion
```
core = fold-averaged LoRA24 heads (Qwen3-8B/14B-Base, Qwen2.5-7B, Llama-3.1-8B) + n-gram TF-IDF + 4-view SVC (x {svc_w})
P = 0.85 * core + 0.15 * complementary stack (family gates)
P = 0.80 * P + 0.20 * ATLAS                                    on low-margin rows
soft Sinkhorn {sinkhorn} towards 0.65 predicted + 0.35 train prior  ->  hierarchical typography (x {evidence})  ->  argmax
```

### Leaderboard log
One public score is noisy: identical code has scored up to 0.009 apart (alexchilton's table), so steps of 0.001-0.003 are
not evidence. bgunshui's *Apex E* runs these four changes plus a sibling-style residual; alexchilton measured it at 0.663.

| Setting | Public LB |
|---|---|
{log}

### Credits (please upvote the originals)
* [bgunshui, *NTL One Swap*](https://www.kaggle.com/code/bgunshui/ntl-one-swap): the Open Pool SVC and `svc_w`.
* [Shiner (judith007), *0.664 Hyperparameter Tuned*](https://www.kaggle.com/code/judith007/0-664-hyperparameter-tuned-who-are-u): the evidence and Sinkhorn settings.
* [crtproduction, *Name That LLM Open Pool*](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool) (CC BY-SA 4.0).
* [alex chilton, *0.663 All Public + What Failed*](https://www.kaggle.com/code/alexchilton/name-that-llm-0-663-all-public-what-failed): the all-public base, the public Llama-3.1-8B upload and the fast commit path.
* [Omer Faruk Merey, *0.663 V31 + ATLAS 20%*](https://www.kaggle.com/code/omerfarukmerey/0-663-0-660-v31-atlas-20), [mercurydust, *V31*](https://www.kaggle.com/code/mercurydust/name-that-llm-submission) (0.660),
  [Roman Tamrazov, *Who am I?*](https://www.kaggle.com/code/romantamrazov/name-that-llm-who-am-i) (0.654) and [Dhruv Tibarewal, *nlm-v27*](https://www.kaggle.com/code/dhruvtibarewal/nlm-v27) (0.651).
* [Joseph Adamski](https://www.kaggle.com/code/josephadamski91/teach-the-model-10-atlas) (ATLAS), avazaku, lightningv08, Kirill Tymchishin, fleongg, Nishant Dahal, prvsiyan,
  Lucas Boesen, vnton37nguyn, sangam21, pjmathematician and the authors of every attached model and dataset. All trained weights remain theirs.
  Llama-3.1 adapters: *Built with Llama* (Llama 3.1 Community License).

---
"""

LOG_664 = LOG_662 + [
    ('v15: lightningv08 0.662 recipe, Qwen3.8-27B share 0.10', '0.657'),
    ('lightningv08 0.662 as published (Qwen3.8-27B share 0.075)', '0.659'),
    ('alexchilton 0.662 all-public as published, ATLAS 20% or 30%', '0.662 / 0.662'),
]


def build_oneswap664(a):
    import subprocess, sys, tempfile
    log = LOG_664 + [tuple(r.split('|')) for r in a.log] + [(f'**This version:** {a.note}', 'pending')]
    intro = Path(tempfile.mkstemp(suffix='.md')[1])
    intro.write_text(INTRO_664.format(version=a.version, note=a.note, svc_w=a.svc_w, evidence=a.evidence, sinkhorn=a.sinkhorn,
                                      log='\n'.join(f'| {s} | {lb} |' for s, lb in log)))
    subprocess.run([sys.executable, str(ROOT / 'scripts/fork_public.py'), str(ONESWAP664), str(OUT),
                    '--id', 'qasminumber/name-that-llm-v5', '--title', 'Name That LLM v5', '--public',
                    '--intro', str(intro), '--replace-intro',
                    '--sub', f"'--svc_w', '12'=>'--svc_w', '{a.svc_w:g}'",
                    '--sub', f"_evidence = np.clip(1.5 * _evidence=>_evidence = np.clip({a.evidence:g} * _evidence",
                    '--sub', f"'--sinkhorn', '0.45'=>'--sinkhorn', '{a.sinkhorn:.2f}'"], check=True)
    print(f'v{a.version}: One Swap 0.664 base, svc_w {a.svc_w:g}, evidence {a.evidence:g}, sinkhorn {a.sinkhorn:.2f}')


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
    ap.add_argument('--base', choices=['whoami', 'lightning', 'lightning662', 'oneswap664'], default='whoami')
    ap.add_argument('--qwen-share', type=float, default=0.05)
    ap.add_argument('--svc-w', type=float, default=12, help='oneswap664: SVC weight (One Swap 12)')
    ap.add_argument('--evidence', type=float, default=1.2, help='oneswap664: typography evidence coefficient (recipe 1.5, judith007 1.2)')
    ap.add_argument('--sinkhorn', type=float, default=0.60, help='oneswap664: Sinkhorn strength (recipe 0.45, judith007 0.60)')
    a = ap.parse_args()
    if a.base == 'oneswap664':
        return build_oneswap664(a)
    if a.base == 'lightning':
        return build_lightning(a)
    if a.base == 'lightning662':
        return build_lightning662(a)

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
