"""Fork a pulled public notebook into a kernel of ours, with exact text substitutions and optional input-path retargeting.

  python scripts/fork_public.py SRC_DIR OUT_DIR --id qasminumber/slug --title "..." \
      [--sub "old=>new"]... [--layout new|old] [--check-inputs] [--path-map] [--intro intro.md [--replace-intro]] [--public]

--sub      replaces text that must occur exactly once in the code cells.
--layout   rewrites hardcoded /kaggle/input paths of the attached datasets and notebooks to one mount layout:
           new = /kaggle/input/datasets/<owner>/<slug> (new kernels), old = /kaggle/input/<slug> (older kernels such as V5).
--check-inputs inserts a first code cell that asserts every literal /kaggle/input path in the notebook exists, so a path
           problem fails the cheap commit run instead of the hidden scoring run.
--path-map (with --layout new) inserts, before that, a cell that finds where each input is mounted in this session and
           rewrites every later cell's source through an IPython input transformer: the mount layout varies per session.
"""
import argparse
import copy
import json
import re
from pathlib import Path

CHECK = """# fork: every literal input path this notebook uses must exist in this kernel's mount layout. Runs in the commit
# (preview) run too, so a path problem fails here instead of in the hidden scoring run.
from pathlib import Path as _P
_paths = {paths!r}
_missing = [p for p in _paths if not _P(p).exists()]
print(f'{{len(_paths) - len(_missing)}} of {{len(_paths)}} input paths present', flush=True)
assert not _missing, 'missing inputs:\\n' + '\\n'.join(_missing)
"""


PATH_MAP = """# fork: Kaggle mounts inputs at /kaggle/input/datasets/<owner>/<slug> in some sessions and at /kaggle/input/<slug> in
# others (seen on 2026-10-30 for two kernels pushed a minute apart). The paths below are written in the first layout;
# this cell finds where each input really is and rewrites every later cell's source before it runs.
import os as _os, re as _re
_PATH_MAP = {{}}
for _kind, _ref in {sources!r}:
    _owner, _slug = _ref.split('/')[:2]
    _canon = f'/kaggle/input/{{_kind}}/{{_owner}}/{{_slug}}'
    _real = next((p for p in (_canon, f'/kaggle/input/{{_slug}}') if _os.path.exists(p)), _canon)
    if _real != _canon:
        _PATH_MAP[_canon] = _real
_real = next((p for p in ('/kaggle/input/competitions/name-that-llm', '/kaggle/input/name-that-llm') if _os.path.exists(p + '/test.csv')), None)
if _real and _real != '/kaggle/input/competitions/name-that-llm':
    _PATH_MAP['/kaggle/input/competitions/name-that-llm'] = _real
print(f'{{len(_PATH_MAP)}} input prefixes remapped', _PATH_MAP, flush=True)
if _PATH_MAP:
    _PATH_RX = _re.compile('|'.join(_re.escape(k) + r'(?=[/\\'"\\s]|$)' for k in sorted(_PATH_MAP, key=len, reverse=True)), _re.M)
    def _fix_input_paths(lines):
        return _PATH_RX.sub(lambda m: _PATH_MAP[m.group(0)], ''.join(lines)).splitlines(keepends=True)
    get_ipython().input_transformers_cleanup.append(_fix_input_paths)
"""


def retarget(src, layout, sources):
    if layout == 'old':
        return re.subn(r'/kaggle/input/(?:datasets|notebooks)/[^/\'"\s]+/', '/kaggle/input/', src)
    n = 0
    for kind, ref in sources:
        owner, slug = ref.split('/')[:2]
        src, k = re.subn(rf'/kaggle/input/{re.escape(slug)}(?=[/\'"\s]|$)', f'/kaggle/input/{kind}/{owner}/{slug}', src)
        n += k
    return src, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src'); ap.add_argument('out')
    ap.add_argument('--id', required=True); ap.add_argument('--title', required=True)
    ap.add_argument('--sub', action='append', default=[])
    ap.add_argument('--layout', choices=['new', 'old'])
    ap.add_argument('--check-inputs', action='store_true')
    ap.add_argument('--path-map', action='store_true', help='with --layout new: remap input paths at run time to the session\'s mount layout')
    ap.add_argument('--intro', help='markdown file prepended as the first cell')
    ap.add_argument('--replace-intro', action='store_true', help='with --intro: replace the first (markdown) cell instead of prepending')
    ap.add_argument('--public', action='store_true')
    a = ap.parse_args()

    src, out = Path(a.src), Path(a.out)
    nb = json.load(open(next(src.glob('*.ipynb'))))
    meta = json.load(open(src / 'kernel-metadata.json'))
    cells = nb['cells']
    code = [c for c in cells if c['cell_type'] == 'code']
    text = lambda c: ''.join(c['source'])

    for s in a.sub:
        old, new = s.split('=>')
        hits = [c for c in code if old in text(c)]
        assert len(hits) == 1 and text(hits[0]).count(old) == 1, f'{old!r} occurs {sum(text(c).count(old) for c in code)} times'
        hits[0]['source'] = text(hits[0]).replace(old, new).splitlines(keepends=True)

    if a.layout:
        sources = [('datasets', r) for r in meta.get('dataset_sources', []) if r] + [('notebooks', r) for r in meta.get('kernel_sources', []) if r]
        total = 0
        for c in code:
            s, n = retarget(text(c), a.layout, sources)
            c['source'], total = s.splitlines(keepends=True), total + n
        print(f'{total} input paths rewritten to the {a.layout} layout')

    if a.check_inputs:
        paths = sorted({p for c in code for p in re.findall(r'[\'"](/kaggle/input/[^\'"]*)[\'"]', text(c)) if not re.search(r'[{}*?]', p)})
        check = copy.deepcopy(code[0]); check.pop('id', None)
        check['source'] = CHECK.format(paths=paths).splitlines(keepends=True)
        cells.insert(cells.index(code[0]), check)
        print(f'input check over {len(paths)} literal paths')

    if a.path_map:
        assert a.layout == 'new', '--path-map rewrites from the new layout'
        pm = copy.deepcopy(code[0]); pm.pop('id', None)
        pm['source'] = PATH_MAP.format(sources=sources).splitlines(keepends=True)
        first = next(i for i, c in enumerate(cells) if c['cell_type'] == 'code')
        cells.insert(first, pm)
        print('runtime input path map cell added')

    if a.intro:
        intro = {'cell_type': 'markdown', 'metadata': {}, 'source': Path(a.intro).read_text().splitlines(keepends=True)}
        if a.replace_intro:
            assert cells[0]['cell_type'] == 'markdown', 'no markdown intro to replace'
            print('replacing intro:', text(cells[0]).splitlines()[0])
            cells[0] = intro
        else:
            cells.insert(0, intro)

    for c in cells:
        if c['cell_type'] == 'code':
            c['outputs'], c['execution_count'] = [], None
    slug = a.id.split('/')[1]
    nb['metadata'].get('kaggle', {})['title'] = a.title
    out.mkdir(parents=True, exist_ok=True)
    json.dump(nb, open(out / f'{slug}.ipynb', 'w'), indent=1, ensure_ascii=False)
    meta.pop('id_no', None)
    meta.update(id=a.id, title=a.title, code_file=f'{slug}.ipynb', is_private=not a.public)
    json.dump(meta, open(out / 'kernel-metadata.json', 'w'), indent=2)
    print(f'{a.id}: {len(cells)} cells -> {out}')


if __name__ == '__main__':
    main()
