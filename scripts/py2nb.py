"""Convert a `# %%` cell-marked Python script into a Jupyter notebook.

Usage: python scripts/py2nb.py kaggle/<kernel>/main.py kaggle/<kernel>/<kernel>.ipynb
"""
import json
import sys


def cells_from_script(source):
    cells, kind, lines = [], None, []

    def flush():
        body = '\n'.join(lines).strip('\n')
        if kind and body:
            if kind == 'markdown':
                body = '\n'.join(line[2:] if line.startswith('# ') else line.lstrip('#') for line in body.splitlines())
            cell = {'cell_type': kind, 'id': f'cell-{len(cells)}', 'metadata': {},
                    'source': body.splitlines(keepends=True)}
            if kind == 'code':
                cell.update(execution_count=None, outputs=[])
            cells.append(cell)

    for line in source.splitlines():
        if line.startswith('# %%'):
            flush()
            kind, lines = ('markdown' if '[markdown]' in line else 'code'), []
        else:
            lines.append(line)
    flush()
    return cells


def main(src, dst):
    with open(src) as f:
        cells = cells_from_script(f.read())
    notebook = {
        'cells': cells,
        'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                     'language_info': {'name': 'python'}},
        'nbformat': 4, 'nbformat_minor': 5,
    }
    with open(dst, 'w') as f:
        json.dump(notebook, f, indent=1, ensure_ascii=False)
    print(f'{dst}: {len(cells)} cells')


if __name__ == '__main__':
    main(*sys.argv[1:3])
