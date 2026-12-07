# Name That LLM

Work for the Kaggle competition [Name That LLM](https://www.kaggle.com/competitions/name-that-llm): identify which of 18 LLMs wrote each passage. Strategy, findings and the experiment log are in [`docs/plan.md`](docs/plan.md).

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
scripts/get_data.sh          # downloads competition data into data/ (needs Kaggle credentials)
```

Kaggle  credentials come from `~/.kaggle/` locally, or from the `KAGGLE_USERNAME` + `KAGGLE_KEY` (or `KAGGLE_API_TOKEN`) environment variables in a cloud session. Competition data is never committed: the rules forbid redistributing it.

## Layout

| Path | Contents |
|---|---|
| `about competition/` | Archived competition pages and discussion threads (captured 2026-10-15) |
| `notebooks/` | Archived public notebooks as Markdown, with code and text outputs |
| `docs/plan.md` | Strategy, data insights, experiment log |
| `src/` | Shared code: data loading, folds, features, metrics |
| `experiments/` | One folder per local experiment |
| `kaggle/<kernel>/` | Kaggle notebooks with `kernel-metadata.json`, pushed with `kaggle kernels push -p kaggle/<kernel>` |
| `data/`, `external/` | Competition data and external weights (git-ignored) |

## Kaggle loop

```bash
.venv/bin/kaggle kernels push -p kaggle/name-that-llm-v1 --accelerator NvidiaTeslaT4
.venv/bin/kaggle kernels status qasminumber/name-that-llm-v1
.venv/bin/kaggle kernels output qasminumber/name-that-llm-v1 -p external/runs/v1
.venv/bin/kaggle competitions submit name-that-llm -k qasminumber/name-that-llm-v1 -v <version> -f submission.parquet -m "<message>"
```
