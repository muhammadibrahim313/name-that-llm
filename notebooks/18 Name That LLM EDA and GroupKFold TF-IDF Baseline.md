# Name That LLM EDA and GroupKFold TF-IDF Baseline

Source: https://www.kaggle.com/code/yangkuangou/name-that-llm-eda-groupkfold-tf-idf-baseline

Public source download: https://www.kaggle.com/kernels/scriptcontent/358501546/download

Captured: 15 October 2026

Notebook Markdown, code cells, and saved textual outputs are reproduced below. Embedded plot/image outputs, where present, remain available on the original notebook page.

## Notebook content

# Name That LLM | EDA + GroupKFold TF-IDF Baseline

Can punctuation, phrasing and short character patterns identify a language model?
This notebook starts with the dataset's **prompt × model design**, explores style fingerprints,
and builds a reproducible, offline CPU baseline. All reported scores below are computed by this notebook.

**What you get:** compact EDA → a controlled random-vs-unseen-prompt validation comparison →
five-fold out-of-fold diagnostics → a validated `submission.parquet`.

The competition metric is **balanced accuracy**, the mean of the 18 per-model recalls.
Uniform guessing has expected balanced accuracy $1/18 \approx 0.0556$.
CV is a development estimate, not a leaderboard score. No external data, downloads or pretrained models are used.

```python
import os
# Set before importing numerical libraries; keep this CPU notebook modest.
for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
    os.environ[key] = "2"
import gc, hashlib, json, platform, re, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy, sklearn
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, recall_score, confusion_matrix
from threadpoolctl import threadpool_limits
from IPython.display import display, Markdown

START = time.perf_counter()
SEED = 2026
OUT = Path(os.environ.get("NTL_OUTPUT_DIR", "."))
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 115, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlepad": 14, "figure.facecolor": "white"})
COLORS = {"Anthropic": "#b56742", "Google": "#4c82c3", "OpenAI": "#32917b",
          "ZAI": "#9b72b0", "Moonshot AI": "#c79732", "Qwen": "#cd697c"}
def provider(model):
    for prefix, lab in [("claude", "Anthropic"), ("gemini", "Google"), ("gpt", "OpenAI"),
                        ("glm", "ZAI"), ("kimi", "Moonshot AI"), ("qwen", "Qwen")]:
        if model.startswith(prefix): return lab
    raise ValueError(model)
print({"python": platform.python_version(), "sklearn": sklearn.__version__,
       "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__})
```

```text
{'python': '3.13.15', 'sklearn': '1.6.1', 'numpy': '2.1.3', 'pandas': '2.3.3', 'scipy': '1.16.3'}
```

## 1. Read the data and check the experimental design

The Kaggle competition directory is preferred; locally the same notebook accepts `data/`
(or the `NTL_DATA_DIR` environment variable). Interactive test rows are examples only;
the hidden scoring rerun replaces them with a much larger test set.

```python
candidates = [Path("/kaggle/input/competitions/name-that-llm")]
if os.environ.get("NTL_DATA_DIR"):
    candidates.append(Path(os.environ["NTL_DATA_DIR"]))
candidates += [Path("data"), *[p / "data" for p in Path.cwd().parents]]
DATA = next((p for p in candidates if (p / "train.csv").is_file() and (p / "test.csv").is_file()), None)
if DATA is None: raise FileNotFoundError("Expected train.csv and test.csv in the competition directory or data/.")
train = pd.read_csv(DATA / "train.csv")
test = pd.read_csv(DATA / "test.csv")
assert train[["id", "prompt_id", "text", "model"]].notna().all().all()
assert test[["id", "text"]].notna().all().all()
assert train.id.is_unique and test.id.is_unique
assert not train.duplicated(["prompt_id", "model"]).any()
classes = np.sort(train.model.unique())
assert len(classes) == 18
order = sorted(classes, key=lambda x: (list(COLORS).index(provider(x)), x))
counts = train.model.value_counts().reindex(order)
prompt_sizes = train.groupby("prompt_id").size()
coverage = pd.crosstab(train.prompt_id, train.model).reindex(columns=order)
print(f"Train: {len(train):,} passages | {train.prompt_id.nunique()} prompts | {len(classes)} models")
print(f"Interactive/local test: {len(test):,} rows")
display(prompt_sizes.value_counts().sort_index().rename_axis("models per prompt").to_frame("prompts"))
fig, axes = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [1, 1.25]})
axes[0].barh(order, counts, color=[COLORS[provider(m)] for m in order])
axes[0].invert_yaxis(); axes[0].set(xlabel="Training passages", title="Almost perfectly balanced labels", xlim=(0, counts.max() * 1.15))
for i, v in enumerate(counts): axes[0].text(v + 1, i, str(v), va="center", fontsize=8)
im = axes[1].imshow(coverage.to_numpy(), aspect="auto", cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
axes[1].set(xticks=np.arange(18), xticklabels=order, ylabel="Prompt index", title="Prompt × model coverage (0 or 1)")
axes[1].tick_params(axis="x", rotation=90, labelsize=7)
fig.colorbar(im, ax=axes[1], ticks=[0, 1], fraction=0.035)
plt.tight_layout(); plt.show()
missing = [(str(pid), m) for pid, row in coverage.iterrows() for m in order if row[m] == 0]
display(Markdown(f"**Reading the design:** {int((prompt_sizes == 18).sum())} prompts contain all 18 models; "
                 f"{int((prompt_sizes != 18).sum())} prompt has an incomplete set. "
                 f"Missing prompt/model pairs: `{missing}`. Each observed prompt–model pair appears once; "
                 "this is a matched-prompt dataset, so prompt overlap must be considered during validation."))
```

```text
Train: 2,699 passages | 150 prompts | 18 models
Interactive/local test: 3 rows
```

```text
                   prompts
models per prompt         
17                       1
18                     149
```

```text
<Figure size 1495x690 with 3 Axes>
```

```text
<IPython.core.display.Markdown object>
```

## 2. Length and style fingerprints

Whitespace-delimited word counts are a transparent proxy, not a model tokenizer's token counts.
These are descriptive training-set patterns, not causal provider traits or guarantees under unseen prompts.

```python
word_count = train.text.str.split().str.len()
fig, ax = plt.subplots(figsize=(12, 7))
boxes = ax.boxplot([word_count[train.model.eq(m)] for m in order], vert=False,
                   patch_artist=True, showfliers=False)
ax.set_yticks(np.arange(1, len(order)+1), order)
for box, m in zip(boxes["boxes"], order): box.set(facecolor=COLORS[provider(m)], alpha=.7)
ax.invert_yaxis(); ax.set(xlabel="Whitespace-delimited words per passage", title="Length distributions by model (outliers hidden)")
plt.tight_layout(); plt.show()
medians = word_count.groupby(train.model).median().sort_values()
display(Markdown(f"**Length:** model medians range from {medians.iloc[0]:.0f} words (`{medians.index[0]}`) "
                 f"to {medians.iloc[-1]:.0f} (`{medians.index[-1]}`). "
                 "The shared prompts help contextualize these differences, but length alone does not establish authorship."))

def fingerprints(text):
    words = max(len(text.split()), 1)
    sentences = max(len(re.findall(r"[.!?]+(?:[\"'’”)]|$|\s)", text)), 1)
    paragraphs = max(len([s for s in re.split(r"\n\s*\n", text) if s.strip()]), 1)
    first = re.search(r"[A-Za-z]+", text)
    first = first.group().lower() if first else ""
    return {"Em dash / 100 words": 100 * text.count("—") / words,
            "Curly quotes / 100 words": 100 * sum(text.count(c) for c in "‘’“”") / words,
            "Semicolon / 100 words": 100 * text.count(";") / words,
            "Colon / 100 words": 100 * text.count(":") / words,
            "Parentheses / 100 words": 100 * (text.count("(") + text.count(")")) / words,
            "Digit chars / 100 words": 100 * sum(c.isdigit() for c in text) / words,
            "Paragraphs / 100 words": 100 * paragraphs / words,
            "Words / sentence (proxy)": words / sentences,
            "First word = the (%)": 100 * (first == "the"),
            "First word = in (%)": 100 * (first == "in"),
            "First word = a (%)": 100 * (first == "a"),
            "First word = i (%)": 100 * (first == "i")}
style = pd.DataFrame([fingerprints(t) for t in train.text])
style_mean = style.groupby(train.model).mean().reindex(order)
# Standardize each feature across model means so different units share one readable heatmap.
z = (style_mean - style_mean.mean()) / style_mean.std(ddof=0).replace(0, 1)
fig, ax = plt.subplots(figsize=(14, 8))
im = ax.imshow(z, cmap="RdBu_r", vmin=-2.5, vmax=2.5, aspect="auto")
ax.set(yticks=np.arange(18), yticklabels=order, xticks=np.arange(len(z.columns)),
       xticklabels=z.columns, title="Descriptive style fingerprints · column-standardized model means")
plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
for i in range(len(order)):
    for j in range(len(z.columns)): ax.text(j, i, f"{z.iloc[i,j]:.1f}", ha="center", va="center", fontsize=6.5,
                                           color="white" if abs(z.iloc[i,j]) > 1.6 else "#222222")
fig.colorbar(im, ax=ax, label="Standard deviations across model means", fraction=.025)
plt.tight_layout(); plt.show()
display(Markdown(f"**Style:** `{style_mean['Em dash / 100 words'].idxmax()}` has the highest average em-dash rate "
                 f"({style_mean['Em dash / 100 words'].max():.2f} per 100 words); "
                 f"`{style_mean['Semicolon / 100 words'].idxmax()}` has the highest semicolon rate "
                 f"({style_mean['Semicolon / 100 words'].max():.2f}). "
                 "Red means above the cross-model mean for that feature; it does not mean the feature is predictive on unseen prompts."))
display(style_mean.round(2))
style_mean.to_csv(OUT / "style_means.csv")
```

```text
<Figure size 1380x805 with 1 Axes>
```

```text
<IPython.core.display.Markdown object>
```

```text
<Figure size 1610x920 with 2 Axes>
```

```text
<IPython.core.display.Markdown object>
```

```text
                        Em dash / 100 words  Curly quotes / 100 words  \
model                                                                   
claude-fable-5                         1.39                      0.00   
claude-opus-4-6                        1.14                      0.00   
claude-opus-4-8                        0.87                      0.00   
claude-opus-5                          1.24                      0.00   
claude-sonnet-5                        1.25                      0.00   
gemini-3.1-pro-preview                 0.00                      0.05   
gemini-3.6-flash                       0.00                      0.21   
gemini-3.7-flash                       0.01                      0.36   
gemini-3.8-flash                       0.00                      0.37   
gpt-5.5                                0.18                      0.96   
gpt-5.6-luna                           0.50                      0.95   
gpt-5.6-sol                            0.35                      1.18   
gpt-5.6-terra                          0.38                      0.87   
gpt-6-astra                            0.14                      0.83   
glm-5.3                                1.55                      0.00   
glm-5.3-flash                          1.41                      0.00   
kimi-k3                                0.91                      0.67   
qwen3.8-max                            0.05                      0.53   

                        Semicolon / 100 words  Colon / 100 words  \
model                                                              
claude-fable-5                           0.35               0.68   
claude-opus-4-6                          0.12               0.38   
claude-opus-4-8                          0.19               0.51   
claude-opus-5                            0.59               0.80   
claude-sonnet-5                          0.24               0.60   
gemini-3.1-pro-preview                   0.16               0.16   
gemini-3.6-flash                         0.20               0.17   
gemini-3.7-flash                         0.20               0.17   
gemini-3.8-flash                         0.28               0.18   
gpt-5.5                                  0.76               0.83   
gpt-5.6-luna                             0.45               0.88   
gpt-5.6-sol                              0.65               0.79   
gpt-5.6-terra                            0.52               0.90   
gpt-6-astra                              0.59               0.76   
glm-5.3                                  0.38               0.76   
glm-5.3-flash                            0.54               0.75   
kimi-k3                                  0.83               0.99   
qwen3.8-max                              0.38               0.49   

                        Parentheses / 100 words  Digit chars / 100 words  \
model                                                                      
claude-fable-5                             0.07                     0.68   
claude-opus-4-6                            0.00                     0.63   
claude-opus-4-8                            0.02                     0.43   
claude-opus-5                              0.03                     0.64   
claude-sonnet-5                            0.01                     0.46   
gemini-3.1-pro-preview                     0.00                     0.20   
gemini-3.6-flash                           0.01                     0.13   
gemini-3.7-flash                           0.02                     0.21   
gemini-3.8-flash                           0.00                     0.13   
gpt-5.5                                    0.00                     0.38   
gpt-5.6-luna                               0.28                     0.43   
gpt-5.6-sol                                0.02                     0.46   
gpt-5.6-terra                              0.13                     0.38   
gpt-6-astra                                0.03                     0.43   
glm-5.3                                    0.03                     0.75   
glm-5.3-flash                              0.00                     0.67   
kimi-k3                                    0.01                     0.61   
qwen3.8-max                                0.00                     0.18   

                        Paragraphs / 100 words  Words / sentence (proxy)  \
model                                                                      
claude-fable-5                            1.16                     24.07   
claude-opus-4-6                           1.13                     27.17   
claude-opus-4-8                           1.06                     23.81   
claude-opus-5                             1.09                     23.72   
claude-sonnet-5                           1.14                     26.11   
gemini-3.1-pro-preview                    1.09                     20.25   
gemini-3.6-flash                          1.13                     24.65   
gemini-3.7-flash                          1.11                     23.87   
gemini-3.8-flash                          1.27                     22.66   
gpt-5.5                                   1.18                     26.16   
gpt-5.6-luna                              1.13                     23.52   
gpt-5.6-sol                               1.13                     24.68   
gpt-5.6-terra                             1.11                     26.20   
gpt-6-astra                               1.12                     21.07   
glm-5.3                                   1.18                     23.18   
glm-5.3-flash                             1.09                     23.12   
kimi-k3                                   1.18                     25.74   
qwen3.8-max                               1.21                     22.22   

                        First word = the (%)  First word = in (%)  \
model                                                               
claude-fable-5                         12.08                 9.40   
claude-opus-4-6                        14.00                 8.00   
claude-opus-4-8                        10.67                 9.33   
claude-opus-5                          10.67                 5.33   
claude-sonnet-5                        14.67                10.67   
gemini-3.1-pro-preview                 14.67                 6.67   
gemini-3.6-flash                        5.33                 6.00   
gemini-3.7-flash                        6.67                 4.67   
gemini-3.8-flash                        6.00                 5.33   
gpt-5.5                                 6.67                 5.33   
gpt-5.6-luna                           11.33                 8.00   
gpt-5.6-sol                             8.67                 6.00   
gpt-5.6-terra                           8.00                 4.67   
gpt-6-astra                             8.67                 5.33   
glm-5.3                                 7.33                 4.67   
glm-5.3-flash                          12.67                 8.00   
kimi-k3                                 8.67                 8.00   
qwen3.8-max                            10.67                12.67   

                        First word = a (%)  First word = i (%)  
model                                                           
claude-fable-5                        2.68                0.00  
claude-opus-4-6                       2.67                0.00  
claude-opus-4-8                       1.33                1.33  
claude-opus-5                         4.67                0.00  
claude-sonnet-5                       4.00                0.00  
gemini-3.1-pro-preview                1.33                0.67  
gemini-3.6-flash                      2.00                0.67  
gemini-3.7-flash                      1.33                0.67  
gemini-3.8-flash                      4.67                0.67  
gpt-5.5                               0.67                0.67  
gpt-5.6-luna                          2.67                0.67  
gpt-5.6-sol                           4.00                1.33  
gpt-5.6-terra                         2.00                0.00  
gpt-6-astra                           4.00                0.67  
glm-5.3                               2.00                0.67  
glm-5.3-flash                         0.00                0.00  
kimi-k3                               6.00                0.67  
qwen3.8-max                           2.00                1.33
```

## 3. Validation must match unseen prompts

Hidden test prompts do not appear in training. A random **StratifiedKFold** split keeps label
proportions balanced but usually puts other answers to the *same prompt* in training.
**GroupKFold(prompt_id)** holds out entire prompts and better matches that generalization task.

We compare both five-fold schemes with the **same fixed classifier and feature recipe**.
Every vocabulary and IDF is fitted using training-fold text only. The measured difference is reported
in whichever direction it actually occurs; prompt overlap does not mathematically guarantee a higher random-split score.
Here each prompt has at most one passage per model, so splitting a prompt's answers also changes
which labels for that prompt remain in the fitting data. The score gap therefore cannot be interpreted
as a pure measure of optimistic leakage. The reason to prefer grouped validation is the unseen-prompt test design.

The baseline concatenates character-within-word 1–5 grams and case-sensitive word/punctuation 1–2 grams,
then fits `LinearSVC(C=0.5)`. This preserves small spelling and punctuation cues without downloading a model.
We use one fixed configuration, not a hyperparameter search.

```python
def make_vectorizers():
    return (TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5), min_df=2,
                            sublinear_tf=True, max_features=300_000),
            TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                            sublinear_tf=True, token_pattern=r"(?u)\b\w+\b|[^\w\s]", lowercase=False))

def features(fit_text, predict_text):
    vc, vw = make_vectorizers()
    x_fit = hstack([vc.fit_transform(fit_text), vw.fit_transform(fit_text)]).tocsr()
    x_predict = hstack([vc.transform(predict_text), vw.transform(predict_text)]).tocsr()
    return x_fit, x_predict

y = train.model.to_numpy()
fold_rows = []
def run_cv(name, splits):
    t0 = time.perf_counter()
    scores = np.zeros((len(train), len(classes)), dtype=np.float32)
    fold_id = np.full(len(train), -1, dtype=int)
    for fold, (fit_idx, val_idx) in enumerate(splits):
        tick = time.perf_counter()
        overlap = len(set(train.prompt_id.iloc[fit_idx]) & set(train.prompt_id.iloc[val_idx]))
        if name == "GroupKFold": assert overlap == 0
        x_fit, x_val = features(train.text.iloc[fit_idx], train.text.iloc[val_idx])
        # Explicit dual=True preserves the original baseline's solver across sklearn versions.
        with threadpool_limits(limits=2):
            clf = LinearSVC(C=0.5, dual=True, random_state=SEED, max_iter=3000).fit(x_fit, y[fit_idx])
            assert np.array_equal(clf.classes_, classes)
            scores[val_idx] = clf.decision_function(x_val)
        fold_id[val_idx] = fold
        acc = balanced_accuracy_score(y[val_idx], classes[scores[val_idx].argmax(axis=1)])
        row = {"scheme": name, "fold": fold + 1, "balanced_accuracy": float(acc),
               "shared_prompts": overlap, "seconds": time.perf_counter() - tick,
               "validation_rows": len(val_idx)}
        fold_rows.append(row)
        print(f"{name} fold {fold+1}/5 | BA {acc:.5f} | shared prompts {overlap} | {row['seconds']:.1f}s", flush=True)
        del x_fit, x_val, clf
        gc.collect()
    assert (fold_id >= 0).all()
    np.savez_compressed(OUT / f"oof_{name}.npz", scores=scores, fold=fold_id,
                        classes=classes, ids=train.id.to_numpy(dtype=str), targets=y.astype(str))
    prediction = classes[scores.argmax(axis=1)]
    return {"prediction": prediction, "score": float(balanced_accuracy_score(y, prediction)),
            "seconds": time.perf_counter() - t0, "fold_id": fold_id}

group_result = run_cv("GroupKFold", GroupKFold(n_splits=5).split(train, y, train.prompt_id))
random_result = run_cv("StratifiedKFold", StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(train, y))
fold_table = pd.DataFrame(fold_rows)
display(fold_table.round(4))
summary = fold_table.groupby("scheme").agg(fold_mean=("balanced_accuracy", "mean"), fold_sd=("balanced_accuracy", "std"))
summary["pooled_OOF_BA"] = pd.Series({"GroupKFold": group_result["score"], "StratifiedKFold": random_result["score"]})
display(summary.round(5))
fig, ax = plt.subplots(figsize=(8, 4))
names = ["StratifiedKFold", "GroupKFold"]
vals = [random_result["score"], group_result["score"]]
bars = ax.bar(names, vals, color=["#c8b9a7", "#32917b"], width=.55)
for bar, value in zip(bars, vals): ax.text(bar.get_x()+bar.get_width()/2, value+.008, f"{value:.4f}", ha="center")
ax.axhline(1/18, color="#555555", linestyle="--", label="Uniform-guess expectation (1/18)")
ax.set(ylabel="Pooled OOF balanced accuracy", ylim=(0, max(vals)+.1), title="Same features + classifier; different generalization question")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()
gap = random_result["score"] - group_result["score"]
display(Markdown(f"**Observed comparison:** random-split OOF BA = **{random_result['score']:.4f}**; "
                 f"unseen-prompt OOF BA = **{group_result['score']:.4f}**. "
                 f"Random minus grouped = **{gap:+.4f}** ({100*gap:+.2f} percentage points). "
                 "The held-out tasks differ, so this gap is descriptive rather than a significance test. "
                 "Use the grouped estimate for model development regardless of the sign of this particular gap."))
fold_table.to_csv(OUT / "cv_folds.csv", index=False)
summary.to_csv(OUT / "cv_summary.csv")
```

```text
GroupKFold fold 1/5 | BA 0.32407 | shared prompts 0 | 7.8s
GroupKFold fold 2/5 | BA 0.31852 | shared prompts 0 | 8.0s
GroupKFold fold 3/5 | BA 0.32222 | shared prompts 0 | 8.2s
GroupKFold fold 4/5 | BA 0.34259 | shared prompts 0 | 8.2s
GroupKFold fold 5/5 | BA 0.32989 | shared prompts 0 | 8.3s
StratifiedKFold fold 1/5 | BA 0.15000 | shared prompts 148 | 7.6s
StratifiedKFold fold 2/5 | BA 0.14444 | shared prompts 144 | 7.7s
StratifiedKFold fold 3/5 | BA 0.13704 | shared prompts 147 | 8.1s
StratifiedKFold fold 4/5 | BA 0.14630 | shared prompts 148 | 7.8s
StratifiedKFold fold 5/5 | BA 0.14074 | shared prompts 148 | 7.6s
```

```text
            scheme  fold  balanced_accuracy  shared_prompts  seconds  \
0       GroupKFold     1             0.3241               0   7.7587   
1       GroupKFold     2             0.3185               0   8.0264   
2       GroupKFold     3             0.3222               0   8.1806   
3       GroupKFold     4             0.3426               0   8.1904   
4       GroupKFold     5             0.3299               0   8.3001   
5  StratifiedKFold     1             0.1500             148   7.6163   
6  StratifiedKFold     2             0.1444             144   7.7297   
7  StratifiedKFold     3             0.1370             147   8.0668   
8  StratifiedKFold     4             0.1463             148   7.7626   
9  StratifiedKFold     5             0.1407             148   7.6345   

   validation_rows  
0              540  
1              540  
2              540  
3              540  
4              539  
5              540  
6              540  
7              540  
8              540  
9              539
```

```text
                 fold_mean  fold_sd  pooled_OOF_BA
scheme                                            
GroupKFold         0.32746   0.0094        0.32743
StratifiedKFold    0.14370   0.0050        0.14371
```

```text
<Figure size 920x460 with 1 Axes>
```

```text
<IPython.core.display.Markdown object>
```

## 4. Which models are easiest to recognize?

All diagnostics below use **GroupKFold OOF predictions only**. Model order is grouped by provider;
the confusion matrix is normalized by true-label row, so its diagonal is per-model recall.
Provider grouping is a visual aid, not an additional target or a known test-time constraint.

```python
recalls = pd.Series(recall_score(y, group_result["prediction"], labels=order, average=None, zero_division=0), index=order)
fig, ax = plt.subplots(figsize=(12, 6.5))
ax.barh(order, recalls, color=[COLORS[provider(m)] for m in order])
ax.axvline(group_result["score"], color="#303030", linestyle="--", label=f"Macro recall / BA = {group_result['score']:.4f}")
for i, r in enumerate(recalls): ax.text(r+.008, i, f"{r:.2f}", va="center", fontsize=8)
ax.invert_yaxis(); ax.set(xlabel="Out-of-fold recall", xlim=(0, 1), title="Per-model recall · unseen-prompt validation")
ax.legend(loc="lower right", fontsize=8); plt.tight_layout(); plt.show()
display(Markdown(f"**Recall:** `{recalls.idxmax()}` has the highest recall ({recalls.max():.3f}); "
                 f"`{recalls.idxmin()}` has the lowest ({recalls.min():.3f}). "
                 "Balanced accuracy weights both equally, which makes weak classes useful targets for future work."))

cm = confusion_matrix(y, group_result["prediction"], labels=order, normalize="true")
fig, ax = plt.subplots(figsize=(12, 10))
im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
ax.set(xticks=np.arange(18), xticklabels=order, yticks=np.arange(18), yticklabels=order,
       xlabel="Predicted model", ylabel="True model", title="Row-normalized confusion · provider blocks outlined")
plt.setp(ax.get_xticklabels(), rotation=60, ha="right", fontsize=8)
for i in range(18):
    for j in range(18):
        if cm[i,j] >= .035: ax.text(j, i, f"{cm[i,j]:.2f}", ha="center", va="center", fontsize=6.5,
                                    color="white" if cm[i,j] > .5 else "#222222")
for i in range(1,18):
    if provider(order[i]) != provider(order[i-1]):
        ax.axhline(i-.5, color="#b56742", linewidth=1); ax.axvline(i-.5, color="#b56742", linewidth=1)
fig.colorbar(im, ax=ax, label="Fraction of true-class passages", fraction=.03)
plt.tight_layout(); plt.show()
off = cm.copy(); np.fill_diagonal(off, 0)
i,j = np.unravel_index(off.argmax(), off.shape)
display(Markdown(f"**Confusion:** the largest directed off-diagonal error is `{order[i]}` → `{order[j]}` "
                 f"({off[i,j]:.1%} of the true class). "
                 "Provider blocks make related-model confusions easy to inspect; they do not imply that every error stays within a provider."))
pd.DataFrame({"model": order, "recall": recalls.to_numpy()}).to_csv(OUT / "per_model_recall.csv", index=False)
pd.DataFrame(cm, index=order, columns=order).to_csv(OUT / "confusion_matrix.csv")
```

```text
<Figure size 1380x747.5 with 1 Axes>
```

```text
<IPython.core.display.Markdown object>
```

```text
<Figure size 1380x1150 with 2 Axes>
```

```text
<IPython.core.display.Markdown object>
```

## 5. Refit on all training text and write the submission

The final vocabulary and IDF are learned on the full training set. Predictions remain independent per passage:
we do **not** assume equal test class counts, recover prompt IDs, or force one instance of each model per prompt.
This matters because the test class mix differs between the public and private leaderboard.

```python
tick = time.perf_counter()
x_train, x_test = features(train.text, test.text)
with threadpool_limits(limits=2):
    final_model = LinearSVC(C=0.5, dual=True, random_state=SEED, max_iter=3000).fit(x_train, y)
    predictions = final_model.predict(x_test)
submission = pd.DataFrame({"id": test.id, "model": predictions})
assert list(submission.columns) == ["id", "model"]
assert len(submission) == len(test)
assert submission.id.is_unique
assert submission.notna().all().all()
assert set(submission.model).issubset(set(classes))
assert submission.id.tolist() == test.id.tolist()
submission.to_parquet(OUT / "submission.parquet", index=False)
pd.testing.assert_frame_equal(submission, pd.read_parquet(OUT / "submission.parquet"))
final_seconds = time.perf_counter() - tick
elapsed = time.perf_counter() - START
metrics = {"group_oof_balanced_accuracy": group_result["score"],
           "random_oof_balanced_accuracy": random_result["score"], "random_minus_group": gap,
           "group_cv_seconds": group_result["seconds"], "random_cv_seconds": random_result["seconds"],
           "refit_predict_seconds": final_seconds, "total_seconds": elapsed,
           "train_rows": len(train), "test_rows": len(test), "n_features_full": x_train.shape[1],
           "train_sha256": hashlib.sha256((DATA / "train.csv").read_bytes()).hexdigest(),
           "seed": SEED, "sklearn_version": sklearn.__version__, "cpu_threads": 2,
           "submission_sha256": hashlib.sha256((OUT / "submission.parquet").read_bytes()).hexdigest()}
(OUT / "run_metrics.json").write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))
display(submission.head())
print(f"Validated submission.parquet: {len(submission):,} rows. Total runtime: {elapsed/60:.2f} minutes.")
if elapsed >= 20 * 60: print("Runtime exceeded the 20-minute design target on this host.")
del x_train, x_test, final_model
gc.collect()
```

```text
{
  "group_oof_balanced_accuracy": 0.32743226447924434,
  "random_oof_balanced_accuracy": 0.14370867511807106,
  "random_minus_group": -0.18372358936117328,
  "group_cv_seconds": 41.12653917299997,
  "random_cv_seconds": 39.482262262999996,
  "refit_predict_seconds": 8.533755874000008,
  "total_seconds": 91.84448459800001,
  "train_rows": 2699,
  "test_rows": 3,
  "n_features_full": 121558,
  "train_sha256": "40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707",
  "seed": 2026,
  "sklearn_version": "1.6.1",
  "cpu_threads": 2,
  "submission_sha256": "f11d1a35e81383edcfc62a528418f2958aa2bc98ca3d5648d9a593485e446948"
}
```

```text
             id             model
0  00353fb1c541  gemini-3.6-flash
1  005f5a9a6139     gpt-5.6-terra
2  0062a53d5487  gemini-3.7-flash
```

```text
Validated submission.parquet: 3 rows. Total runtime: 1.53 minutes.
```

```text
18596
```

## Takeaways and limitations

* **Validate the task you will face.** Held-out prompts are the relevant development split; every text transform here is fitted within its training fold.
* **Simple features are a useful starting point.** Inspect the computed OOF scores and class diagnostics before adding complexity. Length and punctuation plots describe associations, not proof of stable model signatures.
* **Keep the evidence separate.** These are local/committed-run CV estimates. No leaderboard score is claimed. Fold standard deviation describes variation across these five folds; it is not a confidence interval.
* **Next experiments:** compare character and word ablations, add style features inside the same grouped folds, and check whether the hardest within-provider confusions improve. Any configuration selected using these folds will need a fresh confirmation split to limit selection bias.

This notebook uses standard NumPy/pandas/SciPy/scikit-learn/matplotlib CPU packages available in Kaggle's Python image. There are no network calls or package installs in the notebook.
