# Name That LLM Fingerprint EDA and TF-IDF Baseline

Source: https://www.kaggle.com/code/nulldata/name-that-llm-fingerprint-eda-tf-idf-baseline

Public source download: https://www.kaggle.com/kernels/scriptcontent/358478630/download

Captured: 15 October 2026

Notebook Markdown, code cells, and saved textual outputs are reproduced below. Embedded plot/image outputs, where present, remain available on the original notebook page.

## Notebook content

# Name That LLM — Fingerprint EDA + TF-IDF Baseline
**Prompt-grouped 5-fold CV balanced accuracy: 0.356** (chance is 0.056) · right lab 71% of the time · CPU only, about 5 minutes

Eighteen frontier models answered the same 150 prompts. Each lab's training and post-training leave
fingerprints on the text, and this notebook tries to make them **visible** before modelling them.

1. **Typographic fingerprints**: which models use em-dashes, curly quotes and semicolons
2. **Stylometry**: sentence length, word length, comma and adverb habits
3. **Distinctive words**: what each model says more than the others (weighted log-odds)
4. **Telling siblings apart**: the same analysis, but only *within* a lab
5. **A TF-IDF + logistic regression baseline** with prompt-grouped CV
6. **What the classifier looks at**: its highest-weighted features per model
7. **Submission**

A useful property of this data: **every prompt is answered by all 18 models**, so topic is perfectly
balanced across labels. A word that one model uses far more than the others reflects that model's style,
not the subject matter.

```python
import glob
import inspect
import os
import re
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from scipy.sparse import hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)

# The hidden-test scoring rerun sets this. We skip EDA/CV there and only fit + predict.
IS_RERUN = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN"))

DATA_DIR = os.path.dirname(glob.glob("/kaggle/input/**/name-that-llm/train.csv", recursive=True)[0])
train = pd.read_csv(f"{DATA_DIR}/train.csv")
test = pd.read_csv(f"{DATA_DIR}/test.csv")
print(DATA_DIR, "| train", train.shape, "| test", test.shape, "| rerun:", IS_RERUN)
```

```text
/kaggle/input/competitions/name-that-llm | train (2699, 4) | test (3, 2) | rerun: False
```

```python
LABS = {
    "OpenAI": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"],
    "Google": ["gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "Anthropic": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"],
    "Qwen": ["qwen3.8-max"],
    "ZAI": ["glm-5.3", "glm-5.3-flash"],
    "Moonshot AI": ["kimi-k3"],
}
MODEL_ORDER = [m for ms in LABS.values() for m in ms]
LAB_OF = {m: lab for lab, ms in LABS.items() for m in ms}
assert set(MODEL_ORDER) == set(train.model.unique()) and len(MODEL_ORDER) == 18

# One colour per lab (colourblind-checked categorical palette); text stays in neutral ink.
LAB_COLOR = dict(zip(LABS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUES = LinearSegmentedColormap.from_list("seq_blue", [SURFACE, "#cde2fb", "#86b6ef", "#3987e5",
                                                       "#256abf", "#184f95", "#0d366b"])
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.dpi": 110,
})


os.makedirs("figs", exist_ok=True)


def show(name):
    plt.savefig(f"figs/{name}.png", dpi=110, bbox_inches="tight")
    plt.show()


def lab_legend(fig, y=1.0):
    handles = [Patch(color=c, label=lab) for lab, c in LAB_COLOR.items()]
    fig.legend(handles=handles, ncol=6, loc="lower center", bbox_to_anchor=(0.5, y), frameon=False)


def model_bars(ax, s, title="", xlabel="", fmt=None):
    """Horizontal bars, one per model in lab order, coloured by lab."""
    s = s.reindex(MODEL_ORDER)
    y = np.arange(len(s))[::-1]
    ax.barh(y, s.values, height=0.75, color=[LAB_COLOR[LAB_OF[m]] for m in s.index],
            edgecolor=SURFACE, linewidth=1)
    ax.set_yticks(y, s.index)
    ax.grid(axis="y", visible=False)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    if fmt:
        ax.xaxis.set_major_formatter(fmt)
```

## 1. The data at a glance
150 prompts × 18 models, one passage per pair, so the training set is perfectly balanced. Passage length is
randomised (about 40–250 words) and looks much the same for every model, so length on its own is not a useful signal.

```python
if not IS_RERUN:
    train["n_words"] = train.text.str.split().str.len()
    print("prompts:", train.prompt_id.nunique(), "| passages per model:", sorted(train.model.value_counts().unique()))

    fig, ax = plt.subplots(figsize=(9, 6))
    data = [train.loc[train.model == m, "n_words"] for m in MODEL_ORDER][::-1]
    orient = ({"orientation": "horizontal"} if "orientation" in inspect.signature(ax.boxplot).parameters
              else {"vert": False})
    bp = ax.boxplot(data, **orient, patch_artist=True, widths=0.6, showfliers=False,
                    medianprops=dict(color=INK, linewidth=1.2), whiskerprops=dict(color=INK2),
                    capprops=dict(color=INK2))
    for patch, m in zip(bp["boxes"], MODEL_ORDER[::-1]):
        patch.set(facecolor=LAB_COLOR[LAB_OF[m]], edgecolor=SURFACE, alpha=0.9)
    ax.set_yticks(range(1, 19), MODEL_ORDER[::-1])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("words per passage")
    ax.set_title("Passage length is randomised and similar across models")
    lab_legend(fig, y=0.98)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    show("01_length")
```

```text
prompts: 150 | passages per model: [np.int64(149), np.int64(150)]
```

```text
<Figure size 990x660 with 1 Axes>
```

## 2. Typographic fingerprints
The share of each model's passages that contain a given character at least once. This is the strongest
"free" signal in the dataset: some characters are almost entirely tied to particular labs.

```python
if not IS_RERUN:
    MARKS = {"em-dash —": "—", "en-dash –": "–", "semicolon ;": ";", "colon :": ":",
             "straight apostrophe '": "'", "curly apostrophe ’": "’", 'straight quote "': '"',
             "curly quote “": "“", "parentheses (": "(", "question mark ?": "?", "exclamation !": "!"}
    has = pd.DataFrame({k: train.text.str.contains(re.escape(v)) for k, v in MARKS.items()})
    share = has.groupby(train.model).mean().reindex(MODEL_ORDER)

    fig, ax = plt.subplots(figsize=(11, 7.5))
    ax.imshow(share.values, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(share.shape[1]), share.columns, rotation=35, ha="right")
    ax.set_yticks(range(18), MODEL_ORDER)
    ax.grid(False)
    for i in range(share.shape[0]):
        for j in range(share.shape[1]):
            v = share.values[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.55 else INK2)
    bounds = np.cumsum([len(ms) for ms in LABS.values()])[:-1] - 0.5
    for b in bounds:
        ax.axhline(b, color=SURFACE, linewidth=3)
    ax.tick_params(axis="y", pad=24)
    for i, m in enumerate(MODEL_ORDER):  # lab colour chip beside each model name
        ax.add_patch(plt.Rectangle((-0.95, i - 0.4), 0.35, 0.8, color=LAB_COLOR[LAB_OF[m]], clip_on=False))
    ax.set_xlim(-0.5, share.shape[1] - 0.5)
    ax.set_title("Share of passages containing each character (rows grouped by lab)")
    for s in ax.spines.values():
        s.set_visible(False)
    lab_legend(fig, y=0.97)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    show("02_typography")
```

```text
<Figure size 1210x825 with 1 Axes>
```

**What stands out**
* **The curly apostrophe `’` splits the labs.** Every Claude and both GLMs: **0%**. GPT: 42–53%, and GPT almost never
  uses the straight `'` (≤11%). Gemini, Qwen and Kimi use both.
* **Em-dashes `—`.** Claude 63–83%, GLM ~80%, Kimi 52%, GPT 9–37%, while **Gemini (0–1%) and Qwen (3%) essentially never**
  use one.
* **Colons.** Gemini uses them in only 17–23% of passages, against 42–77% for every other model.
* **Curly double quotes `“`** appear only in GPT (7–15%) and Kimi (9%).

Notice that the colour patterns follow the **labs** rather than the individual models. Typography tells you the lab;
telling **siblings** apart (five Claudes, five GPTs, four Geminis) is the hard part.

## 3. Stylometry: rhythm and habits
Average per-passage statistics, one dot per model. Each axis is zoomed to the range of the data.

```python
if not IS_RERUN:
    def stylo(t):
        sents = [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s]
        words = re.findall(r"[A-Za-z’']+", t)
        n = max(len(words), 1)
        return pd.Series({
            "words per sentence": n / max(len(sents), 1),
            "characters per word": np.mean([len(w) for w in words]) if words else 0,
            "commas per 100 words": 100 * t.count(",") / n,
            "-ly adverbs per 100 words": 100 * sum(w.lower().endswith("ly") for w in words) / n,
        })

    sty = train.text.apply(stylo)
    sty_mean = sty.groupby(train.model).mean()

    fig, axes = plt.subplots(1, 4, figsize=(15, 6.2), sharey=True)
    y_pos = np.arange(18)[::-1]
    for ax, col in zip(axes, sty_mean.columns):
        s = sty_mean[col].reindex(MODEL_ORDER)
        ax.scatter(s.values, y_pos, s=70, color=[LAB_COLOR[LAB_OF[m]] for m in MODEL_ORDER],
                   edgecolor=SURFACE, linewidth=1.5, zorder=3)
        ax.set_yticks(y_pos, MODEL_ORDER)
        ax.set_title(col)
        lo, hi = s.min(), s.max()
        ax.set_xlim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
    lab_legend(fig, y=0.97)
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    show("03_stylometry")
```

```text
<Figure size 1650x682 with 4 Axes>
```

* **Gemini** uses the longest words (5.5–5.9 characters) and the most `-ly` adverbs (≈2.7–2.9 per 100 words), but the fewest commas.
* **Qwen** is the comma champion (≈11.7 per 100 words), with GPT close behind.
* **gpt-6-astra** and **gemini-3.1-pro-preview** write the shortest sentences, a useful hint for picking them out from their siblings.

## 4. Distinctive words per model
For each model, which words appear in its passages unusually often compared with the other 17 models?
The score is the **weighted log-odds ratio with an informative Dirichlet prior**
([Monroe et al., 2008](https://doi.org/10.1093/pan/mpn018)), expressed as a z-score. This is a standard
way to compare word use between groups, and it doesn't overreact to rare words. We count *passages
containing the word* rather than raw counts, so one passage that repeats a word can't dominate.

```python
if not IS_RERUN:
    cvz = CountVectorizer(lowercase=True, token_pattern=r"(?u)\b[a-z][a-z’']+\b", binary=True, min_df=8)
    Xw = cvz.fit_transform(train.text)
    vocab = np.array(cvz.get_feature_names_out())

    def log_odds_z(mask_a, mask_b, prior_strength=0.5):
        ya = np.asarray(Xw[mask_a].sum(0)).ravel().astype(float)
        yb = np.asarray(Xw[mask_b].sum(0)).ravel().astype(float)
        alpha = prior_strength * (ya + yb) + 0.01
        na, nb, a0 = ya.sum(), yb.sum(), alpha.sum()
        delta = (np.log((ya + alpha) / (na + a0 - ya - alpha))
                 - np.log((yb + alpha) / (nb + a0 - yb - alpha)))
        return pd.Series(delta / np.sqrt(1 / (ya + alpha) + 1 / (yb + alpha)), index=vocab)

    def word_grid(models, versus, title, fname, ncols=3, k=8):
        nrows = int(np.ceil(len(models) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 2.55 * nrows + 0.5), squeeze=False,
                                 layout="constrained")
        for ax, m in zip(axes.ravel(), models):
            mask_a = (train.model == m).values
            mask_b = train.model.isin(versus(m)).values
            z = log_odds_z(mask_a, mask_b).nlargest(k)[::-1]
            ax.barh(range(k), z.values, height=0.75, color=LAB_COLOR[LAB_OF[m]], edgecolor=SURFACE)
            ax.set_yticks(range(k), z.index)
            ax.grid(axis="y", visible=False)
            ax.set_title(m)
        for ax in axes.ravel()[len(models):]:
            ax.set_visible(False)
        fig.suptitle(title, x=0.01, ha="left", fontweight="bold", fontsize=12)
        fig.supxlabel("log-odds z-score (higher = more distinctive)", color=INK2, fontsize=9)
        show(fname)

    word_grid(MODEL_ORDER, versus=lambda m: [x for x in MODEL_ORDER if x != m], fname="04_words_vs_all",
              title="Most distinctive words for each model, versus all other models")
```

```text
<Figure size 1518x1738 with 18 Axes>
```

* **Gemini** has the strongest word signature: *profound, expanse, breathtaking, vibrant, intricate, fundamentally*.
* **claude-sonnet-5** is the contraction model (*isn't, it's*), while **claude-opus-4-8** likes *quietly* and *glimpse*.
* **Qwen** writes about things *turning*, *becoming* and being *luminous*; **Kimi** about *patience*, things that *keep*
  and *tighten*.
* Most z-scores are only 1.5–3. No single word gives a model away, so the classifier has to combine many weak clues.

## 5. Telling siblings apart
Section 4 mostly picks up lab-level habits. A harder and more useful question for this competition is what
distinguishes a model from its **own siblings**. Here each model is compared only with the other models from
the same lab.

```python
if not IS_RERUN:
    for lab in ["Anthropic", "OpenAI", "Google", "ZAI"]:
        ms = LABS[lab]
        word_grid(ms, versus=lambda m, ms=ms: [x for x in ms if x != m], ncols=min(len(ms), 3), k=8,
                  fname=f"05_siblings_{lab.lower()}",
                  title=f"{lab}: distinctive words versus same-lab siblings only")
```

```text
<Figure size 1518x616 with 6 Axes>
```

```text
<Figure size 1518x616 with 6 Axes>
```

```text
<Figure size 1518x616 with 6 Axes>
```

```text
<Figure size 1012x335.5 with 2 Axes>
```

## 6. Baseline: char + word TF-IDF → logistic regression
* **char 1–5-grams**, with case and punctuation **preserved** to capture the typographic fingerprints from section 2
* **word 1–2-grams**, with punctuation kept as separate tokens, to capture the vocabulary from sections 4–5
* multinomial logistic regression on the concatenated sublinear TF-IDF features

**Validation:** test prompts never appear in train, so every fold holds out *whole prompts*
(`GroupKFold` on `prompt_id`). A random split would let the model see the same prompt answered by the other 17
models, and would overstate the score.

```python
def make_vectorizers():
    return [
        TfidfVectorizer(analyzer="char", ngram_range=(1, 5), lowercase=False,
                        sublinear_tf=True, min_df=2, max_features=300_000),
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=True,
                        token_pattern=r"(?u)\b\w+\b|[^\w\s]", sublinear_tf=True,
                        min_df=2, max_features=200_000),
    ]


def fit(texts, y):
    vecs = make_vectorizers()
    X = hstack([v.fit_transform(texts) for v in vecs]).tocsr()
    clf = LogisticRegression(C=20, max_iter=3000).fit(X, y)
    return vecs, clf


def predict_proba(vecs, clf, texts):
    return clf.predict_proba(hstack([v.transform(texts) for v in vecs]).tocsr())
```

```python
if not IS_RERUN:
    t0 = time.time()
    texts, y = train.text.values, train.model.values
    folds = list(GroupKFold(n_splits=5).split(train, y, train.prompt_id))

    def run_fold(tr_idx, va_idx):
        vecs, clf = fit(texts[tr_idx], y[tr_idx])
        return va_idx, clf.classes_[predict_proba(vecs, clf, texts[va_idx]).argmax(1)]

    oof = np.empty(len(train), dtype=object)
    for va_idx, pred in Parallel(n_jobs=-1)(delayed(run_fold)(a, b) for a, b in folds):
        oof[va_idx] = pred

    bal_acc = balanced_accuracy_score(y, oof)
    lab_acc = np.mean([LAB_OF[a] == LAB_OF[b] for a, b in zip(y, oof)])
    print(f"Prompt-grouped 5-fold CV balanced accuracy: {bal_acc:.4f}   (chance = {1/18:.4f})")
    print(f"Lab-level accuracy (right lab, any model):  {lab_acc:.4f}   ({time.time() - t0:.0f}s)")
```

```text
Prompt-grouped 5-fold CV balanced accuracy: 0.3556   (chance = 0.0556)
Lab-level accuracy (right lab, any model):  0.7114   (121s)
```

```python
if not IS_RERUN:
    recall = pd.Series({m: np.mean(oof[y == m] == m) for m in MODEL_ORDER})
    fig, ax = plt.subplots(figsize=(8.5, 6))
    model_bars(ax, recall, title="Per-model recall (prompt-grouped CV)", xlabel="recall",
               fmt=plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.axvline(1 / 18, color=INK2, linestyle="--", linewidth=1)
    ax.text(1 / 18, 17.6, " chance", color=INK2, fontsize=8, va="bottom")
    for yi, v in zip(np.arange(18)[::-1], recall.values):
        ax.text(v + 0.008, yi, f"{v:.0%}", va="center", fontsize=8, color=INK2)
    lab_legend(fig, y=0.97)
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    show("06_recall")
```

```text
<Figure size 935x660 with 1 Axes>
```

```python
if not IS_RERUN:
    cm = confusion_matrix(y, oof, labels=MODEL_ORDER, normalize="true")
    fig, ax = plt.subplots(figsize=(11, 9.5))
    ax.imshow(cm, cmap=BLUES, vmin=0, vmax=max(0.6, cm.max()))
    ax.set_xticks(range(18), MODEL_ORDER, rotation=60, ha="right")
    ax.set_yticks(range(18), MODEL_ORDER)
    ax.grid(False)
    for i in range(18):
        for j in range(18):
            if cm[i, j] >= 0.08:
                ax.text(j, i, f"{cm[i, j]:.0%}".replace("%", ""), ha="center", va="center", fontsize=7.5,
                        color="white" if cm[i, j] > 0.35 else INK)
    for b in np.cumsum([len(ms) for ms in LABS.values()])[:-1] - 0.5:
        ax.axhline(b, color=INK2, linewidth=0.8)
        ax.axvline(b, color=INK2, linewidth=0.8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion matrix, row-normalised (%; cells ≥ 8 shown). Lines separate labs.")
    for s in ax.spines.values():
        s.set_visible(False)
    plt.tight_layout()
    show("07_confusion")
```

```text
<Figure size 1210x1045 with 1 Axes>
```

Most of the error falls inside the **diagonal lab blocks**: the classifier usually gets the lab right (71%) and then
confuses siblings.
* **gpt-5.6-luna / sol / terra** are almost interchangeable. `gpt-5.6-sol` is the hardest GPT (17% recall).
* **Gemini 3.6 / 3.7 / 3.8 Flash** blur together, but `gemini-3.1-pro-preview` is the most recognisable model of all (73%).
* **claude-fable-5** is the hardest model overall (13%), and it is as often mistaken for **GLM** as for another Claude.
  GLM shares Claude's typography (em-dashes, straight apostrophes), and `glm-5.3` is often called `claude-opus-5`.
* **Qwen** and **Kimi** leak into `gpt-5.5`.

## 7. What the classifier looks at
We refit on all of train (this is also the model used for the submission) and show the highest-weighted features for each class.
`w:` marks a word n-gram and `c:` a character n-gram, with spaces drawn as `·`.

```python
vecs, clf = fit(train.text.values, train.model.values)

if not IS_RERUN:
    names = np.concatenate([["c: " + f.replace(" ", "·") for f in vecs[0].get_feature_names_out()],
                            ["w: " + f for f in vecs[1].get_feature_names_out()]])
    k = 10
    fig, axes = plt.subplots(6, 3, figsize=(14, 21), layout="constrained")
    for ax, m in zip(axes.ravel(), MODEL_ORDER):
        coef = clf.coef_[list(clf.classes_).index(m)]
        top = np.argsort(coef)[-k:]
        ax.barh(range(k), coef[top], height=0.75, color=LAB_COLOR[LAB_OF[m]], edgecolor=SURFACE)
        ax.set_yticks(range(k), names[top])
        ax.grid(axis="y", visible=False)
        ax.set_title(m)
    fig.suptitle("Top positive logistic-regression weights per model", x=0.01, ha="left",
                 fontweight="bold", fontsize=12)
    fig.supxlabel("coefficient", color=INK2, fontsize=9)
    show("08_coefficients")
```

```text
<Figure size 1540x2310 with 18 Axes>
```

## 8. Submission

```python
proba = predict_proba(vecs, clf, test.text.values)
submission = pd.DataFrame({"id": test["id"], "model": clf.classes_[proba.argmax(1)]})

assert submission["id"].is_unique and submission["model"].notna().all()
assert set(submission["model"]) <= set(MODEL_ORDER)
submission.to_parquet("submission.parquet", index=False)
print(submission.shape)
submission.head()
```

```text
(3, 2)
```

```text
             id             model
0  00353fb1c541  gemini-3.6-flash
1  005f5a9a6139       gpt-5.6-sol
2  0062a53d5487  gemini-3.7-flash
```

## Takeaways
* **Lab is easy, model is hard.** Typography alone (`’` vs `'`, em-dashes, colons) narrows most passages to one or two
  labs. Nearly all of the remaining error is confusion between siblings.
* **The classifier agrees with the EDA.** Its top weights are mostly punctuation tokens: `’` for GPT, `—` and `'` for
  Claude/GLM, `;` and `:` for Kimi. Gemini is the exception, recognised mainly by its vocabulary.
* **Ideas to try next:** fine-tuned transformers blended with this n-gram model, or a hierarchical model that first
  predicts the lab and then uses a separate classifier per lab to choose among siblings.

If you found the fingerprints interesting, an upvote is appreciated!
