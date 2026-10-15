# Stylometric Fusion

Source: https://www.kaggle.com/code/sharif485/stylometric-fusion

Public source download: https://www.kaggle.com/kernels/scriptcontent/358478611/download

Captured: 15 October 2026

Notebook Markdown, code cells, and saved textual outputs are reproduced below. Embedded plot/image outputs, where present, remain available on the original notebook page.

## Notebook content

# Name That LLM — 01: Stylometric Fusion

Identify the authoring model from punctuation, function words, and short character patterns. This is a reproducible offline baseline: it needs only the competition data, and **CatBoost actually trains on the GPU**.

The 18 models answered the same training prompts. A random row split lets topic vocabulary cross the train/validation boundary and can inflate accuracy. We therefore keep each `prompt_id` wholly in one of three folds. The competition metric is **balanced accuracy**, so each authoring model contributes equally.

The experiment combines a linear classifier over case-preserving word/character TF-IDF with GPU gradient boosting over numeric writing-style features and a small TF-IDF projection. The final blending weight is chosen conservatively from out-of-fold predictions, after which both models are refitted on all training examples.

References: [Stamatatos, *A Survey of Modern Authorship Attribution Methods* (2009)](https://doi.org/10.1002/asi.21001), [scikit-learn text feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction), and [CatBoost GPU training](https://catboost.ai/docs/en/features/training-on-gpu).

```python
import os
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['OPENBLAS_NUM_THREADS'] = '4'

import gc, json, re, time, warnings
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import softmax
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC
from catboost import CatBoostClassifier
from catboost.utils import get_gpu_device_count

SEED = 42
N_FOLDS = 3
SVM_C = 1.0
SVD_COMPONENTS = 96
CAT_ITERATIONS = 900
CAT_DEPTH = 5
START_TIME = time.time()
np.random.seed(SEED)
GPU_COUNT = get_gpu_device_count()
assert GPU_COUNT > 0, 'Enable the Kaggle GPU accelerator: CatBoost must train on CUDA.'
print(f'GPU count: {GPU_COUNT}. CatBoost uses GPU 0; TF-IDF and LinearSVC use CPU.')
```

```text
GPU count: 2. CatBoost uses GPU 0; TF-IDF and LinearSVC use CPU.
```

```python
data_paths = [Path('/kaggle/input/competitions/name-that-llm'), Path('/kaggle/input/name-that-llm'), Path('data')]
DATA = next((p for p in data_paths if (p / 'train.csv').exists() and (p / 'test.csv').exists()), None)
assert DATA is not None, 'Attach the Name That LLM competition data.'
train = pd.read_csv(DATA / 'train.csv')
test = pd.read_csv(DATA / 'test.csv')
assert set(['id', 'prompt_id', 'text', 'model']).issubset(train.columns)
assert set(['id', 'text']).issubset(test.columns)
assert train[['id', 'prompt_id', 'text', 'model']].notna().all().all()
assert test[['id', 'text']].notna().all().all()
assert train.id.is_unique and test.id.is_unique
VALID_LABELS = {
    'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra',
    'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash',
    'claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5',
    'claude-sonnet-5', 'qwen3.8-max', 'glm-5.3', 'glm-5.3-flash', 'kimi-k3',
}
assert set(train.model) == VALID_LABELS
encoder = LabelEncoder()
y = encoder.fit_transform(train.model)
CLASSES = encoder.classes_.tolist()
N_CLASSES = len(CLASSES)
print(f'Train: {len(train)} passages / {train.prompt_id.nunique()} prompts. Test: {len(test)} passages.')
print(train.model.value_counts().sort_index().to_string())
```

```text
Train: 2699 passages / 150 prompts. Test: 3 passages.
model
claude-fable-5            149
claude-opus-4-6           150
claude-opus-4-8           150
claude-opus-5             150
claude-sonnet-5           150
gemini-3.1-pro-preview    150
gemini-3.6-flash          150
gemini-3.7-flash          150
gemini-3.8-flash          150
glm-5.3                   150
glm-5.3-flash             150
gpt-5.5                   150
gpt-5.6-luna              150
gpt-5.6-sol               150
gpt-5.6-terra             150
gpt-6-astra               150
kimi-k3                   150
qwen3.8-max               150
```

## Features

Character n-grams preserve curly quotes, em dashes, contractions, and capitalization. Word unigrams/bigrams add repeated phrasing. Numeric features measure punctuation per word, sentence-length variation, lexical diversity, function-word frequencies, discourse markers, and opening phrases. Counts are normalized so a long passage does not automatically receive a larger feature value.

Every TF-IDF vocabulary, IDF estimate, scaler, and SVD projection is fitted using the training side of its fold. The labels and prompt IDs never become model features.

```python
FUNCTION_WORDS = 'the a an and or but if because while although however therefore thus moreover furthermore indeed instead yet rather hence for to of in on at by with as from into through during without within about between across per than that this these those it its they their them he she we our us you your i my me be is are was were been being have has had do does did can could will would may might must should not no only also even just still often always never such each every both all some any more most much many few less very one two first second finally'.split()
PHRASES = ['in other words', 'for example', 'for instance', 'in essence', 'in short', 'ultimately', 'imagine', 'consider', 'think of', 'at its core', 'crucially', 'notably', 'importantly', 'fundamentally', 'essentially', 'simply put', 'in summary', 'in conclusion', 'rather than', 'not just', 'not merely', 'not only', 'so that', 'as if', 'in fact', 'in practice', 'in contrast', 'however', 'therefore', 'thus', 'moreover', 'furthermore', 'indeed', 'instead', 'yet', 'while', 'though', 'but', 'because']
PUNCTUATION = ['.', ',', ';', ':', '!', '?', '—', '–', '-', '(', ')', '[', ']', '{', '}', '"', "'", '“', '”', '‘', '’', '/', '\\', '*', '_', '`', '=', '+', '<', '>', '%', '&', '@', '#', '\n', '\t', '…']
OPENINGS = ['the ', 'a ', 'in ', 'it ', 'imagine', 'consider', 'when ', 'if ', 'this ', 'at ', 'to ']

def style_features(text):
    lower = text.lower()
    words = re.findall(r"\b\w+(?:['’]\w+)?\b", lower)
    lengths = np.array([len(w) for w in words] or [0], dtype=np.float32)
    n_words = max(len(words), 1)
    n_chars = max(len(text), 1)
    counts = Counter(words)
    sentences = re.split(r'[.!?]+(?:[”"\']|\s|$)', text)
    sentence_lengths = np.array([len(s.split()) for s in sentences if s.strip()] or [0], dtype=np.float32)
    values = [
        np.log1p(n_chars), np.log1p(n_words), n_chars / n_words,
        len(counts) / n_words, sum(v == 1 for v in counts.values()) / n_words,
        lengths.mean(), lengths.std(), (lengths <= 3).mean(), (lengths >= 8).mean(), (lengths >= 12).mean(),
        len(sentence_lengths), sentence_lengths.mean(), sentence_lengths.std(), sentence_lengths.max(),
        sum(c.isupper() for c in text) / n_chars, sum(c.isdigit() for c in text) / n_chars,
        sum(ord(c) > 127 for c in text) / n_chars, sum(c.isspace() for c in text) / n_chars,
    ]
    values.extend(lower.count(p) / n_words for p in PUNCTUATION)
    values.extend(counts.get(w, 0) / n_words for w in FUNCTION_WORDS)
    values.extend(lower.count(p) / n_words for p in PHRASES)
    values.extend(float(lower.startswith(p)) for p in OPENINGS)
    values.extend(float(bool(re.search(p, lower))) for p in [r'\d', r"\b\w+['’](?:t|s|re|ve|ll|d)\b", r'\bnot\b.{0,50}\bbut\b', r'\brather than\b'])
    return values

style_train = np.nan_to_num(np.array([style_features(t) for t in train.text], dtype=np.float32))
style_test = np.nan_to_num(np.array([style_features(t) for t in test.text], dtype=np.float32))
print('Style feature count:', style_train.shape[1])

def fit_text_features(fit_text, transform_text):
    word = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), lowercase=False,
                          min_df=2, max_features=120_000, sublinear_tf=True, dtype=np.float32)
    char = TfidfVectorizer(analyzer='char', ngram_range=(2, 5), lowercase=False,
                          min_df=3, max_features=200_000, sublinear_tf=True, dtype=np.float32)
    fit_word = word.fit_transform(fit_text)
    fit_char = char.fit_transform(fit_text)
    fit_x = sparse.hstack([fit_word, fit_char], format='csr', dtype=np.float32)
    other_x = sparse.hstack([word.transform(transform_text), char.transform(transform_text)], format='csr', dtype=np.float32)
    return fit_x, other_x

def make_catboost(iterations, seed):
    return CatBoostClassifier(
        iterations=int(iterations), depth=CAT_DEPTH, learning_rate=0.045,
        loss_function='MultiClass', eval_metric='MultiClass', l2_leaf_reg=6.0,
        task_type='GPU', devices='0', random_seed=seed,
        bootstrap_type='Bayesian', bagging_temperature=0.7,
        border_count=64, leaf_estimation_iterations=1,
        auto_class_weights='Balanced', allow_writing_files=False,
        verbose=False,
    )

def svm_probability(scores):
    # Fixed score scaling: no validation labels are used to calibrate margins.
    return softmax(np.asarray(scores) * 2.0, axis=1).astype(np.float32)
```

```text
Style feature count: 218
```

## Three-fold validation on unseen prompts

The CatBoost branch also receives a compact 96-dimensional SVD representation of TF-IDF. It can model interactions between writing style and repeated phrases while the SVM preserves the full sparse representation. Early stopping uses the fold's held-out cross-entropy; the final fit uses the median number of fitted boosting iterations.

```python
cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
oof_svm = np.zeros((len(train), N_CLASSES), dtype=np.float32)
oof_cat = np.zeros_like(oof_svm)
fold_ids = np.full(len(train), -1, dtype=np.int32)
fold_metrics = []
best_iterations = []

for fold, (fit_idx, valid_idx) in enumerate(cv.split(train.text, y, groups=train.prompt_id)):
    fold_start = time.time()
    assert set(train.prompt_id.iloc[fit_idx]).isdisjoint(set(train.prompt_id.iloc[valid_idx]))
    assert len(np.unique(y[fit_idx])) == N_CLASSES
    fit_x, valid_x = fit_text_features(train.text.iloc[fit_idx], train.text.iloc[valid_idx])
    scaler = StandardScaler()
    fit_style = scaler.fit_transform(style_train[fit_idx]).astype(np.float32)
    valid_style = scaler.transform(style_train[valid_idx]).astype(np.float32)
    svm = LinearSVC(C=SVM_C, class_weight='balanced', dual=True, max_iter=3000, random_state=SEED + fold)
    svm.fit(sparse.hstack([fit_x, sparse.csr_matrix(fit_style * 0.03)], format='csr'), y[fit_idx])
    oof_svm[valid_idx] = svm_probability(svm.decision_function(sparse.hstack([valid_x, sparse.csr_matrix(valid_style * 0.03)], format='csr')))

    svd = TruncatedSVD(n_components=min(SVD_COMPONENTS, len(fit_idx) - 2), n_iter=4, random_state=SEED + fold)
    fit_projection = svd.fit_transform(fit_x).astype(np.float32)
    valid_projection = svd.transform(valid_x).astype(np.float32)
    cat = make_catboost(CAT_ITERATIONS, SEED + fold)
    cat.fit(np.hstack([style_train[fit_idx], fit_projection]), y[fit_idx],
            eval_set=(np.hstack([style_train[valid_idx], valid_projection]), y[valid_idx]),
            early_stopping_rounds=100, use_best_model=True)
    oof_cat[valid_idx] = cat.predict_proba(np.hstack([style_train[valid_idx], valid_projection])).astype(np.float32)
    best_iterations.append(int(cat.tree_count_))
    fold_ids[valid_idx] = fold
    report = {
        'fold': fold + 1, 'train_prompts': int(train.prompt_id.iloc[fit_idx].nunique()),
        'valid_prompts': int(train.prompt_id.iloc[valid_idx].nunique()),
        'svm_balanced_accuracy': float(balanced_accuracy_score(y[valid_idx], oof_svm[valid_idx].argmax(axis=1))),
        'catboost_balanced_accuracy': float(balanced_accuracy_score(y[valid_idx], oof_cat[valid_idx].argmax(axis=1))),
        'catboost_iterations': int(cat.tree_count_), 'seconds': round(time.time() - fold_start, 2),
    }
    fold_metrics.append(report)
    print(report)
    del fit_x, valid_x, fit_style, valid_style, svm, svd, cat, fit_projection, valid_projection
    gc.collect()

assert (fold_ids >= 0).all()
print('SVM OOF balanced accuracy:', balanced_accuracy_score(y, oof_svm.argmax(axis=1)))
print('GPU CatBoost OOF balanced accuracy:', balanced_accuracy_score(y, oof_cat.argmax(axis=1)))
```

```text
{'fold': 1, 'train_prompts': 100, 'valid_prompts': 50, 'svm_balanced_accuracy': 0.31666666666666665, 'catboost_balanced_accuracy': 0.2822222222222222, 'catboost_iterations': 895, 'seconds': 24.0}
{'fold': 2, 'train_prompts': 100, 'valid_prompts': 50, 'svm_balanced_accuracy': 0.3488888888888889, 'catboost_balanced_accuracy': 0.31555555555555553, 'catboost_iterations': 900, 'seconds': 22.77}
{'fold': 3, 'train_prompts': 100, 'valid_prompts': 50, 'svm_balanced_accuracy': 0.3435600907029479, 'catboost_balanced_accuracy': 0.32671201814058953, 'catboost_iterations': 900, 'seconds': 22.76}
SVM OOF balanced accuracy: 0.3363435247327865
GPU CatBoost OOF balanced accuracy: 0.308165548098434
```

## Conservative fusion

We consider only five blend weights, with at most 40% CatBoost. The selection objective subtracts a small penalty for adding CatBoost weight, reducing the chance of selecting a complicated blend because of a handful of validation examples. The blend score is still a development estimate: these same out-of-fold labels chose its weight. The public leaderboard is a separate check.

```python
blend_candidates = []
for cat_weight in [0.0, 0.1, 0.2, 0.3, 0.4]:
    prediction = ((1.0 - cat_weight) * oof_svm + cat_weight * oof_cat).argmax(axis=1)
    score = float(balanced_accuracy_score(y, prediction))
    blend_candidates.append({'catboost_weight': cat_weight, 'balanced_accuracy': score,
                             'selection_objective': score - 0.003 * cat_weight})
blend_table = pd.DataFrame(blend_candidates)
print(blend_table.to_string(index=False))
selected = max(blend_candidates, key=lambda r: (r['selection_objective'], -r['catboost_weight']))
CAT_WEIGHT = selected['catboost_weight']
oof_blend = ((1.0 - CAT_WEIGHT) * oof_svm + CAT_WEIGHT * oof_cat).astype(np.float32)
print('Selected CatBoost weight:', CAT_WEIGHT)

np.save('OOF.npy', oof_blend)
np.savez_compressed('oof_details.npz', svm=oof_svm, catboost=oof_cat, y=y, fold=fold_ids,
                    classes=np.array(CLASSES), ids=train.id.to_numpy())
per_class_recall = np.diag(confusion_matrix(y, oof_blend.argmax(axis=1), labels=np.arange(N_CLASSES), normalize='true'))
print(pd.DataFrame({'model': CLASSES, 'OOF recall': per_class_recall}).to_string(index=False))
```

```text
 catboost_weight  balanced_accuracy  selection_objective
             0.0           0.336344             0.336344
             0.1           0.353736             0.353436
             0.2           0.366324             0.365724
             0.3           0.360400             0.359500
             0.4           0.347803             0.346603
Selected CatBoost weight: 0.2
                 model  OOF recall
        claude-fable-5    0.073826
       claude-opus-4-6    0.480000
       claude-opus-4-8    0.200000
         claude-opus-5    0.700000
       claude-sonnet-5    0.386667
gemini-3.1-pro-preview    0.740000
      gemini-3.6-flash    0.413333
      gemini-3.7-flash    0.353333
      gemini-3.8-flash    0.400000
               glm-5.3    0.213333
         glm-5.3-flash    0.113333
               gpt-5.5    0.373333
          gpt-5.6-luna    0.313333
           gpt-5.6-sol    0.186667
         gpt-5.6-terra    0.240000
           gpt-6-astra    0.660000
               kimi-k3    0.300000
           qwen3.8-max    0.446667
```

## Fit all training passages and create `submission.parquet`

The full-data refit uses the same features and the chosen blend. The notebook supports the small interactive test and the larger hidden rerun without any fixed row count. The output is checked for exact IDs, unique rows, valid labels, and nulls before it is written.

```python
fit_x, test_x = fit_text_features(train.text, test.text)
scaler = StandardScaler()
fit_style = scaler.fit_transform(style_train).astype(np.float32)
test_style = scaler.transform(style_test).astype(np.float32)
svm = LinearSVC(C=SVM_C, class_weight='balanced', dual=True, max_iter=3000, random_state=SEED)
svm.fit(sparse.hstack([fit_x, sparse.csr_matrix(fit_style * 0.03)], format='csr'), y)
test_svm = svm_probability(svm.decision_function(sparse.hstack([test_x, sparse.csr_matrix(test_style * 0.03)], format='csr')))

svd = TruncatedSVD(n_components=min(SVD_COMPONENTS, len(train) - 2), n_iter=4, random_state=SEED)
fit_projection = svd.fit_transform(fit_x).astype(np.float32)
test_projection = svd.transform(test_x).astype(np.float32)
final_iterations = max(100, int(np.median(best_iterations)))
cat = make_catboost(final_iterations, SEED)
cat.fit(np.hstack([style_train, fit_projection]), y)
test_cat = cat.predict_proba(np.hstack([style_test, test_projection])).astype(np.float32)
test_probability = (1.0 - CAT_WEIGHT) * test_svm + CAT_WEIGHT * test_cat
prediction = encoder.inverse_transform(test_probability.argmax(axis=1))
submission = pd.DataFrame({'id': test.id.astype(str), 'model': prediction})
assert list(submission.columns) == ['id', 'model']
assert len(submission) == len(test) and submission.id.is_unique
assert submission.notna().all().all()
assert submission.id.tolist() == test.id.astype(str).tolist()
assert set(submission.model).issubset(VALID_LABELS)
submission.to_parquet('submission.parquet', index=False)
roundtrip = pd.read_parquet('submission.parquet')
pd.testing.assert_frame_equal(roundtrip, submission)

metrics = {
    'experiment': '01_stylometric_fusion', 'seed': SEED, 'n_folds': N_FOLDS,
    'validation': 'StratifiedGroupKFold over prompt_id; fold-fitted vocabularies, IDF, scalers, and SVD',
    'gpu_device_count': int(GPU_COUNT), 'catboost_task_type': cat.get_param('task_type'),
    'n_train': len(train), 'n_test': len(test), 'classes': CLASSES,
    'svm_oof_balanced_accuracy': float(balanced_accuracy_score(y, oof_svm.argmax(axis=1))),
    'catboost_oof_balanced_accuracy': float(balanced_accuracy_score(y, oof_cat.argmax(axis=1))),
    'blend_oof_balanced_accuracy': float(balanced_accuracy_score(y, oof_blend.argmax(axis=1))),
    'catboost_weight': CAT_WEIGHT, 'catboost_final_iterations': final_iterations,
    'blend_candidates': blend_candidates, 'folds': fold_metrics,
    'runtime_seconds': round(time.time() - START_TIME, 2),
    'note': 'The blend weight is selected on these OOF labels; its score is a development estimate.',
}
Path('metrics.json').write_text(json.dumps(metrics, indent=2))
print(json.dumps(metrics, indent=2))
print(submission.head().to_string(index=False))
print('Wrote submission.parquet, metrics.json, OOF.npy, and oof_details.npz.')
```

```text
{
  "experiment": "01_stylometric_fusion",
  "seed": 42,
  "n_folds": 3,
  "validation": "StratifiedGroupKFold over prompt_id; fold-fitted vocabularies, IDF, scalers, and SVD",
  "gpu_device_count": 2,
  "catboost_task_type": "GPU",
  "n_train": 2699,
  "n_test": 3,
  "classes": [
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max"
  ],
  "svm_oof_balanced_accuracy": 0.3363435247327865,
  "catboost_oof_balanced_accuracy": 0.308165548098434,
  "blend_oof_balanced_accuracy": 0.3663236390753169,
  "catboost_weight": 0.2,
  "catboost_final_iterations": 900,
  "blend_candidates": [
    {
      "catboost_weight": 0.0,
      "balanced_accuracy": 0.3363435247327865,
      "selection_objective": 0.3363435247327865
    },
    {
      "catboost_weight": 0.1,
      "balanced_accuracy": 0.35373601789709175,
      "selection_objective": 0.3534360178970917
    },
    {
      "catboost_weight": 0.2,
      "balanced_accuracy": 0.3663236390753169,
      "selection_objective": 0.3657236390753169
    },
    {
      "catboost_weight": 0.3,
      "balanced_accuracy": 0.3604001988565747,
      "selection_objective": 0.3595001988565747
    },
    {
      "catboost_weight": 0.4,
      "balanced_accuracy": 0.3478026348496147,
      "selection_objective": 0.34660263484961473
    }
  ],
  "folds": [
    {
      "fold": 1,
      "train_prompts": 100,
      "valid_prompts": 50,
      "svm_balanced_accuracy": 0.31666666666666665,
      "catboost_balanced_accuracy": 0.2822222222222222,
      "catboost_iterations": 895,
      "seconds": 24.0
    },
    {
      "fold": 2,
      "train_prompts": 100,
      "valid_prompts": 50,
      "svm_balanced_accuracy": 0.3488888888888889,
      "catboost_balanced_accuracy": 0.31555555555555553,
      "catboost_iterations": 900,
      "seconds": 22.77
    },
    {
      "fold": 3,
      "train_prompts": 100,
      "valid_prompts": 50,
      "svm_balanced_accuracy": 0.3435600907029479,
      "catboost_balanced_accuracy": 0.32671201814058953,
      "catboost_iterations": 900,
      "seconds": 22.76
    }
  ],
  "runtime_seconds": 99.39,
  "note": "The blend weight is selected on these OOF labels; its score is a development estimate."
}
          id            model
00353fb1c541    gpt-5.6-terra
005f5a9a6139    gpt-5.6-terra
0062a53d5487 gemini-3.7-flash
Wrote submission.parquet, metrics.json, OOF.npy, and oof_details.npz.
```
