# Name That LLM SVM Frozen Qwen

Source: https://www.kaggle.com/code/hanifnoerrofiq/name-that-llm-svm-frozen-qwen

Public source download: https://www.kaggle.com/kernels/scriptcontent/358515461/download

Captured: 15 October 2026

Notebook Markdown, code cells, and saved textual outputs are reproduced below. Embedded plot/image outputs, where present, remain available on the original notebook page.

## Notebook content

```python
import os
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import gc
import hashlib
import importlib.metadata
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

SEED = 42
OUTER_FOLDS = 5
INNER_FOLDS = 3
RUN_CV = True
RUN_REFERENCE_BASELINE = True
SVM_WEIGHT = 0.5
LAYERS = (17, 20)
LAYER_WEIGHTS = (0.5, 0.5)
QWEN_C = 0.005
MAX_LENGTH = 512
BATCH_SIZE = 8
CHAR_MAX_FEATURES = 300_000
REQUIRE_GPU = True
MODEL_DIR_OVERRIDE = None  # Optional exact local path; never a Hub repository id.
DATA_DIR_OVERRIDE = None
WORK_DIR = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('outputs/svm_qwen')
RESULT_DIR = WORK_DIR / 'svm_qwen_results'
CACHE_DIR = WORK_DIR / 'svm_qwen_cache'
LABELS = np.array(sorted([
    'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra',
    'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash',
    'claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5',
    'claude-sonnet-5', 'qwen3.8-max', 'glm-5.3', 'glm-5.3-flash', 'kimi-k3',
]))
random.seed(SEED)
np.random.seed(SEED)
START = time.monotonic()
```

## Input checks and reproducibility
IDs remain strings. We do not assume a fixed test row count, class distribution,
or one response per model in the hidden test set. Hashes identify the exact data
and model files. No test labels or inferred test prompt clusters are used.

```python
def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def validate_data(train, test):
    for frame, columns in [(train, ['id', 'prompt_id', 'text', 'model']),
                           (test, ['id', 'text'])]:
        if not set(columns).issubset(frame.columns):
            raise ValueError(f'Missing columns: {set(columns) - set(frame.columns)}')
        if frame.empty or frame[columns].isna().any().any():
            raise ValueError('Empty data or null input values')
        if not frame.id.is_unique or not frame.text.str.strip().ne('').all():
            raise ValueError('Duplicate IDs or blank passages')
    if set(train.model) != set(LABELS):
        raise ValueError('Training labels differ from the expected 18 classes')


def grouped_splits(y, groups, n_splits):
    y, groups = np.asarray(y), np.asarray(groups)
    splits = list(GroupKFold(n_splits).split(np.zeros(len(y)), y, groups))
    seen = np.zeros(len(y), dtype=int)
    expected = set(LABELS)
    for fit, valid in splits:
        if set(groups[fit]) & set(groups[valid]):
            raise ValueError('Prompt leakage in split')
        if set(y[fit]) != expected or set(y[valid]) != expected:
            raise ValueError('A split lacks classes; inspect data before proceeding')
        seen[valid] += 1
    if not np.all(seen == 1):
        raise ValueError('Validation folds must partition all rows exactly once')
    return splits


def load_data():
    candidates = ([Path(DATA_DIR_OVERRIDE)] if DATA_DIR_OVERRIDE else [
        Path('/kaggle/input/competitions/name-that-llm'),
        Path('/kaggle/input/name-that-llm'), Path('data/raw'),
    ])
    data_dir = next((p for p in candidates if (p / 'train.csv').is_file()), None)
    if data_dir is None:
        raise FileNotFoundError('Attach the Name That LLM competition or set DATA_DIR_OVERRIDE.')
    train = pd.read_csv(data_dir / 'train.csv', dtype=str)
    test = pd.read_csv(data_dir / 'test.csv', dtype=str)
    validate_data(train, test)
    return data_dir, train, test


def resolve_model_dir():
    if MODEL_DIR_OVERRIDE:
        paths = [Path(MODEL_DIR_OVERRIDE) / 'config.json']
    else:
        paths = list(Path('/kaggle/input').glob('**/config.json'))
    matches = []
    for path in paths:
        try:
            config = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        architecture_ok = (config.get('model_type') == 'qwen3'
                           and config.get('hidden_size') == 2048
                           and config.get('num_hidden_layers') == 28)
        # Shape alone cannot distinguish Base from Instruct: require a named Base path.
        identity = str(path.parent).lower()
        if architecture_ok and ('1.7b-base' in identity or '1.7b_base' in identity):
            matches.append(path.parent)
    if len(matches) != 1:
        raise ValueError(f'Expected one Qwen3-1.7B-Base directory; found {matches}. '
                         'Attach the Base model and set MODEL_DIR_OVERRIDE if needed.')
    path = matches[0]
    if not list(path.glob('*.safetensors')):
        raise FileNotFoundError(f'No safetensors weights in {path}')
    return path


def run_setup():
    if not 0 <= SVM_WEIGHT <= 1 or len(LAYERS) != len(LAYER_WEIGHTS):
        raise ValueError('Invalid ensemble configuration')
    if any(w < 0 for w in LAYER_WEIGHTS) or not np.isclose(sum(LAYER_WEIGHTS), 1):
        raise ValueError('Layer weights must be nonnegative and sum to one')
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    data_dir, train, test = load_data()
    model_dir = resolve_model_dir()
    versions = {p: importlib.metadata.version(p) for p in
                ['numpy', 'pandas', 'scikit-learn', 'torch', 'transformers', 'pyarrow']}
    print('Hashing attached model files for cache identity...', flush=True)
    model_files = {p.name: sha256_file(p) for p in sorted(model_dir.iterdir())
                   if p.is_file() and p.suffix in {'.json', '.safetensors', '.model', '.txt'}}
    model_hash = hashlib.sha256(json.dumps(model_files, sort_keys=True).encode()).hexdigest()
    manifest = dict(seed=SEED, outer_folds=OUTER_FOLDS, inner_folds=INNER_FOLDS,
                    run_cv=RUN_CV, reference_baseline=RUN_REFERENCE_BASELINE,
                    svm_weight=SVM_WEIGHT, layers=list(LAYERS), layer_weights=list(LAYER_WEIGHTS),
                    qwen_c=QWEN_C, max_length=MAX_LENGTH, batch_size=BATCH_SIZE,
                    char_max_features=CHAR_MAX_FEATURES, versions=versions,
                    model_dir=str(model_dir), model_hash=model_hash, model_files=model_files,
                    data_hashes={n: sha256_file(data_dir / n) for n in ['train.csv', 'test.csv']})
    write_json(RESULT_DIR / 'run_manifest.json', manifest)
    print(f'Train: {train.shape}; prompts: {train.prompt_id.nunique()}; test: {test.shape}')
    return train, test, model_dir, manifest
```

## Frozen Qwen representations
Mean-pool hidden states 17 and 20 with the attention mask. No generation, chat
template, gradient updates or batch-dependent fitting is involved. Padding is
excluded. Inputs above 512 tokens are truncated and counted in diagnostics.

On T4 use float16; use bfloat16 on supported GPUs. CUDA OOM halves the batch
size and retries the same rows, failing explicitly if one row still cannot fit.
Cache keys include ordered IDs/texts, all model file hashes, dtype, library
versions and embedding settings, preventing interactive test caches from being
reused for hidden reruns. Cached arrays are checked for shape and finite values.

```python
def text_digest(frame):
    payload = frame[['id', 'text']].to_json(orient='values', force_ascii=False)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def cache_key(frame, manifest, dtype_name):
    settings = dict(text_hash=text_digest(frame), model_hash=manifest['model_hash'],
                    layers=list(LAYERS), max_length=MAX_LENGTH, batch_size=BATCH_SIZE,
                    dtype=dtype_name, versions=manifest['versions'], schema='meanpool-bos-v1')
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def validate_embeddings(array, n_rows, hidden_size=2048):
    if array.shape != (n_rows, len(LAYERS), hidden_size) or not np.isfinite(array).all():
        raise ValueError('Invalid embedding shape or nonfinite embeddings')


def extract_embeddings(frame, model, tokenizer, device, dtype, torch):
    texts = [(tokenizer.bos_token or '') + t for t in frame.text.tolist()]
    lengths = np.array([len(tokenizer(t, add_special_tokens=False)['input_ids']) for t in texts])
    if (lengths == 0).any():
        raise ValueError('Tokenizer produced an empty passage')
    order = np.argsort(lengths, kind='stable')
    result = np.empty((len(frame), len(LAYERS), model.config.hidden_size), dtype=np.float32)
    position, batch_size = 0, BATCH_SIZE
    while position < len(order):
        rows = order[position:position + batch_size]
        encoded = output = mask = pooled = hidden = None
        try:
            encoded = tokenizer([texts[i] for i in rows], return_tensors='pt',
                                padding=True, truncation=True, max_length=MAX_LENGTH,
                                add_special_tokens=False).to(device)
            with torch.inference_mode():
                output = model(**encoded, output_hidden_states=True, use_cache=False, return_dict=True)
                mask = encoded['attention_mask'].unsqueeze(-1)
                for j, layer in enumerate(LAYERS):
                    hidden = output.hidden_states[layer]
                    pooled = (hidden * mask).sum(dim=1, dtype=torch.float32)
                    pooled = pooled / mask.sum(dim=1).clamp(min=1)
                    result[rows, j] = pooled.cpu().numpy()
                    del hidden
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise RuntimeError('A single passage does not fit GPU memory; reduce MAX_LENGTH.') from None
            batch_size = max(1, batch_size // 2)
            print(f'CUDA OOM: retrying rows at position {position} with batch size {batch_size}', flush=True)
            encoded = output = mask = pooled = hidden = None
            gc.collect()
            torch.cuda.empty_cache()
            continue
        finally:
            encoded = output = mask = pooled = hidden = None
        position += len(rows)
        if position % max(1, batch_size * 25) == 0 or position == len(order):
            print(f'Embedded {position}/{len(order)}', flush=True)
    validate_embeddings(result, len(frame), model.config.hidden_size)
    stats = dict(rows=len(frame), truncated_rows=int((lengths > MAX_LENGTH).sum()),
                 max_tokens=int(lengths.max()), final_batch_size=batch_size)
    return result, stats


def prepare_embeddings(train, test, model_dir, manifest):
    import torch
    from transformers import AutoModel, AutoTokenizer
    if REQUIRE_GPU and not torch.cuda.is_available():
        raise RuntimeError('Enable a Kaggle GPU before Run All. No CPU fallback is enabled.')
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    dtype = (torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
             else torch.float16 if torch.cuda.is_available() else torch.float32)
    arrays, pending, diagnostics = {}, {}, {}
    for name, frame in [('train', train), ('test', test)]:
        key = cache_key(frame, manifest, str(dtype))
        path = CACHE_DIR / f'{name}-{key}.npz'
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                if saved['key'].item() != key:
                    raise ValueError('Embedding cache identity mismatch')
                arrays[name] = saved['embeddings']
                diagnostics[name] = json.loads(saved['stats'].item())
            validate_embeddings(arrays[name], len(frame))
            print(f'Validated cached {name} embeddings')
        else:
            pending[name] = (frame, key, path)
    if pending:
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
        tokenizer.padding_side = 'right'
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModel.from_pretrained(str(model_dir), torch_dtype=dtype,
                                         local_files_only=True, trust_remote_code=False,
                                         attn_implementation='sdpa').to(device)
        model.requires_grad_(False)
        model.eval()
        if max(LAYERS) > model.config.num_hidden_layers:
            raise ValueError('Requested layer does not exist')
        try:
            for name, (frame, key, path) in pending.items():
                arrays[name], diagnostics[name] = extract_embeddings(frame, model, tokenizer, device, dtype, torch)
                temporary = path.with_suffix('.tmp.npz')
                np.savez_compressed(temporary, embeddings=arrays[name], key=np.array(key),
                                    stats=np.array(json.dumps(diagnostics[name])))
                temporary.replace(path)
        finally:
            del model, tokenizer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    diagnostics['device'] = device
    diagnostics['dtype'] = str(dtype)
    write_json(RESULT_DIR / 'embedding_diagnostics.json', diagnostics)
    return arrays['train'], arrays['test']
```

## Lexical SVM and embedding heads
The SVM uses case-sensitive character 1–5 grams, word 1–2 grams and style
features. Sigmoid calibration uses three inner prompt-grouped folds, with the
**whole feature pipeline** refitted in each inner fold. The final base SVM is
then refitted on the outer training partition (`ensemble=False`).
Each Qwen layer has its own StandardScaler and regularized logistic head.
Their probabilities are averaged, then mixed 50:50 with the calibrated SVM.
All probability columns are explicitly aligned to the same label order.

```python
class StyleFeatures(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for text in X:
            size, words = len(text), text.split()
            rows.append([
                np.log1p(size), np.log1p(len(words)), text.count('\n') / max(size, 1) * 100,
                text.count('\n\n'), text.count('—'), text.count('–'), text.count(','),
                text.count('.'), text.count(';'), text.count(':'), text.count('"'), text.count("'"),
                text.count('’'), text.count('“'), text.count('*'), text.count('#'), text.count('('),
                text.count('-'), sum(c.isupper() for c in text) / max(size, 1),
                np.mean([len(w) for w in words]) if words else 0,
                len(re.findall(r'[.!?]', text)) / max(len(words), 1),
                text.count('!'), text.count('?'), text.count('…'), text.count('...'),
            ])
        return np.asarray(rows, dtype=np.float64)


def make_svm():
    features = FeatureUnion([
        ('char', TfidfVectorizer(analyzer='char', ngram_range=(1, 5), sublinear_tf=True,
                                 lowercase=False, min_df=2, max_features=CHAR_MAX_FEATURES)),
        ('word', TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, lowercase=False,
                                 min_df=2, token_pattern=r'\S+')),
        ('style', Pipeline([('extract', StyleFeatures()), ('scale', StandardScaler())])),
    ], transformer_weights={'char': 1.0, 'word': 1.0, 'style': 0.3})
    return Pipeline([('features', features), ('svm', LinearSVC(C=1.0, max_iter=5000, random_state=SEED))])


def make_reference():
    return Pipeline([
        ('features', FeatureUnion([
            ('word', TfidfVectorizer(ngram_range=(1, 2), max_features=25000, sublinear_tf=True)),
            ('char', TfidfVectorizer(analyzer='char', ngram_range=(3, 5), max_features=35000, sublinear_tf=True)),
        ])),
        ('classifier', LogisticRegression(C=2.0, max_iter=1000)),
    ])


def aligned_proba(estimator, X):
    classes = list(estimator.classes_)
    if set(classes) != set(LABELS):
        raise ValueError('Classifier missing expected classes')
    proba = estimator.predict_proba(X)[:, [classes.index(label) for label in LABELS]]
    check_proba(proba, len(X))
    return proba


def check_proba(proba, n):
    if proba.shape != (n, len(LABELS)) or not np.isfinite(proba).all():
        raise ValueError('Invalid probability shape or nonfinite values')
    if (proba < 0).any() or not np.allclose(proba.sum(axis=1), 1, atol=1e-5):
        raise ValueError('Invalid probability distribution')


def fit_predict_branches(train, embeddings, texts_to_predict, embeddings_to_predict):
    inner = grouped_splits(train.model, train.prompt_id, INNER_FOLDS)
    svm = CalibratedClassifierCV(estimator=make_svm(), method='sigmoid',
                                 cv=inner, ensemble=False, n_jobs=1)
    svm.fit(train.text, train.model)
    svm_proba = aligned_proba(svm, texts_to_predict)
    del svm
    gc.collect()
    qwen_proba = np.zeros_like(svm_proba)
    for layer_index, weight in enumerate(LAYER_WEIGHTS):
        head = Pipeline([('scale', StandardScaler()),
                         ('classifier', LogisticRegression(C=QWEN_C, max_iter=5000, random_state=SEED))])
        head.fit(embeddings[:, layer_index], train.model)
        qwen_proba += weight * aligned_proba(head, embeddings_to_predict[:, layer_index])
    ensemble = SVM_WEIGHT * svm_proba + (1 - SVM_WEIGHT) * qwen_proba
    for p in [qwen_proba, ensemble]:
        check_proba(p, len(texts_to_predict))
    return {'svm': svm_proba, 'qwen': qwen_proba, 'ensemble': ensemble}
```

## Five-fold prompt-held-out comparison
The original logistic baseline is optionally rerun on exactly the same outer
folds. Historical local baseline: **0.314496 ± 0.015334**. Treat that number as
context, not a result of this notebook. Check paired fold differences below.
Calibration can change SVM accuracy versus the uncalibrated SVM example.
OOF predictions, probabilities, fold membership, per-class recall and confusion
matrices are saved. No branch or blend weight is selected from these scores.

```python
def run_validation(train, embeddings):
    splits = grouped_splits(train.model, train.prompt_id, OUTER_FOLDS)
    names = ['svm', 'qwen', 'ensemble'] + (['reference'] if RUN_REFERENCE_BASELINE else [])
    oof = {name: np.full((len(train), len(LABELS)), np.nan) for name in names}
    fold_ids = np.full(len(train), -1)
    records = []
    for fold, (fit, valid) in enumerate(splits):
        print(f'Outer fold {fold + 1}/{OUTER_FOLDS}: fitting on {len(fit)} rows', flush=True)
        parts = fit_predict_branches(train.iloc[fit].reset_index(drop=True), embeddings[fit],
                                      train.text.iloc[valid], embeddings[valid])
        if RUN_REFERENCE_BASELINE:
            reference = make_reference().fit(train.text.iloc[fit], train.model.iloc[fit])
            parts['reference'] = aligned_proba(reference, train.text.iloc[valid])
            del reference
        fold_ids[valid] = fold
        record = {'fold': fold, 'train_prompts': int(train.prompt_id.iloc[fit].nunique()),
                  'valid_prompts': int(train.prompt_id.iloc[valid].nunique())}
        for name, probability in parts.items():
            oof[name][valid] = probability
            record[name] = float(balanced_accuracy_score(train.model.iloc[valid], LABELS[probability.argmax(1)]))
        records.append(record)
        print(record, flush=True)
        # Fold checkpoints survive a later training/runtime failure.
        write_json(RESULT_DIR / 'fold_metrics.json', records)
        np.savez_compressed(RESULT_DIR / 'oof_partial.npz', labels=LABELS, folds=fold_ids, **oof)
    report, summary = {}, []
    predictions = train[['id', 'prompt_id', 'model']].copy()
    predictions['fold'] = fold_ids
    for name in names:
        check_proba(oof[name], len(train))
        pred = LABELS[oof[name].argmax(1)]
        predictions[f'pred_{name}'] = pred
        scores = [r[name] for r in records]
        row = {'branch': name, 'mean': float(np.mean(scores)), 'std': float(np.std(scores)),
               'oof_balanced_accuracy': float(balanced_accuracy_score(train.model, pred))}
        summary.append(row)
        report[name] = classification_report(train.model, pred, labels=LABELS, output_dict=True, zero_division=0)
        pd.DataFrame(confusion_matrix(train.model, pred, labels=LABELS), index=LABELS,
                     columns=LABELS).to_csv(RESULT_DIR / f'confusion_{name}.csv')
    predictions.to_csv(RESULT_DIR / 'oof.csv', index=False)
    np.savez_compressed(RESULT_DIR / 'oof_probabilities.npz', labels=LABELS, **oof)
    write_json(RESULT_DIR / 'classification_reports.json', report)
    write_json(RESULT_DIR / 'cv_summary.json', summary)
    print(pd.DataFrame(summary).to_string(index=False))
    if RUN_REFERENCE_BASELINE:
        deltas = [r['ensemble'] - r['reference'] for r in records]
        print('Ensemble minus reference by fold:', np.round(deltas, 6))
    return summary
```

## Fit all training rows and write submission
After validation, refit calibration, vocabularies, scalers and heads on all
training data. Predict every actual test row. The submission must pass schema,
ID coverage, label and Parquet read-back checks before it is ready to submit.
`RUN_CV=False` skips diagnostic folds for a later inference run; it does not
skip the inner grouped SVM calibration. Keep all other settings identical.

```python
def validate_submission(submission, test):
    if list(submission.columns) != ['id', 'model'] or submission.isna().any().any():
        raise ValueError('Invalid submission schema or null values')
    if not submission.id.is_unique or len(submission) != len(test):
        raise ValueError('Submission has duplicate IDs or incorrect row count')
    if submission.id.tolist() != test.id.tolist():
        raise ValueError('Submission IDs must match test IDs in input order')
    if not submission.model.isin(LABELS).all():
        raise ValueError('Unknown model prediction')


def fit_and_submit(train, test, train_embeddings, test_embeddings):
    probabilities = fit_predict_branches(train, train_embeddings, test.text, test_embeddings)
    np.savez_compressed(RESULT_DIR / 'test_probabilities.npz', labels=LABELS,
                        ids=test.id.to_numpy(dtype=str), **probabilities)
    submission = pd.DataFrame({'id': test.id, 'model': LABELS[probabilities['ensemble'].argmax(1)]})
    validate_submission(submission, test)
    path = WORK_DIR / 'submission.parquet'
    submission.to_parquet(path, index=False)
    validate_submission(pd.read_parquet(path), test)
    write_json(RESULT_DIR / 'submission_check.json', {'rows': len(submission),
                'sha256': sha256_file(path), 'elapsed_seconds': time.monotonic() - START})
    print(f'Validated {len(submission)} rows: {path}', flush=True)
    return submission
```

```python
def main():
    train, test, model_dir, manifest = run_setup()
    train_embeddings, test_embeddings = prepare_embeddings(train, test, model_dir, manifest)
    if RUN_CV:
        run_validation(train, train_embeddings)
    return fit_and_submit(train, test, train_embeddings, test_embeddings)


if __name__ == '__main__':
    submission = main()
    print(submission.head().to_string(index=False))
```

```text
Hashing attached model files for cache identity...
Train: (2699, 4); prompts: 150; test: (3, 2)
```

```text
[transformers] `torch_dtype` is deprecated! Use `dtype` instead!
```

```text
Loading weights:   0%|          | 0/310 [00:00<?, ?it/s]
```

```text
Embedded 200/2699
Embedded 400/2699
Embedded 600/2699
Embedded 800/2699
Embedded 1000/2699
Embedded 1200/2699
Embedded 1400/2699
Embedded 1600/2699
Embedded 1800/2699
Embedded 2000/2699
Embedded 2200/2699
Embedded 2400/2699
Embedded 2600/2699
Embedded 2699/2699
Embedded 3/3
Outer fold 1/5: fitting on 2159 rows
{'fold': 0, 'train_prompts': 120, 'valid_prompts': 30, 'svm': 0.3722222222222222, 'qwen': 0.3777777777777778, 'ensemble': 0.4185185185185185, 'reference': 0.3}
Outer fold 2/5: fitting on 2159 rows
{'fold': 1, 'train_prompts': 120, 'valid_prompts': 30, 'svm': 0.3462962962962963, 'qwen': 0.38518518518518513, 'ensemble': 0.43518518518518523, 'reference': 0.3055555555555556}
Outer fold 3/5: fitting on 2159 rows
{'fold': 2, 'train_prompts': 120, 'valid_prompts': 30, 'svm': 0.3907407407407407, 'qwen': 0.3925925925925926, 'ensemble': 0.43333333333333335, 'reference': 0.3203703703703703}
Outer fold 4/5: fitting on 2159 rows
{'fold': 3, 'train_prompts': 120, 'valid_prompts': 30, 'svm': 0.38888888888888895, 'qwen': 0.3814814814814815, 'ensemble': 0.44814814814814813, 'reference': 0.3333333333333333}
Outer fold 5/5: fitting on 2160 rows
{'fold': 4, 'train_prompts': 120, 'valid_prompts': 30, 'svm': 0.3614303959131545, 'qwen': 0.41519795657726694, 'ensemble': 0.4355683269476373, 'reference': 0.3242656449553001}
   branch     mean      std  oof_balanced_accuracy
      svm 0.371916 0.016786               0.371892
     qwen 0.390447 0.013310               0.390418
 ensemble 0.434151 0.009424               0.434114
reference 0.316705 0.012251               0.316699
Ensemble minus reference by fold: [0.118519 0.12963  0.112963 0.114815 0.111303]
Validated 3 rows: /kaggle/working/submission.parquet
          id                  model
00353fb1c541        claude-opus-4-8
005f5a9a6139          gpt-5.6-terra
0062a53d5487 gemini-3.1-pro-preview
```
