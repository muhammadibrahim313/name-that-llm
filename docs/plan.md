# Name That LLM: plan and experiment log

Goal: finish top of the private leaderboard. Final submission deadline **2027-01-13** (entry/merge deadline 2027-01-06).

## Competition facts that drive decisions

- 18-way classification of single passages (40–250 words). Metric: **balanced accuracy** (mean per-model recall).
- Train: 2,699 passages = 150 prompts × 18 models (prompt with 17: one `claude-fable-5` missing). One passage per (prompt, model).
- Hidden test: ~4,000 passages from **prompts not in train**. Per-model counts are unequal, and the model mix differs between public (40%) and private (60%).
- Code competition: notebook writes `submission.parquet`, internet off, ≤ 9 h CPU or GPU (T4 ×2). 5 submissions/day, 2 final picks.
- External data and models allowed if public and reasonably cheap. Hand-labelling test data is forbidden. Competition data must not be shared outside the team.

## What public work shows (prompt-grouped 5-fold CV → public LB)

| Approach | CV | LB |
|---|---|---|
| TF-IDF word+char → LogReg (starter) | 0.315 | 0.322 |
| TF-IDF → LogReg C=20 (fingerprint EDA) | 0.356 | 0.347 |
| char 1–5 + word + style → LinearSVC | 0.369 | 0.357 |
| SVM + GPU CatBoost on style features (3-fold) | 0.366 | 0.362 |
| UltraBERT-380M fine-tune, 5 folds | 0.408 | 0.392 |
| TF-IDF LogReg + frozen Qwen3-1.7B-Base L17/L20 mean-pool → LogReg, log-prob blend | 0.431 | 0.414 |
| Calibrated SVM + frozen Qwen3-1.7B-Base L17/L20 heads, 50/50 | **0.434** | **0.429** |

Leaderboard on 2026-10-15: #1 0.473, #3 0.460, gold cutoff ≈ 0.433, 92 teams. Prompt-grouped CV tracks LB within about 0.01–0.02, so CV is trustworthy. Random-split CV is wrong for this task.

## Data insights

- **Lab is easy, sibling is hard.** Lab-level accuracy ≈ 71%. Almost all errors are within a lab: gpt-5.6 luna/sol/terra, gemini 3.6/3.7/3.8 flash, and the Claude family. `claude-fable-5` (≈ 10% recall) is often confused with GLM.
- Typography is a strong lab signal: curly `’` never appears in Claude or GLM text; Gemini and Qwen almost never use `—`; Gemini rarely uses colons; curly `“` appears only in GPT and Kimi.
- Easiest models: gemini-3.1-pro (≈ 74%), claude-opus-5 (≈ 70%), gpt-6-astra (≈ 66%). Hardest: claude-fable-5, glm-5.3-flash, gpt-5.6-sol, claude-opus-4-8, glm-5.3.
- Prompts are specific pop-science and creative topics (e.g. Jevons paradox, Stern–Gerlach), with a random target length per generation. Reconstructed prompts: dataset `pjmathematician/ntl-train-prompts-reconstructed`.

## Biggest levers (ordered by expected value)

1. **Use test prompt structure (transductive inference).** Test passages from one prompt share a very specific topic, so they cluster cleanly. Within a cluster:
   (a) **prompt-centering**: subtract the cluster mean of the features so topic cancels and only style remains (train side: center within `prompt_id`);
   (b) **assignment**: each model answers a prompt at most once, so solve a per-cluster matching (Hungarian, rectangular) over log-probabilities instead of taking an independent argmax.
   No public notebook does this yet; notebook 09 has an untested centering switch. Validate on CV by hiding `prompt_id`, clustering validation passages, and randomly dropping models per prompt to mimic unequal test counts.
2. **Stronger frozen LLM features.** Qwen3-1.7B alone reaches CV 0.39. Try larger models (Qwen3-4B/8B, Gemma, Llama) across more layers, plus token log-prob/surprisal statistics. 4k test passages are cheap to embed on T4 ×2.
3. **Fine-tuning** (LoRA on a decoder LLM, or encoders like UltraBERT/DeBERTa), then ensemble with the sparse models.
4. **Hierarchical heads**: lab first, then a dedicated sibling classifier per lab, trained on within-lab contrast.
5. **More training data**: generate passages from the same 18 models with prompts in the host's style. Likely large gains but costs API money; check the "reasonable cost" external-data rule first.

## Workflow

- Develop and run CPU experiments locally (M1 Max), with fixed prompt-grouped folds and saved out-of-fold predictions for every experiment.
- GPU work runs as Kaggle notebooks under `kaggle/<kernel>/`, pushed with the Kaggle CLI (T4 ×2, internet off). Every submission notebook must also run end to end on the 3-row interactive test.
- Keep CV and LB for every submission in the log below. Final picks: one safe, one aggressive.

## Folder layout

| Path | Contents |
|---|---|
| `about competition/`, `notebooks/` | Archived competition pages and public notebooks (reference only) |
| `data/` | Competition files (never committed) |
| `src/` | Shared code: data loading, folds, features, metrics, assignment |
| `experiments/expNNN_name/` | One experiment each: script, `results.json`, OOF probabilities |
| `kaggle/<kernel>/` | Notebooks pushed to Kaggle, with `kernel-metadata.json` |
| `external/` | External datasets and model weights (never committed) |

## Experiment log

| ID | Date | Description | CV (5-fold grouped) | LB | Notes |
|---|---|---|---|---|---|
| V1 | 2026-10-15 | Calibrated SVM + frozen Qwen3-1.7B L17/L20, probability average | 0.4352 (svm 0.372, qwen 0.392) | **0.429** | Kaggle T4×2, 9 min. Log-prob average scores 0.4452 on the same OOF |
| exp001 | 2026-10-15 | Per-prompt joint assignment on V1 OOF (geometric blend) | argmax 0.447 → **0.548** | — | Simulated test: TF-IDF topic clusters (cut 0.9, ARI 0.95) + 0–60% of each model's passages dropped. Oracle groups, all models: 0.642. Hungarian > Sinkhorn on blended probabilities |
| V2 | 2026-10-15 | V1 + log-prob blend + topic clustering + Hungarian assignment per cluster | 0.445 base, ≈ 0.548 simulated | pending | |
| exp002 | 2026-10-15 | Prompt-centred Qwen embeddings (subtract group mean), single-layer head | L17: 0.380 → 0.511 | — | Groups = recovered clusters on val (true prompts 0.525). All models present per group |
| exp003 | 2026-10-15 | Full sim: centred Qwen L14/17/20/22 (C=0.002) + SVM, log blend, assignment | **0.592** (vs V2 0.549) | — | Unequal counts + clusters from text. Train-side model dropout hurts (0.562). SVM score-centring hurts. Small-cluster fallback ≈ neutral |
| V3 | 2026-10-15 | V2 with prompt-centred Qwen heads (L14/17/20/22), plain fallback for clusters < 3 | ≈ 0.59 simulated | pending | |
