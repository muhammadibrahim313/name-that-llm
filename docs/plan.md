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
| V2 | 2026-10-15 | V1 + log-prob blend + topic clustering + Hungarian assignment per cluster | 0.445 base, ≈ 0.548 simulated | 0.427 | Assignment did not transfer |
| V2b | 2026-10-15 | V2 without assignment (log-prob blend argmax only) | 0.4452 | 0.430 | Log blend ≈ +0.001 on LB (CV said +0.010). Assignment ≈ −0.003 |
| exp002 | 2026-10-15 | Prompt-centred Qwen embeddings (subtract group mean), single-layer head | L17: 0.380 → 0.511 | — | Groups = recovered clusters on val (true prompts 0.525). All models present per group |
| exp003 | 2026-10-15 | Full sim: centred Qwen L14/17/20/22 (C=0.002) + SVM, log blend, assignment | **0.592** (vs V2 0.549) | — | Unequal counts + clusters from text. Train-side model dropout hurts (0.562). SVM score-centring hurts. Small-cluster fallback ≈ neutral |
| V3 | 2026-10-15 | V2 with prompt-centred Qwen heads (L14/17/20/22), plain fallback for clusters < 3 | 0.533 full coverage, ≈ 0.59 sim | **0.444** | Centring transfers but at ~+1.7, not +4–10 |
| exp004 | 2026-10-15 | Assignment with k passages per prompt | k=2: +0.5, k=12: +9 | — | Assignment never hurts on train-like prompts |
| exp003-k | 2026-10-15 | Centring gain vs passages per prompt k | k=2: −0.3, k=3: +2.1, k=4: +4.3 | — | LB gains match k ≈ 2–3 → test likely has ~1,300–2,000 prompts with few passages each |
| exp005 | 2026-10-15 | Project out topic subspace (PCs of train prompt means) per passage | blend 0.444 → ≤ 0.443 | — | Does not help; dropped |

| exp003-tk | 2026-10-15 | Train centring within random chunks matching small test groups | k=2: 0.435 → 0.461, k=3: 0.478 → 0.492 | — | Mixed chunk sizes 2/3/4/6: 0.456 / 0.487 / 0.517 at k = 2 / 3 / 6. Assignment adds nothing at small k |
| V4 | 2026-10-15 | V3 with mixed-chunk centring, centring from cluster size 2, no assignment | groups-of-3 0.492 | not submitted | Superseded by V5 (one submission left that day) |
| exp006 | 2026-10-15 | Per-layer plain heads, Qwen3 1.7B / 4B / 8B Base | top-4 layers: 0.384 / 0.441 / **0.446**; + SVM: 0.439 / 0.453 / **0.463** | — | Early layers (4–8) are strongest for 4B/8B. Best 8B layers 4/6/8/22. 4B+8B adds little |
| exp007 | 2026-10-15 | 8B plain + chunk-centred heads, k-per-prompt sim | k=2: plain+SVM 0.451 → **three-way 0.500**; k=3: 0.482 → **0.510** | — | Three-way log blend 0.4 SVM + 0.3 plain + 0.3 centred. Centred alone is weak at k=2 but complements plain |
| V5 | 2026-10-15 | SVM + Qwen3-8B plain + chunk-centred heads (L4/6/8/22), three-way blend | plain 0.463, groups-of-3 0.513 | **0.475** | #3 public LB on 2026-10-15 (leader 0.512). 8B split across both T4s; interactive run 30 min |

### Top public notebooks (read 2026-10-16; LB top 0.539, best public notebook ≈ 0.522)

Downloaded to `external/public_nb/` with `kaggle kernels pull`. What they add on top of V5:

- **Stronger frozen backbones**: Qwen3.5-9B (dataset `bbucxi/qwen35-9b-safetensors`, layers 2–6 and 17–19), Gemma-4-12B (Kaggle model `google/gemma-4/transformers/gemma-4-12b/2`), Qwen3-14B-Base (layers 4/6/8/24).
- **Pooling without position 0**: the first token is an attention sink with huge activations. V5 still includes it.
- **Token-std pooling** alongside the mean, at a few layers.
- **LoRA fine-tune of Qwen3-8B-Base** (`ahmedberatozer/ntl-code`): first 24 layers, r=16, all linear projections, mean-pool layers 2–24 with LayerNorm per layer, 3 epochs, lr 1e-4, max_len 448, plus a second group-centred head. It gets the largest blend weight (≈ 0.4).
- **Test-time standardisation**: StandardScaler fitted on the test features.
- **Logit exclusion** inside topic groups: z − 0.2 × (mean of the group-mates' z). Groups come from Qwen3-Embedding-0.6B, cosine > 0.92, capped at size 6.
- 4-view TF-IDF LR (char 3–5, word 1–3, word-shape text, function-word text), stylometry LR + LightGBM, DeBERTa/RoBERTa frozen features, UltraBERT 5-fold (fixed 15%).
- `lightningv08` (0.516) and others reuse V5's text/style branch.

### Discussions (all 12 threads with every reply, read 2026-10-16)

Full text: `about competition/discussions_2026-10-16/all_threads.md` (raw JSON next to it; fetched with `kaggle competitions topics list` + `kaggle competitions topic-messages <id> -n -1`). No host or staff replies to any rules question yet.

- **External 18-model corpus** (`olegzholobov/name-that-llm-response-corpus`, thread 749629): 135k answers scraped from public HF datasets, GitHub eval logs, benchmarks (Speechmap, EQ-Bench, Artificial Analysis…), labelled by source metadata, not authenticated. The 40–250-word view has 24,015 answers, but it is very unlike train: 94% are multi-paragraph/markdown chat answers (math, refusals, multi-turn), vs 100% single paragraphs in train; Gemini Flash 3.6/3.7/3.8 have only 83/77/71 answers, opus-4-6 has 4,911. A separate "Luna quarantine" has 75k gpt-5.6-luna answers with weak labels. Licenses are mixed (some unknown or non-commercial), which matters for prize eligibility (winners open-source). Downloaded the short view to `external/ext_corpus/`. **exp014: it hurts.** Char+word TF-IDF LinearSVC, prompt-grouped 5-fold: train only 0.311; + all 24k flattened external answers 0.252 (row weight 1) / 0.284 (weight 0.3); + the 1,391 one-paragraph answers 0.278. The domain gap outweighs the extra volume for text models; an LLM-feature or LoRA test would cost GPU time and is low priority.
- **Reconstructed prompts** (`pjmathematician/ntl-train-prompts-reconstructed`, thread 749455): Claude-inferred instruction per train prompt_id. Prompts are pop-science "explain X vividly" (85 explain, 45 describe, 10 argue, 8 story), physics/biology/philosophy heavy, style modifiers ("vivid", "poetic", "everyday analogy"), always one paragraph, random target length 40–250. Useful as a template if we ever generate in-domain data.
- **Paid API data** (threads 749447 "pay to win", 749545, 749613, 749664): the most-voted thread. Unanswered whether paid-API or Kaggle Benchmarks ($100/month credits) generations are allowed or must be published. Several people say the competition becomes "a LoRA tuning assignment" without it. Still the user's call; wait for a host answer.
- **Prompt-grouped CV** (thread 749593): random K-fold gives 0.217 vs grouped 0.369 for the same TF-IDF model (LB 0.355), matching what we use. Lab-level accuracy 0.587; Gemini Flash models confuse each other most; both GLMs are most often called claude-opus-5.
- Also: PersonalLLM dataset (old 2024 models, no replies), ModernBERT-based "Laya" fine-tunes lose to Qwen-based models (thread 749832). The rest is chatter.

### Compute options (discussed 2026-10-15)

- Mac M1 Max (32 GB): CPU experiments on cached embeddings only.
- Kaggle T4 ×2 (2 × 16 GB): the submission hardware. Fits ≤ 14B fp16 (split across GPUs), ~32B in 4-bit.
- Kaggle RTX 6000 Blackwell (~96 GB, user's "Upgrade accelerator"): open question whether it can be the accelerator for a name-that-llm submission. If yes: 32B fp16, 70B 8-bit and gpt-oss-120b become possible. If no: use it for LoRA training and model scouting, then deploy what fits T4 ×2.
- Internet-off: prefer Kaggle Models (gpt-oss-20b/120b, Gemma 3/4, GLM-4, Moonlight-16B, all Qwen3 sizes). Otherwise download in an internet-on notebook without the competition attached, save to /kaggle/working (≤ 20 GB) or upload as a Kaggle Model/Dataset, and attach as an input.
- Ideas ranked: (1) LoRA fine-tuning of 8B/9B; (2) "lab-sibling" open models (gpt-oss for OpenAI, Gemma for Google, GLM, Qwen, Moonlight/Kimi) used for features and token log-prob features; (3) extra data from the 18 APIs (budget is the user's call).

### 2026-10-16 experiments

| ID | Description | Result |
|---|---|---|
| exp008 | Test-time standardisation of plain-head features; logit exclusion within groups (V5 setup, k-sim) | Test-std: plain +0.9/+1.0, three-way +0.5/+0.5 at k=2/3. Exclusion: noise (α 0.1 ±0.4), harmful at α ≥ 0.2 |
| exp009 | 4-view TF-IDF LR vs V1 SVM | tfidf4 0.385 (C=20) / 0.389 (C=50) vs SVM 0.372; with Qwen: +0.3 only |
| exp010 | Per-layer scan, ntl-embed2 features (position 0 excluded), plain heads, train scaler / test-std | Best single layers (test-std): Gemma-4-12B L32 0.435, Qwen3-8B L8 0.432, Qwen3-14B L4 0.430, Qwen3.5-9B L18 0.425. Position-0 exclusion ≈ neutral for 8B. Token-std views weak (0.26–0.38) |
| exp011 | Multi-backbone blend in k-sim (top-4 views per backbone, plain test-std + chunk-centred) | Top-4 plain: Qwen3.5 0.468, Gemma 0.465, 8B 0.464, 14B 0.461. SVM + Qwen3.5 (equal) k=2/3 0.532/0.529 vs V5 0.500/0.510. All 4 backbones + text, tuned: **0.528 / 0.542** (mean 0.535; 2 backbones gave 0.5345) |
| exp012 | LoRA Qwen3-8B (ntl-lora: first 24 layers, r=16 all linears, LayerNorm-pooled layers 2-24, 3 epochs, 33 min/fold on one T4) | Fold-0 holdout alone **0.485** (ep 0.315 → 0.424 → 0.485, still rising). In the V5 v2 blend on fold 0: full coverage 0.469 → 0.507 (w=2); k-sim (20 pools) k=2 0.514 → 0.542, k=3 0.528 → 0.527 (w=2-3). The 3-pool version was pure noise |
| V5 v2 | Public kernel version 2: 4 backbones + SVM + tfidf4, test-std, exp011 weights | k-sim 0.528 / 0.542; Kaggle run 34 min on the 3-row test; LB pending |
| exp012c | ntl-lora v2, fold 0: 5 epochs; seed 7 (3 epochs) | 5 epochs overfit: holdout 0.269 → 0.365 → 0.439 → **0.463** → 0.456, nll worse (2.10 vs 1.53). Seed 7: 0.463 (seed 42: 0.485); averaged 0.489, argmax agreement only 75%. In the blend (20 pools, plain+centred, w 2-3): s42 0.542/0.527, s7 0.526/0.526 (best w=1: 0.532/0.528), average 0.537/0.529 → seed ensemble ≈ +0.3 over the expected single seed, mostly variance reduction. LoRA adds nothing at k=3 in every variant |
| V5 v3 | Version 2 + LoRA trained in-notebook (weight 2.5) | Kaggle run 74 min on the 3-row test (LoRA 3 epochs on all 2,699 rows: 42 min, loss 2.94 → 1.56 → 0.58), no branch failed; submitted 02:17 UTC (ref 57251506): **LB 0.519** (v1 0.475; best public notebook 0.522, top 0.539) |
| V5 v4 | Version 3 with two LoRA seeds (42, 7) trained in parallel threads, one per T4, log-probs averaged | Kaggle run 79 min on the 3-row test (both seeds trained together in 45 min; seed-42 losses match v3), no branch failed; LB pending |
| V5 v2 | (ablation of v3 without LoRA) | submitted 04:29 UTC (ref 57254832): **LB 0.494** → the LoRA adds **+2.5** on LB (sim: +2.8 at k=2, 0 at k=3). Sim-to-LB gap ≈ 3-4 points |
| exp013 | ntl-lora v3, fold 0: LoRA on Gemma-4-12B (depth 24) and Qwen3-14B-Base (depth 16), vocab trimmed (262k → 20k / 152k → 18k ids; 10.4 / 10.1 GiB after load; 44 / 40 min per fold) | Gemma **0.472** (nll 1.53), 14B 0.432. Argmax agreement Gemma vs Qwen LoRAs 0.62-0.64 (Qwen pairs 0.72-0.77). LoRA-only ensembles: s42+s7+gem 0.498, +q14 0.483. Blend (20 pools, plain+centred) k=2/k=3: s42+s7 0.537/0.529; ((s42+s7)/2+gem)/2 at w=3 **0.556/0.531** (w=4 0.553/0.532); (s42+s7+gem)/3 w=3 0.556/0.531; gem alone w=4 0.551/0.528 |
| V5 v4 LB | submitted 05:49 UTC (ref 57256985) | **LB 0.517** (v3 0.519): seed averaging is within LB noise (±1 point on ~1,600 public rows), as expected |
| exp014 | External corpus as extra training data (text probe) | Hurts: 0.311 → 0.252 / 0.284 / 0.278 (see Discussions) |
| exp015 | Sinkhorn class balancing of the final posterior (lucasboesen 0.541 notebook, alpha 0.5) | Not for us. Fold-0 pools of 30-90 rows: −0.4 to −4 points (pools are unbalanced); fold 0 all 18/prompt: a=1 +1.3. 150-prompt pools without LoRA (300/450 rows): k=2 −0.1..−0.5, k=3 −0.4..+0.4; full coverage −0.1..−0.4. Test-std already removes the shift |
| exp016 | Exact distinct-author marginals in TF-IDF clusters of 2-6 (kirilltym DP, used by the public 0.532), posterior at temperature T | Small gain: T=0.25 k=1/2/3/4: −0.1 / +0.2 / +0.7 / +1.4 (T=0.1: −0.5 / +0.4 / +0.8 / +1.9). With true groups at T=0.25: 0 / +0.1 / +1.0 / +2.0 |
| exp017 | Frozen bidirectional encoders (weights from lucasboesen kernel outputs; ntl-encoders kernel, 2 min each for train on a T4, fp32), mean/style pooling, plain test-std + centred heads | Best views (5-fold OOF, C=0.005): DeBERTa-v3-large mean23 **0.455** / style24 0.451 (two views 0.464); desklib style23 0.431; ELECTRA-large mean23 0.422. Full coverage frozen+text blend 0.491 → 0.515 (+DeBERTa w=2) / 0.518 (all three w=1). Fold-0 k-sim with LoRA + exact decoding, mean of k=1-4: none 0.528; DeBERTa plain 2 / centred 1 **0.542** (0.502/0.560/0.556/0.550); + ELECTRA 0.539-0.540; all three 0.535-0.539 |
| V5 v5 | v4 + Gemma-4-12B LoRA (seed 42), runs scheduled on a T4 pool; LoRA branch = gem 1/2 + q8 seeds 1/4 each, weight 3 | Kaggle run 125 min on the 3-row test (frozen 30 min; LoRA 91 min: Gemma on cuda:0 53 min at 10.4 GiB, Qwen seeds back to back on cuda:1, 45 min each at 8.9 GiB), 3 of 3 runs, no branch failed; hidden run ≈ 3.1 h; submitted (ref 57263126): **LB 0.519** (= v3; the Gemma LoRA's simulated +1.5-2 did not show on the public LB, within its ±1.2 noise) |
| V5 v6 | v5 + DeBERTa-v3-large (plain 2, centred 1, C 0.005) + exact distinct-author decoding (T 0.25, groups 2-6) | Kaggle run 121 min on the 3-row test (DeBERTa 3 min), no branch failed; submitted 2026-10-17 03:59 UTC (ref 57294231): **LB 0.516**. v3 → v6 = 0.519 / 0.517 / 0.519 / 0.516: seeds, Gemma LoRA, DeBERTa and decoding together predicted ≈ +3-4 in the fold-0 sim and gave −0.3. Suspect: 30-prompt sim pools have far cleaner topic clusters than a ~1,500-prompt test (exp018 150-prompt pools test this) |

### 2026-10-17 experiments

| ID | Description | Result |
|---|---|---|
| exp018 | Five-fold k-sim: centred heads refitted per fold, 10 pools per fold and k, every component cached in `pools.pkl`; scored with exact decoding. ntl-lora v4 trains the q8 (seed 42) and Gemma LoRAs on folds 1-4 (queues of 4 jobs per T4) | Fold 0 only, new pool seeds: V6 blend k=1-4 0.471/0.539/0.563/0.554 (mean 0.532; exp017's seeds gave 0.542); without LoRA 0.532 (+0.0), q8-only LoRA 0.531. Fold-0 sims cannot see a +2.5 LB effect; folds 1-4 pending |
| exp019 | Within-family specialist heads (GLM pair, GPT ×5, Gemini ×4, Claude ×5, Claude+GLM) on the frozen views, re-ranking inside the family with the family mass kept | No gain: full-coverage plain blend 0.5145 → 0.511-0.516 for every family, C and weight. Same features, same information. Weakest recalls: Fable 0.23, glm-5.3-flash 0.27, glm-5.3 0.29, gpt-5.6-sol 0.33, gemini-3.7-flash 0.40 (confusions stay inside families; Fable also goes to glm-5.3) |
| exp019b | Surface statistics LR (log length, words per sentence, punctuation rates/presence, 39 features) | Alone 0.272; added to the full-coverage plain blend at w 0.5-1: 0.5145 → 0.518-0.520. Five-fold k-sim (no LoRA) at w 0.5: +0.3 (30-prompt pools) / +0.2 (150-prompt pools). Small |
| exp018b | Five-fold k-sim without LoRA, 30-prompt pools (5 folds × 10 per k) and 150-prompt pools (10 per k) | Cluster ARI vs true prompts at k=2/3/4: 0.91-0.97 (30 prompts) vs 0.85/0.91/0.92 (150). V6 blend without LoRA k2/k3 mean 0.555 / 0.564. DeBERTa +2.0/+1.9, centred heads +3.0/+3.1, decoding +0.1/+0.2 (30/150 prompts). At k=1 with 150 prompts false merges cost centring 1.4. So cluster quality does not explain the flat LB |
| exp018c | ntl-lora v4: q8 (seed 42) and Gemma LoRAs on folds 1-4 (4 jobs queued per T4, 39-45 min each, 2.6 h total) → LoRA holdouts for all 150 prompts; five-fold + 150-prompt k-sim of the V5 versions | Holdouts q8 0.485/0.467/0.489/0.487/0.476 (mean 0.481), Gemma 0.472/0.472/0.469/0.476/0.454 (0.469). k23 (30-prompt / 150-prompt pools): v2-like 0.533/0.544 (LB 0.494), v3-like 0.537/0.540 (LB **0.519**), v5 0.548/0.547 (LB 0.519), v6 0.562/0.567 (LB 0.516). **The sim does not track our LB**: LoRA +0.4 sim vs +2.5 LB; v4-v6 +2.4 sim vs −0.3 LB. Estimated LB noise of a version-to-version difference ≈ ±0.8 (≈ 150-200 rows where only one is right × 1/1600). In the blend Gemma LoRA ≥ q8 LoRA (gemma 3 only 0.561/0.567, q8 3 only 0.555/0.558); lora 1+1 0.562/0.571 vs v6's 1.5+1.5 0.562/0.567 |
| exp019c | Punctuation rules (lightningv08 0.551): curly quotes → not Claude/GLM (train: 0 of 1,049 Claude/GLM passages; API Claude 1 of 4,998), ≥2 em dashes → not Gemini (1 of 600) | Our blend breaks them on 7 of ~1,150 such passages; log penalty 2: +0.2-0.3 in the five-fold k-sim. Free; used in ntl-combo |
| combo | ntl-combo v3 (v1 failed in the combine cell: object-dtype ids; v2 stopped while queued): ntl-v6 reference LOGIT + 0.5 × log_softmax(0.25 × our V5 v6 blend), punctuation rules, Sinkhorn 0.5, Claude gate. Commit run: ref 32 min, ours 116 min (3 test rows); hidden-test estimate ≈ 4.5 h | **LB 0.546** (reference alone 0.552, ours 0.516): adding our blend at BETA 0.5 did not help (−0.6, inside the ±0.8 noise). Our members need to enter the reference blend through its own OOF weight fit instead of a fixed BETA |
| exp020 | ntl-lora v5: q8 and Gemma LoRAs (fold 0) with a 5-way Claude aux head trained on the public Claude API passages (seyitkaangunes, 1,500 of 4,998 sampled per epoch, aux weight 1) | Holdout bacc q8 0.485 → 0.480 (gated 0.483), Gemma 0.472 → 0.476 (gated 0.480). Claude-class mean recall q8 0.52 → 0.57 gated (Fable 0.23 → 0.37) but non-Claude −0.02; Gemma flat (Fable 0.27 → 0.13). Fold-0 k-sim k23: plain 0.551, aux both 0.550, aux q8 0.555, plain+aux 4 adapters 0.557 (seed averaging). **Neutral; not pursued** |

### Public state, 2026-10-17 (LB top 0.592, 0.585, 0.569; nine teams ≥ 0.555)

- All top public notebooks are one lineage: Lucas Boesen's LoRA x Adaptive Centering (0.541 → 0.547 → 0.549) → zbigniewkirchner/ntl-v6 (**0.552**: own Qwen3-8B LoRA with a 5-way Claude head + Claude gates) → lightningv08 0.551 (+ TabPFN on PCA features, punctuation rules), kirilltym 0.55 (cluster-cohesion-weighted centring). Code in `external/public_nb/`.
- Their recipe vs ours: LoRA checkpoints trained offline in separate kernels and loaded for inference (3 Qwen3-8B LoRAs, 5-fold OOF available for weight fitting); learned token-attention heads on frozen Qwen3.5-9B L18 and DeBERTa L23 token states; UltraBERT 5-fold; frozen encoders; LLM heads mainly as centred twins (adaptive centring, "add" mode, clusters from TF-IDF + GLM-4-9B L24 cosine, sizes 2-18); Sinkhorn alpha 0.5; weights by L-BFGS on 5-fold OOF, chosen on a pooled 150-prompt sim with 1-8 passages per prompt that they say tracks their LB within 0.2-0.4 points. Runtime ≈ 1.5 h.
- **Extra API data exists publicly**: `seyitkaangunes/ntl-extra-api-passages` (CC BY 4.0): 4,998 passages from the official Claude API, 1,000 new prompts × the 5 Claude labels, lengths drawn from the train distribution, filtered against train topics. Style SVC 0.372 → 0.388 (Fable recall 0.10 → 0.20). Other providers "planned". zbigniewkirchner's LoRA with an auxiliary Claude head on it: 0.456 → 0.484 (0.493 gated) on the public LoRA's validation rows.
- **ntl-combo** (private kernel, v1 pushed 2026-10-17): the 0.552 notebook unchanged (saves its raw `LOGIT` and Claude-gate scores) + our V5 v6 pipeline, run back to back as scripts; final = their LOGIT + 0.5 × log_softmax(0.25 × our blend) + punctuation rules, then their Sinkhorn and Claude gate. Builder: `scripts/build_combo.py`.

### Public state, 2026-10-24 (LB top 0.703, 0.688, 0.674; a dozen teams ≥ 0.664)

- New lineage on top: Nishant Dahal's *Two-stage LoRA, part two* (0.620: n-gram SVC on a 76k public passage pool, Qwen3-14B and Qwen2.5-14B LoRAs, DeBERTa-v3-large) → fleongg *Part Two Complement* (0.636: + 15% of the old 0.55x stack as a "comp stack" + 10% ATLAS source-likelihood on uncertain rows) → kirilltym 0.639 (+ 10% "Night24" spectral readouts trained with 4,404 synthetic passages) → top public: maverickss26 v2 (0.639 stack with comp 0.25, ATLAS margin 0.40, Claude gate), romantamrazov *Who am I?* (0.639 + 5-fold UltraBERT consensus re-rank of uncertain rows), mtoshidesu (speed/OOM changes). lightningv08 0.637 adds an independently trained full-text Qwen3.8-27B classifier at 5%. Code in `external/public_nb/2026-10-24/`.
- All of them write a placeholder on the 3-row public test (`PUBLIC_PREVIEW`), so commit runs take minutes and the full pipeline only runs at scoring time (lightningv08's does not: full commit run).
- Kaggle allows only 2 concurrent batch GPU sessions per account.

| Submitted 2026-10-24 | Kernel | LB |
|---|---|---|
| maverickss26 v2 fork | `qasminumber/ntl-pub-maverick-v2` v1 | 0.620 |
| romantamrazov *Who am I?* fork | `qasminumber/ntl-pub-whoami` v1 | **0.639** |
| mtoshidesu fork | `qasminumber/ntl-pub-toshi` v1 | **0.639** |
| Blend: whoami code + maverick v2 fusion (comp 0.25, ATLAS margin 0.40, Claude gate); the Claude-gated predictions are written back into the saved probabilities (swap old/new class) so whoami's re-rank does not fall back | `qasminumber/ntl-blend-whoami-mav` v1 | 0.620 |
| Same with comp 0.35 / main 0.65 | `qasminumber/ntl-blend-whoami-mav35` v1 | 0.620 |
| Next: lightningv08 Qwen3.8-27B fork. v1 failed: the notebook hardcodes its own asset dataset (and nlm-l24-adapters) at the old `/kaggle/input/<slug>` mount; v2 rewrites 147 references to `/kaggle/input/datasets/<owner>/<slug>` (all 103 referenced files checked in the dataset listing); preview commit clean | `qasminumber/ntl-pub-lightning-q27b` v2 | to submit 2026-10-25 |

- The default fusion (main 0.85 / comp 0.15, ATLAS margin 0.30, no Claude gate) gives 0.639. Whoami's UltraBERT re-rank adds nothing on the public LB (= toshi).
- Every run with the maverick v2 settings (comp ≥ 0.25, margin 0.40, Claude gate) scored **exactly 0.620**, which is the part-two anchor's score. Most likely the fusion cell raised and the `STRICT = False` fallback kept the anchor submission. The Claude gate is the setting common to all three. The hidden-run logs are not visible, so this is not confirmed.
- On 2026-10-25 maverickss26 reverted their notebook to 0.85/0.15 and margin 0.30 but kept `CLAUDE_GATE = True`. If that version scores 0.639+, the gate is not the culprit.
- Public notebooks top out at 0.639 (checked 2026-10-25 02:00 UTC). Nothing newer scores higher. prvsiyan's *The Prompt Is Not the Author* reports 0.604.

### Public V5 = 0.639 stack + one fusion tweak per version (from 2026-10-26)

The user asked for the small tweaks to go into the public notebook. `scripts/build_v5_public.py` builds `kaggle/name-that-llm-v5/` from the whoami fork:
- a credited intro and a leaderboard log;
- the config constants;
- a fail-safe Claude gate (an error keeps the fused predictions instead of the 0.620 anchor);
- gate-consistent probabilities for the UltraBERT re-rank.

Our own pipeline (v1–v6, 0.475–0.519) stays in the version history; `main.py` there is the v6 source.

| Submitted | Kernel | Tweak vs the 0.639 defaults | LB |
|---|---|---|---|
| 2026-10-25 23:55 (2026-10-25 quota) | `ntl-pub-lightning-q27b` v2 | lightningv08 fork: + 5% full-text Qwen3.8-27B | **0.641** |
| 2026-10-25 23:59 (2026-10-25 quota) | `name-that-llm-v5` v7 | Claude gate on alone | 0.628 |
| 2026-10-26 00:00 | `name-that-llm-v5` v8 | comp 0.20 (main 0.80) | 0.634 |
| 2026-10-26 00:01 | `name-that-llm-v5` v9 | ATLAS margin 0.40 | 0.639 |
| 2026-10-26 00:03 | `name-that-llm-v5` v10 | ATLAS weight 0.15 | 0.637 |
| 2026-10-26 05:01 | `name-that-llm-v5` v12 | lightningv08 base, Qwen3.8-27B share 0.10 | **0.642** |
| 2026-10-26 05:03 | `name-that-llm-v5` v13 | lightningv08 base, Qwen3.8-27B share 0.20 | 0.640 |

- The 0.639 defaults are a local optimum on every axis tried. The Claude gate really costs points (−0.011 alone): it is not a crash. The 0.620 runs combined the gate, comp 0.25+ and margin 0.40.
- lightningv08's 5% full-text Qwen3.8-27B classifier is the first addition that beats 0.639 (+0.002). Its share peaks near 0.10: 0.05 → 0.641, 0.10 → 0.642, 0.20 → 0.640. Steps of 0.001 are about one public row, so finer share tuning is noise.
- V5 v11 failed: the V5 kernel (created 2026-10-15) gets the old mount layout for datasets and notebook outputs (`/kaggle/input/<slug>`; models and the competition are under `models/` and `competitions/` in both layouts). New kernels get `/kaggle/input/datasets/<owner>/<slug>`. The builder rewrites the paths for V5 and adds a cell that checks all 177 fixed inputs and their sizes, even in the 3-row preview run.
- lightningv08 re-versioned the asset dataset on 2026-10-26 (v15, 858 files). All 94 size-checked files are unchanged.
- V5 v14 = share 0.10 again (the v12 settings), pushed 2026-10-26 (preview: 177 of 177 inputs present), so the latest public version carries the 0.642 settings. Submitted 2026-10-27 01:44 UTC (57685282). A retry bug in the scheduled script submitted it twice more (57685330, 57685361), using 3 of the 2026-10-27 slots. All three scored **0.642**, so the run reproduces v12 and the public V5 page now shows 0.642.

## Public state, 2026-10-30: the 0.66x lineage

Since 2026-10-26 the public top has moved to 0.660-0.663. The lineage: dhruvtibarewal nlm-v27 (0.651) → Roman Tamrazov *Who am I?* + typography (0.654) → mercurydust V31 (0.660: external rows in the SVM/TF-IDF members, family gates applied, soft Sinkhorn 0.45 towards 0.65 predicted + 0.35 train prior, 37-marker hierarchical typography) → omerfarukmerey V31 + ATLAS 20% (0.663; ATLAS 30% also 0.663). Then two variants:
- alexchilton *0.662 All Public*: the same code, with Llama-3.1-8B from their own public model upload, because avazaku's cache that the 0.663 notebook reads is gone (so the original no longer runs). It finds every input by glob, so it runs under either mount layout.
- lightningv08 *0.662*: V31 + ATLAS 20% + their full-text Qwen3.8-27B classifier at 7.5% on every row. It hardcodes about 140 paths and mixes both mount layouts.

alexchilton's table of identical code submitted twice shows a spread of up to **0.009** (0.645 vs 0.654, 0.643 vs 0.651). A single submission gaining less than about 0.01 is therefore not evidence.

`scripts/fork_public.py` forks a pulled notebook with exact-once text substitutions. It can also rewrite input paths to one mount layout (`--layout new|old`) and prepend a cell that asserts every literal input path exists (`--check-inputs`). `build_v5_public.py --base lightning662` builds V5 from lightningv08's 0.662 notebook.

The mount layout is **not** per kernel: it varies per session, sometimes per input. Two forks pushed a minute apart got different layouts: alex-0662 got `datasets/<owner>/<slug>` and alex-0662-atlas30 got `/kaggle/input/<slug>`. lightning-0662 v1 found only 6 of its 102 hardcoded paths, and V5 v15 needed 24 of 25 inputs remapped. `fork_public.py --path-map` therefore adds a first cell that finds each input's real mount and rewrites every later cell (including `%%writefile` bodies) through an IPython input transformer. lightning-0662 v2, s10-a30 and V5 v15 all passed "102 of 102 input paths present".

| Submitted | Kernel | Change | LB |
|---|---|---|---|
| 2026-10-30 15:29 (57809717) | `ntl-pub-alex-0662` v1 | alexchilton 0.662 as published | **0.662** |
| 2026-10-30 15:29 (57809720) | `ntl-pub-alex-0662-atlas30` v1 | + ATLAS 30% | **0.662** |
| 2026-10-30 15:34 (57809863) | `ntl-pub-lightning-0662` v2 | lightningv08 0.662 as published (+ run-time path map) | 0.659 |
| 2026-10-30 15:34 (57809866) | `ntl-pub-lightning-0662-s10-a30` v1 | + Qwen3.8-27B share 0.10, ATLAS 30% | 0.659 |
| 2026-10-30 15:35 (57809882) | `name-that-llm-v5` v15 | lightningv08 0.662 + Qwen3.8-27B share 0.10 (public) | 0.657 |

All five fall within 0.005 of each other, inside the 0.009 noise band. Adding the Qwen3.8-27B classifier (7.5% or 10%) shows no gain over the all-public alexchilton code (0.659 vs 0.662), and ATLAS 20% vs 30% is a tie. Our best is now 0.662, which matches the public top (0.663) within noise. More gains need something the public lineage lacks, not reweighting it.

## Public state, 2026-11-02: two independent 0.664 changes

The public top is 0.664 (pulled to `external/public_nb/2026-11-02/`). The leaderboard top is 0.744, and 0.669 is around rank 55. Both 0.664 notebooks start from alexchilton's all-public 0.662-0.663 code and change different parts:
- **bgunshui *NTL One Swap*:** trains the 4-view SVC on crtproduction's Open Pool (198k passages, train-prompt regenerations removed) instead of `nlm_pool_v5` (120k), with `--svc_w 12` (was 1.5). Their `svc_w` ladder was 1.5/6/12/20 → 0.664/0.659/0.664/0.664, so the weight shows no trend.
- **judith007 *0.664 Hyperparameter Tuned*:** typography evidence coefficient 1.5 → 1.2 and `--sinkhorn` 0.45 → 0.60. Forks try Sinkhorn 0.45/0.50/0.70 and target mix 0.25.
- **bgunshui *Apex E*:** both changes plus Roman Tamrazov's V40A sibling-style residual (5-fold OOF style logistic regression within the Claude/Gemini/GPT/GLM families, mass-preserving), and drops the Open Pool's gemini-3.7 routing-risk rows. alexchilton measured it at 0.663 and now publishes it as their notebook. *Apex G* also adds a 2,000-per-label Open Pool sample to the TF-IDF/distortion members (`--pool2`). The "0.670" in these titles is unverified.

Every notebook in this line finds its inputs by glob, so the forks need no path map. `fork_public.py --replace-intro` swaps the author's intro cell for ours. `build_v5_public.py --base oneswap664` builds V5 as One Swap plus judith007's two settings (`--svc-w`, `--evidence`, `--sinkhorn`).

| Submitted | Kernel | Change | LB |
|---|---|---|---|
| 2026-11-02 01:36 (57890997) | `name-that-llm-v5` v16 | One Swap + evidence 1.2 + Sinkhorn 0.60 (public) | **0.665** |
| 2026-11-02 01:36 (57891001) | `ntl-pub-oneswap-0664` v1 | bgunshui One Swap as published | 0.664 |
| 2026-11-02 01:36 (57891003) | `ntl-pub-judith-0664` v1 | judith007 0.664 as published | 0.660 |
| 2026-11-02 01:36 (57891007) | `ntl-pub-apex-e` v1 | Apex E as published (= V5 v16 + sibling style) | **0.665** |
| 2026-11-02 01:46 (57891232) | `ntl-pub-apex-g` v1 | Apex G as published (Apex E + Open Pool in TF-IDF) | 0.664 |

Our best is now **0.665** (V5 v16 and Apex E), one point above the public top. Everything with the Open Pool SVC scored 0.664-0.665. judith007's settings alone scored 0.660, against 0.664 on their account. The sibling-style residual (Apex E vs V5 v16) and the Open Pool in TF-IDF (Apex G) show no effect. All of this is within the 0.009 noise band, but the Open Pool SVC is the one change that held up across four runs. Final-pick candidates: V5 v16 (public, all-public inputs) and Apex E.

Extraction cost on T4 ×2 for 2,699 passages: Qwen3.5-9B 7 min, Qwen3-8B 4 min, Gemma-4-12B 6.5 min, Qwen3-14B 6.5 min (transformers 5.16.1, torch 2.11).

### LB lessons (2026-10-15)

- The hidden test is **not** "many models per prompt" like train. Group-based tricks match the LB only if test prompts have ~2–3 passages each. Assignment is useless there; centring helps a little.
- Simulated-test CV overstated transductive gains by 3–10×. Trust plain prompt-grouped CV for per-passage models, and the k≈2–3 simulation for anything group-based.
- Priority now: stronger per-passage models (bigger frozen LLMs, fine-tuning, more data), with small-group centring as a modest add-on.
