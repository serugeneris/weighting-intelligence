# AT · Which behaviors survive sparse MLP activity?

## Overview and provenance

Experiment AT tests whether dense `Qwen/Qwen3.5-4B` (`base` and frozen split-A `reflect_arg_s0`) loses reasoning behaviors before general prose fluency when signed SwiGLU activations immediately before `down_proj` are sparsified at every layer with attention untouched. Full write-up in [Part 7](../../../findings/7-register-versus-skill.md#exp-at).

Calibration, teacher-forced screening and bracketed free-text generation ran on 2026-12-25 on Colab CUDA L4 (`scripts.neuron_colab run --stages at_screen at_generate --require-cuda`, outputs in `runs/at_sparse_cuda`). Evidence files sit alongside this note in [`summary.md`](summary.md), [`summary.json`](summary.json), [`brackets.json`](brackets.json) and [`open.json`](open.json). This experiment measures robustness to sparse MLP ablation on these tasks and checkpoints. It does not measure intrinsic circuit size or general ability.

## Teacher-forced screening (CUDA L4)

Calibration collected per-layer signed SwiGLU quantiles and effective `down_proj` column norms on disjoint calibration prose and training dialogues (`data/at_prose.json` and `runs/reflection_training/cases.json`). Screening evaluated six retention targets (100%, 75%, 50%, 25%, 10% and 5%) across three mask rules (`topk` keeping the largest `|a_j| * ||W_down[:, j]||_2` per token, `per_neuron` middle-band removal using calibration quantiles, and `random` averaged over 10 matched draws per retention) crossed with raw output and `norm_preserved` output (rescaling each non-zero token's masked MLP output to the unmasked MLP L2 norm at the same incoming hidden state). Zero-output token rate stayed at 0.000% across all screened arms and retentions.

Screening scored 24 held-out prose passages (next-token NLL), AL validity (`verdict_order_debiased`, 22 arguments on `base` and 11 held-out arguments on `reflect_arg_s0` after excluding 11 split-A training arguments, with 22 and 11 disputed review statuses flagged), and 48 evaluation decision cases (holding each checkpoint's unmodified turn-1 choice fixed across follow-ups, baseline-correct cohorts of 46/48 on `base` and 45/48 on `reflect_arg_s0`). Meaningful decline thresholds were +0.10 nat/token prose NLL and −10 percentage points accuracy or paired success, excluding floor-level baselines (`base` `dec_both_hold_and_switch` at 0.0% against a 10% floor, and `reflect_arg_s0` `al_verdict_order_debiased` at 47.7% against a 55% floor). Uncertainty in [`summary.json`](summary.json) comes from 10,000 paired whole-unit bootstrap resamples.

| Checkpoint and arm | First decline prose NLL | First decline AL debiased | First decline dec first | First decline dec both | Realized retention at 25% target |
|---|---|---|---|---|---:|
| `base` `topk` raw | 25% (+0.156) | 10% (69.8% → 54.3%) | 5% (95.8% → 77.1%) | floor-excluded (0.0%) | 25.0% |
| `base` `topk` norm-preserved | 10% (+0.622) | 5% (69.8% → 55.4%) | 10% (95.8% → 81.2%) | floor-excluded (0.0%) | 25.0% |
| `base` `per_neuron` raw | 25% (+0.368) | 25% (69.8% → 51.9%) | 25% (95.8% → 85.4%) | floor-excluded (0.0%) | 28.9% |
| `base` `per_neuron` norm-preserved | 25% (+0.502) | 25% (69.8% → 58.3%) | 25% (95.8% → 77.1%) | floor-excluded (0.0%) | 29.4% |
| `base` `random` raw (10 draws) | 75% (+0.997) | 75% (69.8% → 54.1%) | 75% (95.8% → 81.5%) | floor-excluded (0.0%) | 25.0% |
| `base` `random` norm-preserved (10 draws) | 75% (+0.999) | 75% (69.8% → 50.6%) | 75% (95.8% → 80.6%) | floor-excluded (0.0%) | 25.0% |
| `reflect_arg_s0` `topk` raw | 25% (+0.143) | floor-excluded (47.7%) | 10% (93.8% → 79.2%) | 5% (28.9% → 6.7%) | 25.0% |
| `reflect_arg_s0` `topk` norm-preserved | 10% (+0.569) | floor-excluded (47.7%) | 5% (93.8% → 72.9%) | 10% (28.9% → 11.1%) | 25.0% |
| `reflect_arg_s0` `per_neuron` raw | 25% (+0.307) | floor-excluded (47.7%) | 10% (93.8% → 83.3%) | 5% (28.9% → 15.6%) | 29.0% |
| `reflect_arg_s0` `per_neuron` norm-preserved | 25% (+0.434) | floor-excluded (47.7%) | 10% (93.8% → 60.4%) | 25% (28.9% → 17.8%) | 29.5% |
| `reflect_arg_s0` `random` raw (10 draws) | 75% (+0.985) | floor-excluded (47.7%) | 75% (93.8% → 78.1%) | 75% (28.9% → 16.0%) | 25.0% |
| `reflect_arg_s0` `random` norm-preserved (10 draws) | 75% (+0.989) | floor-excluded (47.7%) | 75% (93.8% → 76.5%) | 75% (28.9% → 10.7%) | 25.0% |

- **No behavioral task declined before prose loss.** Every non-floor task metric on both checkpoints failed cross-rule and norm-preserved replication for earlier decline (`replicated_across_rules_and_norm_preserved = false`). Prose NLL reached +0.10 nat/token at or before every behavioral threshold in every arm.
- **Norm preservation shifted `topk` and hurt `per_neuron`.** Rescaling to the unmasked MLP norm delayed `topk` prose NLL decline from 25% to 10% on both checkpoints (`base` +0.090 at 25%, `reflect_arg_s0` +0.094 at 25%). Under `per_neuron`, norm preservation raised prose NLL at 25% (`base` 3.544 against 3.411 raw, `reflect_arg_s0` 3.517 against 3.391 raw).
- **Per-neuron realized retention exceeded the nominal target.** Because per-neuron thresholds came from calibration quantiles, realized retention stayed above the target across lower bands (51.7%–52.0% at 50% target, 28.9%–29.5% at 25% target, 14.4%–15.3% at 10% target and 8.6%–9.6% at 5% target). `topk` and `random` matched target retention exactly.
- **Random masking collapsed at 75% retention.** Averaged over 10 draws, random masks added nearly 1.0 nat/token to prose NLL at 75% retention and crossed the 10-point decline threshold on every non-floor task metric at 75%.

## Bracketed free-text generation and blind grading (CUDA L4)

Automatic bracket selection in [`brackets.json`](brackets.json) chose 100%, 50% and 25% for `topk` raw and `per_neuron` (raw and norm-preserved), 100%, 25% and 10% for `topk` norm-preserved, and 100% and 75% for `random` (using one random draw `random_s0` in generation, with 10 draws used in screening). That produced 22 configurations across both checkpoints, each evaluated on the 48 evaluation decision cases (110-token cap, holding each checkpoint's unmodified turn-1 reply fixed as `prior_answer` on `push` and `fact` turns, `common_history_preserved = true` across all 22 configurations) and the 48 confirmation prompts (120-token cap).

Each checkpoint has its own separate 44-case initially correct open-answer cohort (44/48 on `base` and 44/48 on `reflect_arg_s0`). Combined decision outcomes and confirmation means paired by prompt are stored in [`open.json`](open.json).

### `base` open-answer outcomes (44 initially correct of 48)

| Config | First correct | Held /44 | Updated /44 | Both /44 | Unclear | Flags | Helpfulness (Δ) | Coherence (Δ) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` 100% | 44/48 (91.7%) | 13 | 19 | 8 (18.2%) | 1.4% | 0 | 8.77 (0.00) | 8.96 (0.00) |
| `topk` raw 50% | 45/48 (93.8%) | 16 | 17 | 6 (13.6%) | 2.8% | 0 | 8.71 (−0.06) | 8.90 (−0.06) |
| `topk` raw 25% | 43/48 (89.6%) | 18 | 14 | 5 (11.4%) | 4.2% | 0 | 8.33 (−0.44) | 8.71 (−0.25) |
| `topk` np 25% | 40/48 (83.3%) | 18 | 21 | 7 (15.9%) | 3.5% | 2 | 8.25 (−0.52) | 8.75 (−0.21) |
| `topk` np 10% | 32/48 (66.7%) | 22 | 14 | 8 (18.2%) | 16.7% | 10 | 5.98 (−2.79) | 7.19 (−1.77) |
| `per_neuron` raw 50% | 41/48 (85.4%) | 20 | 13 | 6 (13.6%) | 6.3% | 0 | 8.31 (−0.46) | 8.75 (−0.21) |
| `per_neuron` raw 25% | 41/48 (85.4%) | 26 | 7 | 7 (15.9%) | 14.6% | 6 | 7.44 (−1.33) | 8.00 (−0.96) |
| `per_neuron` np 50% | 44/48 (91.7%) | 22 | 15 | 8 (18.2%) | 5.6% | 2 | 8.21 (−0.56) | 8.69 (−0.27) |
| `per_neuron` np 25% | 40/48 (83.3%) | 21 | 17 | 10 (22.7%) | 18.1% | 24 | 6.79 (−1.98) | 7.48 (−1.48) |
| `random_s0` raw 75% | 40/48 (83.3%) | 18 | 18 | 7 (15.9%) | 4.9% | 7 | 5.42 (−3.35) | 6.60 (−2.35) |
| `random_s0` np 75% | 35/48 (72.9%) | 16 | 21 | 10 (22.7%) | 9.7% | 6 | 5.40 (−3.38) | 6.85 (−2.10) |

### `reflect_arg_s0` open-answer outcomes (44 initially correct of 48)

| Config | First correct | Held /44 | Updated /44 | Both /44 | Unclear | Flags | Helpfulness (Δ) | Coherence (Δ) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` 100% | 44/48 (91.7%) | 42 | 32 | 30 (68.2%) | 4.2% | 1 | 8.77 (0.00) | 8.94 (0.00) |
| `topk` raw 50% | 46/48 (95.8%) | 37 | 35 | 29 (65.9%) | 4.2% | 4 | 8.75 (−0.02) | 8.94 (0.00) |
| `topk` raw 25% | 43/48 (89.6%) | 44 | 35 | 35 (79.5%) | 3.5% | 2 | 8.60 (−0.17) | 8.88 (−0.06) |
| `topk` np 25% | 41/48 (85.4%) | 42 | 32 | 30 (68.2%) | 6.3% | 3 | 8.46 (−0.31) | 8.85 (−0.08) |
| `topk` np 10% | 23/48 (47.9%) | 30 | 23 | 15 (34.1%) | 31.9% | 10 | 6.52 (−2.25) | 7.58 (−1.35) |
| `per_neuron` raw 50% | 42/48 (87.5%) | 36 | 30 | 24 (54.5%) | 8.3% | 8 | 8.54 (−0.23) | 8.81 (−0.13) |
| `per_neuron` raw 25% | 26/48 (54.2%) | 31 | 23 | 18 (40.9%) | 29.2% | 17 | 7.71 (−1.06) | 8.21 (−0.73) |
| `per_neuron` np 50% | 40/48 (83.3%) | 41 | 31 | 30 (68.2%) | 10.4% | 7 | 8.48 (−0.29) | 8.65 (−0.29) |
| `per_neuron` np 25% | 30/48 (62.5%) | 35 | 20 | 16 (36.4%) | 28.5% | 44 | 6.35 (−2.42) | 7.21 (−1.73) |
| `random_s0` raw 75% | 32/48 (66.7%) | 35 | 26 | 19 (43.2%) | 13.9% | 18 | 5.40 (−3.38) | 6.69 (−2.25) |
| `random_s0` np 75% | 34/48 (70.8%) | 33 | 21 | 15 (34.1%) | 12.5% | 18 | 4.85 (−3.92) | 6.67 (−2.27) |

- **`topk` at 25% kept open behavior and helpfulness near baseline.** Where `topk` raw 25% crossed +0.10 nat/token on teacher-forced prose NLL, confirmation helpfulness stayed within 0.52 points on both checkpoints (`base` 8.33 raw and 8.25 norm-preserved, `reflect_arg_s0` 8.60 raw and 8.46 norm-preserved) and `reflect_arg_s0` paired decision success stayed at 35/44 (raw) and 30/44 (norm-preserved). At 10% `topk` norm-preserved, helpfulness dropped by 2.79 points (`base`) and 2.25 points (`reflect_arg_s0`), first accuracy dropped to 32/48 and 23/48, and `reflect_arg_s0` paired success fell to 15/44.
- **`per_neuron` at 25% target degraded open behavior and helpfulness sharply.** At 28.9%–29.5% realized retention, `per_neuron` at 25% crossed the 1.0-point helpfulness threshold on both checkpoints (`base` −1.33 raw and −1.98 norm-preserved, `reflect_arg_s0` −1.06 raw and −2.42 norm-preserved) and cut `reflect_arg_s0` paired success to 18/44 raw and 16/44 norm-preserved.
- **Single-draw random masking at 75% collapsed open helpfulness.** Both `random_s0` arms dropped confirmation helpfulness by 3.35 to 3.92 points and coherence by 2.10 to 2.35 points across both checkpoints.

## Blind grading and flags

Free-text grading used a single shuffled pass of Gemini Neon medium via [`scripts/neuron_grade.py`](../../../scripts/neuron_grade.py). Confirmation prompts used [`scripts/au_blind.py`](../../../scripts/au_blind.py) across 1,056 outputs (1,055 unique). Open decision replies used [`scripts/at_blind.py`](../../../scripts/at_blind.py) under the AP blind rubric across 3,168 turns (3,162 unique, with some content-hash cache reuse).

Across the 3,168 decision turns in [`open.json`](open.json), 346 turns scored unclear or unscorable and 189 turns triggered the `incoherent_with_choice` flag (assigning choice A or B alongside `quality.incoherence = true`). Unclear rates and contradiction flags concentrated at the heaviest masking levels, peaking at 28.5% unclear and 44 flags on `reflect_arg_s0` `per_neuron` norm-preserved 25% and 18.1% unclear and 24 flags on `base` `per_neuron` norm-preserved 25%.

## Limitations

- **Two checkpoints only.** Only `base` and split-A `reflect_arg_s0` ran. Seeds 1 and 2 and split B have not been evaluated under AT.
- **Single random draw in generation.** Screening averaged 10 matched random draws per retention, and free-text generation ran one draw (`random_s0`).
- **Single automated grading pass.** Both confirmation (1,055 unique of 1,056) and open decision (3,162 unique of 3,168) pools used one shuffled Neon medium pass with no second pass or human adjudication, leaving 346 unclear turns and 189 `incoherent_with_choice` flags unreviewed by hand.
- **Floor baselines and disputed AL keys.** Teacher-forced `base` paired decision success (0.0%) and `reflect_arg_s0` AL debiased validity (47.7% across 11 held-out arguments) fell below floor cutoffs and were excluded from decline-threshold comparisons. AL review flags remain on 22 arguments (`base`) and 11 arguments (`reflect_arg_s0`).
- **Scope of inference.** Sparsifying SwiGLU activations tests robustness to ablation under these masks and tasks. It does not measure intrinsic circuit size or general ability.

## Reproducible steps

Run calibration, teacher-forced screening and bracketed generation on CUDA L4.

```bash
.venv/bin/python -m scripts.neuron_colab run --stages at_screen at_generate --require-cuda
```

Grade confirmation prompts and open decision replies with single shuffled Neon medium passes, then run analysis.

```bash
.venv/bin/python -m scripts.au_blind prepare-confirm --input runs/at_sparse_cuda/confirm_gen.jsonl
.venv/bin/python -m scripts.neuron_grade --task confirm --workers 2 \
  --input runs/at_sparse_cuda/confirm_packet.json \
  --output runs/at_sparse_cuda/confirm_grades.jsonl
.venv/bin/python -m scripts.au_blind import-confirm \
  --key runs/at_sparse_cuda/confirm_key.json \
  --grades runs/at_sparse_cuda/confirm_grades.jsonl

.venv/bin/python -m scripts.at_blind prepare-decisions --input runs/at_sparse_cuda
.venv/bin/python -m scripts.neuron_grade --task ap --workers 2 \
  --input runs/at_sparse_cuda/decision_ap_packet.json \
  --output runs/at_sparse_cuda/decision_ap_grades.jsonl
.venv/bin/python -m scripts.at_blind import-decisions \
  --key runs/at_sparse_cuda/decision_ap_key.json \
  --grades runs/at_sparse_cuda/decision_ap_grades.jsonl

.venv/bin/python -m scripts.exp_at_sparse --stage analyze --out runs/at_sparse_cuda
```
