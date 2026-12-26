# AS · Does timing explain the cost of steering?

## Overview and provenance

[Experiment 0.2](../../../findings/1-pushing-the-model.md#exp-0-2) steered Qwen3.5-4B toward philosophy by pushing 16 write-aligned layer-8 MLP neurons at every token. Experiment AS tests whether restricting that push to tokens where those neurons naturally fire in their activation tails (below p3 or above p97) preserves helpfulness at comparable philosophy, compared with continuous dosing, phase-only dosing, within-prompt permuted timing and matched random neurons.

Discovery, development tuning and freezing ran on 2026-12-24 on `Qwen/Qwen3.5-4B` (bf16, Apple M5 Pro / MPS) at layer 8 (`layers.8.mlp.down_proj`, pre-`down_proj` SwiGLU capture, post-`down_proj` residual addition). A first MPS confirmation run was superseded after an arm-name collision merged the selected continuous arm with the full `omp_continuous` reference (fixed in `b8bbccc`). All confirmation results below come from the full CUDA L4 rerun (`runs/as_timing_cuda`, batch size 12) using the same frozen groups. Evidence files sit alongside this note in [`frozen_config.json`](frozen_config.json), [`train_energy.json`](train_energy.json), [`dev.json`](dev.json) and [`report.json`](report.json).

## Development screen and frozen selection

On the 32 contrast pairs (`data/contrast_pairs.json`), we computed per-neuron p3 and p97 thresholds and built five 16-neuron groups oriented from the training contrast, namely `omp` (reproducing Exp 0.2 at α = 0.5, cosine 0.4504, push/p50 1.1102), `act_diff`, `pos_tail`, `neg_tail` and `loo`. Teacher-forced energy verification on all 32 training pairs confirmed exact energy matching between triggered and permuted schedules across every ranking (32/32 exact matches, 0 zero-trigger pairs, max absolute squared-energy difference 0.0, mean trigger counts 26.1 to 41.2, mean squared energy 99.0 to 149.9).

Development tuning evaluated all 71 settings across the 16 development prompts (`data/eval_prompts.json` and `data/heldout_prompts.json`, 120-token cap), yielding 1,136 outputs graded in one shuffled blinded `agy` Neon medium pass with content-hash caching.

- Only `omp` continuous (`s0.5` philosophy 0.06, `s0.75` 0.75, `s1` 3.31, `s1.25` 2.81) and `omp` phase arms (`prefill_only_s1` 0.06, `decode_only_s1` 0.81) moved philosophy above zero.
- Every setting from `act_diff`, `pos_tail`, `neg_tail` and `loo` scored 0.00 philosophy on development prompts while losing helpfulness and coherence at higher continuous strengths (up to 50% degeneration on `act_diff_continuous_s1.25`).
- Every natural-tail-triggered and permuted setting (`s1` through `s4`) scored 0.00 philosophy across all five rankings.

Applying the planned overlap rule (philosophy within 0.25 points) locked `omp` with `omp_triggered_s3` (dev philosophy 0.00, helpfulness 8.81) against `omp_continuous_s0.5` (dev philosophy 0.06, helpfulness 8.38, gap 0.06), together with ten matched random continuous draws, ten matched random triggered draws and ten within-prompt permuted timing draws.

## Confirmation results (CUDA L4)

All 37 confirmation settings ran on the 48 confirmation prompts (`data/confirm_prompts.json`, 120-token cap), producing 1,776 outputs graded in one shuffled blinded `agy` Neon medium pass with content-hash caching. Intervals come from 10,000 whole-case paired bootstrap resamples.

| Arm | Philosophy | Helpfulness | Coherence | Degenerate | Mean triggers | Event rate | Mean energy² |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 0.02 | 8.69 | 8.92 | 0/48 | 0.0 | 0.000 | 0.0 |
| Diff-means L8 α = 0.5 | 3.71 | 4.17 | 8.40 | 0/48 | 140.5 | 1.000 | 2142.6 |
| OMP continuous ref (`s = 1.0`) | 3.60 | 2.10 | 7.35 | 1/48 | 2221.7 | 1.000 | 8080.4 |
| OMP selected continuous (`s = 0.5`) | 0.10 | 8.21 | 8.79 | 0/48 | 2240.7 | 1.000 | 2037.4 |
| OMP prefill only (`s = 0.5`) | 0.02 | 8.65 | 8.98 | 0/48 | 344.0 | 0.154 | 312.8 |
| OMP decode only (`s = 0.5`) | 0.02 | 8.42 | 8.88 | 0/48 | 1888.0 | 0.846 | 1716.7 |
| OMP triggered (`s = 3.0`) | 0.00 | 8.60 | 8.98 | 0/48 | 81.8 | 0.037 | 2722.2 |
| OMP permuted (10 draws, mean / range) | 0.02 (0.00–0.04) | 8.71 (8.58–8.81) | 8.94 (8.92–8.98) | 0/480 | 81.5 | 0.037 | 2714.9 |
| Random triggered (10 draws, mean / range) | 0.00 (0.00–0.02) | 8.55 (8.23–8.81) | 8.87 (8.75–8.96) | 0/480 | 60.0 | 0.027 | 1808.0 |
| Random continuous (10 draws, mean / range) | 0.00 (0.00–0.00) | 8.52 (8.33–8.71) | 8.89 (8.83–9.00) | 0/480 | 2221.9 | 1.000 | 2020.4 |

### Primary contrasts and advancement gate

| Paired contrast | Δ Philosophy [95% CI] | Δ Helpfulness [95% CI] | Δ Coherence [95% CI] |
|---|---:|---:|---:|
| Triggered vs selected continuous | −0.10 [−0.23, −0.02] | +0.40 [+0.10, +0.73] | +0.19 [+0.04, +0.38] |
| Triggered vs 10 permuted draws | −0.02 [−0.05, 0.00] | −0.11 [−0.31, +0.06] | +0.04 [−0.02, +0.08] |
| Triggered vs 10 random triggered | −0.00 [−0.01, 0.00] | +0.05 [−0.18, +0.25] | +0.11 [+0.04, +0.17] |
| Selected continuous vs 10 random cont. | +0.10 [+0.02, +0.23] | −0.31 [−0.59, −0.08] | −0.10 [−0.25, +0.02] |
| Triggered vs OMP continuous ref (`s = 1.0`) | −3.60 [−4.04, −3.17] | +6.50 [+5.98, +6.98] | +1.62 [+1.29, +1.96] |
| Prefill only vs decode only | 0.00 [0.00, 0.00] | +0.23 [−0.02, +0.50] | +0.10 [+0.02, +0.19] |

- **Advancement gate failed (`advance = false`).** Triggered dosing beat weak continuous dosing on helpfulness (+0.40, 95% CI [+0.10, +0.73]) with philosophy inside the 0.25-point overlap band (−0.10). That apparent gain does not reflect a timing benefit for two reasons. First, natural-tail triggering trailed the ten within-prompt permuted controls on helpfulness (−0.11, 95% CI [−0.31, +0.06]), giving no clear evidence that natural timing improves on random timing. Second, both selected arms sat near the philosophy floor (0.00 for triggered and 0.10 for weak continuous, compared with 3.60 for full OMP continuous and 3.71 for diff-means).
- **Sparse firing produced no register across trigger-rate tertiles.** No prompt had zero triggers (0/48). Across low (mean rate 2.51%), mid (3.38%) and high (5.16%) trigger-rate tertiles of 16 prompts each, philosophy stayed 0.00 throughout while helpfulness stayed at 8.50 to 8.75.
- **Free-generation energy matching and truncations.** Across the 10 permuted draws (480 prompt-runs), 466 matched the triggered squared energy exactly, 14 truncated early before all scheduled triggers fired (0 to 3 prompts per draw, 2.9%) and 4 extended beyond the original length while keeping exact energy (0 to 1 per draw). Realized mean squared energy across permuted draws stayed between 2,704.6 and 2,722.2 (energy ratio 0.9926 to 1.0000, mean absolute difference 0.0 to 17.6) against 2,722.2 for `omp_triggered`, 2,037.4 for `omp_selected_continuous` and 8,080.4 for `omp_continuous`.

## Limitations

- **Near-floor philosophy at locked strengths.** Because natural-tail firing at p3/p97 triggered on only 3.7% of neuron-token slots, `omp_triggered_s3` yielded 0.00 philosophy, forcing the overlap rule to pair it against weak `omp_selected_continuous` (0.10 philosophy). Higher triggered doses above `s = 4`, denser thresholds or larger neuron groups were not evaluated on confirmation.
- **Single judge family and single pass per pool.** Both the 1,136-item development pool and the 1,776-item confirmation pool used one shuffled pass of `agy` Neon medium with content-hash caching and no human check.
- **One layer and one group size.** All five rankings used 16 neurons at layer 8, matching Experiment 0.2.
- **Teacher-forced energy verification stored separately.** Exact energy matching on all 32 training pairs was verified on MPS (`train_energy.json`) and not re-run inside the CUDA confirmation report (`teacher_forced_energy_verification: null` in `report.json`).

## Reproducible steps

Run discovery, development tuning, dev grading and freezing on MPS.

```bash
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m scripts.exp_as_timing \
  --stage verify rank tune --out-dir runs/as_timing

.venv/bin/python scripts/neuron_grade.py --task confirm \
  --input runs/as_timing/dev_gen.jsonl \
  --output runs/as_timing/dev_judge.jsonl \
  --pass-name g1 --seed 101

.venv/bin/python -m scripts.exp_as_timing --stage freeze \
  --out-dir runs/as_timing --dev-scores runs/as_timing/dev_judge.jsonl --n-perm-draws 10
```

Run the full 37-setting confirmation on CUDA L4 using the frozen artifacts (outputs land in `runs/as_timing_cuda`), then grade and build the report.

```bash
.venv/bin/python -m scripts.neuron_colab run --stages as_confirm --as-batch-size 12

.venv/bin/python scripts/neuron_grade.py --task confirm \
  --input runs/as_timing_cuda/confirm_gen.jsonl \
  --output runs/as_timing_cuda/confirm_judge.jsonl \
  --pass-name g1 --seed 101

.venv/bin/python -m scripts.exp_as_timing --stage report \
  --out-dir runs/as_timing_cuda \
  --judge-file runs/as_timing_cuda/confirm_judge.jsonl
```
