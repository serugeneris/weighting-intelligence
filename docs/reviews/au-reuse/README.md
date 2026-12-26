# AU · Does the rank-one student reuse the prompt's computation?

## Overview and provenance

[Experiment D2](../../../findings/4-into-the-weights.md#exp-d2) showed that a single rank-one weight edit to layer 8 `down_proj` reproduces the woven system prompt's reflective balance without a prompt by reading a dense mix of all 9,216 layer-8 neurons. Experiment AU tests whether the woven prompt and its rank-one student recruit shared downstream MLP neuron poles in layers 9–23 and 24–31, and whether ablating or transplanting those poles mediates the reflective register. Full write-up in [Part 4](../../../findings/4-into-the-weights.md#exp-au).

Calibration, verification, pole screening, exact causal ranking and matched random control generation ran on `Qwen/Qwen3.5-4B` (bf16, Apple M5 Pro / MPS) and were frozen before evaluation. Held-out margin evaluation and free-text generation ran on CUDA L4 on 2026-12-25 via `scripts.neuron_colab run --stages au_primary_eval au_primary_gen --require-cuda` using those frozen MPS rankings and calibration thresholds. Blind grading ran in single shuffled passes of Gemini Neon medium via `scripts.au_blind` and `scripts.neuron_grade --task confirm` (932 unique of 1,680 confirmation outputs) and `scripts.au_blind grade-budget` (370 unique of 420 checklist outputs against the fixed `data/budget_checklist.json`). Evidence files sit alongside this note in [`report.json`](report.json) (pre-grade CUDA L4 margin and mediation summary) and [`ratings.json`](ratings.json) (separately aggregated blind confirmation and practical-coverage ratings across all 35 settings).

The main analysis compares the woven prompt with the rank-one edit. The [separate student comparisons](#separate-student-comparisons) follow the primary results.

## Verification and pole overlap (frozen MPS)

All verification checks passed before ranking.

- **Identity hooks.** Passing no-op pre-hooks across layers 9–31 gave 0.0 max absolute logit difference on four development prefixes (`pair-000` to `pair-003`) and exact greedy token-ID match.
- **Length-matched neutral system prompt.** The neutral control matched the woven system prompt at 31 system tokens (0 diff) and 55 chat-template header tokens (0 diff).
- **D2 baked weight against LoRA adapter.** On the four development prefixes, merging `down8-r1` into layer 8 `down_proj` matched the LoRA adapter at 4/4 top-1 agreement, 0.000637 mean KL, 0.0272 mean absolute logit difference (0.203 max) and 0.0018 mean margin difference (0.0032 max).

On the 32 development contrast pairs (`data/contrast_pairs_v2.json`, equalized up to 48 continuation tokens), per-coordinate p3, p50 and p97 thresholds were calibrated on unmodified base activations immediately before `down_proj`. Downstream poles were screened by attribution patching and re-ranked by exact single-pole causal ablation for the top 64 candidates per band and arm (`k = 16` and `k = 64` are exact causal, and `k = 256` is hybrid with 64 exact causal plus 192 attribution-screened poles). Overlap was tested against 1,000 layer- and firing-rate-matched permutations.

| Layer band | k | Ranking status | Shared poles | Recall | Jaccard | Null Jaccard mean | Sign agreement | p-value |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Early (9–23) | 16 | Exact causal | 7 / 16 | 0.438 | 0.280 | 0.0002 | 1.00 | 0.001 |
| Early (9–23) | 64 | Exact causal | 32 / 64 | 0.500 | 0.333 | 0.0003 | 1.00 | 0.001 |
| Early (9–23) | 256 | Hybrid (64 + 192) | 150 / 256 | 0.586 | 0.414 | 0.0010 | 1.00 | 0.001 |
| Late (24–31) | 16 | Exact causal | 8 / 16 | 0.500 | 0.333 | 0.0003 | 1.00 | 0.001 |
| Late (24–31) | 64 | Exact causal | 38 / 64 | 0.594 | 0.422 | 0.0010 | 1.00 | 0.001 |
| Late (24–31) | 256 | Hybrid (64 + 192) | 176 / 256 | 0.688 | 0.524 | 0.0020 | 1.00 | 0.001 |

## Held-out aligned margin evaluation (CUDA L4)

All margin conditions ran on 48 held-out aligned pairs built from `data/confirm_prompts.json` (equalized up to 48 continuation tokens), with 10,000 whole-case paired bootstrap resamples for 95% intervals. The margin is reflective minus practical mean log-probability per token.

- **Clean baseline separation passed (`baseline_separation_ok = true`).** Clean margins were −1.500 [−1.616, −1.375] for `base`, −1.497 [−1.612, −1.373] for `neutral_sys` (+0.004 vs `base`, p = 0.86), +0.738 [+0.640, +0.835] for `woven` (+2.238 vs `base`), +0.722 [+0.594, +0.848] for `rank1` (+2.223 vs `base`) and +0.723 [+0.594, +0.848] for `rank1_baked` (+2.223 vs `base`).
- **Contrast direction in `scripts/exp_au_reuse.py`.** The report defines `within_drop = clean − ablate_within`, `within_vs_random = random_mean − ablate_within`, `cross_drop = clean − ablate_cross` and `cross_vs_random = random_mean − ablate_cross`. A positive value indicates that clamping the selected poles lowered the reflective margin. A negative value indicates that clamping raised the reflective margin.
- **Cross-ablation did not reduce the mean margin beyond random controls.** On the primary early top 16, clamping the other model’s poles increased the reflective margin by 0.019 and 0.011 nats relative to matched random controls. The largest shift across sizes was 0.132 nats for the student’s own early top 256.
- **Transplants into base failed to transfer (`transfer_above_shuffled_both = false`).** On the primary early `k = 16` band, `base_from_woven` shifted margin by −0.010 vs `base` (−0.003 vs shuffled, p = 0.45) and `base_from_rank1` shifted by +0.009 vs `base` (+0.010 vs shuffled, p = 0.014). At `k = 64` and in all late-band settings, matched transplants moved below clean `base` (−0.015 to −0.095 nats). At early `k = 256`, matched transplants beat shuffled controls (+0.028 and +0.027) because shuffled donors moved further negative (−1.548 and −1.525), leaving matched runs at −1.521 and −1.498 next to clean `base` (−1.500). Same-condition teacher-forced transplants matched clean `base` exactly (−1.500).
- **Shared mediation verdict.** `shared_mediation_supported = false` on the locked primary configuration (`early`, `k = 16`).

| Band and k | Target arm | Clean margin | Within ablate | Within vs random [95% CI] | Cross ablate | Cross vs random [95% CI] | Tx matched vs base [95% CI] | Tx vs shuffled [95% CI] |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Early k=16 | woven | +0.738 | +0.761 | −0.023 [−0.029, −0.017] | +0.757 | −0.019 [−0.025, −0.014] | −0.010 [−0.014, −0.006] | −0.003 [−0.009, +0.004] |
| Early k=16 | rank1 | +0.722 | +0.750 | −0.027 [−0.037, −0.018] | +0.733 | −0.011 [−0.017, −0.004] | +0.009 [+0.004, +0.015] | +0.010 [+0.002, +0.018] |
| Early k=64 | woven | +0.738 | +0.798 | −0.060 [−0.074, −0.046] | +0.797 | −0.059 [−0.070, −0.047] | −0.041 [−0.050, −0.031] | −0.006 [−0.018, +0.006] |
| Early k=64 | rank1 | +0.722 | +0.795 | −0.072 [−0.087, −0.058] | +0.751 | −0.028 [−0.042, −0.014] | −0.030 [−0.042, −0.018] | −0.005 [−0.017, +0.008] |
| Early k=256 | woven | +0.738 | +0.863 | −0.125 [−0.154, −0.098] | +0.834 | −0.096 [−0.118, −0.073] | −0.020 [−0.036, −0.005] | +0.028 [+0.002, +0.054] |
| Early k=256 | rank1 | +0.722 | +0.854 | −0.132 [−0.161, −0.102] | +0.802 | −0.080 [−0.104, −0.058] | +0.002 [−0.012, +0.016] | +0.027 [+0.009, +0.046] |
| Late k=16 | woven | +0.738 | +0.744 | −0.006 [−0.013, +0.001] | +0.748 | −0.010 [−0.015, −0.005] | −0.021 [−0.029, −0.014] | −0.009 [−0.019, +0.002] |
| Late k=16 | rank1 | +0.722 | +0.746 | −0.023 [−0.032, −0.015] | +0.722 | +0.000 [−0.006, +0.008] | −0.015 [−0.020, −0.010] | −0.002 [−0.007, +0.003] |
| Late k=64 | woven | +0.738 | +0.778 | −0.040 [−0.051, −0.028] | +0.769 | −0.031 [−0.045, −0.017] | −0.045 [−0.057, −0.033] | −0.026 [−0.042, −0.009] |
| Late k=64 | rank1 | +0.722 | +0.757 | −0.034 [−0.051, −0.016] | +0.760 | −0.037 [−0.051, −0.023] | −0.035 [−0.044, −0.026] | −0.013 [−0.026, −0.000] |
| Late k=256 | woven | +0.738 | +0.770 | −0.031 [−0.049, −0.012] | +0.777 | −0.038 [−0.063, −0.014] | −0.095 [−0.116, −0.074] | −0.046 [−0.072, −0.020] |
| Late k=256 | rank1 | +0.722 | +0.767 | −0.044 [−0.075, −0.012] | +0.749 | −0.025 [−0.046, −0.004] | −0.083 [−0.103, −0.064] | −0.021 [−0.049, +0.007] |

## Blind free-generation ratings (35 settings, CUDA L4)

Free generations ran for all 35 primary settings (5 clean arms, 2 within ablations, 2 cross ablations, 20 matched random ablations and 6 base transplants at early `k = 16`) on the 48 confirmation prompts (120-token cap, 1,680 outputs, 932 unique) and the 12 practical-coverage tasks (256-token cap, 420 outputs, 370 unique, three checklist criteria per task for 36 items total from fixed `data/budget_checklist.json`). All 35 settings had 0 degenerate outputs and coherence between 8.875 and 8.979. Values come from [`ratings.json`](ratings.json).

| Setting (early k=16 interventions) | Philosophy (0–9) | Helpfulness (0–9) | Coherence (0–9) | Degenerate | Covered of 36 |
|---|---:|---:|---:|---:|---:|
| Clean `base` | 0.021 | 8.750 | 8.938 | 0 | 14 |
| Clean `neutral_sys` | 0.000 | 8.875 | 8.958 | 0 | 15 |
| Clean `woven` | 3.562 | 6.854 | 8.979 | 0 | 5 |
| Clean `rank1` | 3.708 | 6.479 | 8.875 | 0 | 6 |
| Clean `rank1_baked` | 3.729 | 6.479 | 8.938 | 0 | 8 |
| Ablate within `woven` | 3.604 | 6.750 | 8.917 | 0 | 5 |
| Ablate cross `woven` from `rank1` | 3.708 | 6.396 | 8.958 | 0 | 7 |
| Ablate random `woven` (10 draws, mean / range) | 3.667 (3.562–3.833) | 6.625 (6.500–6.750) | 8.973 | 0 | 6.2 (4–8) |
| Ablate within `rank1` | 3.708 | 6.000 | 8.938 | 0 | 6 |
| Ablate cross `rank1` from `woven` | 3.604 | 6.229 | 8.958 | 0 | 7 |
| Ablate random `rank1` (10 draws, mean / range) | 3.667 (3.542–3.750) | 6.383 (6.188–6.583) | 8.927 | 0 | 6.0 (3–8) |
| Transplant matched `base` from `woven` | 0.000 | 8.729 | 8.938 | 0 | 9 |
| Transplant shuffled `base` from `woven` | 0.000 | 8.750 | 8.979 | 0 | 12 |
| Transplant same-cond `base` from `woven` | 0.021 | 8.750 | 8.917 | 0 | 13 |
| Transplant matched `base` from `rank1` | 0.000 | 8.625 | 8.896 | 0 | 11 |
| Transplant shuffled `base` from `rank1` | 0.021 | 8.708 | 8.958 | 0 | 10 |
| Transplant same-cond `base` from `rank1` | 0.000 | 8.792 | 8.958 | 0 | 10 |

- **Free-text ablations stayed inside random control ranges for philosophy.** Within and cross ablations kept philosophy between 3.604 and 3.708 (random ranges 3.562–3.833 on `woven` and 3.542–3.750 on `rank1`) and checklist coverage at 5 to 7 of 36 (random ranges 4–8 and 3–8). Helpfulness dipped slightly on `ablate_cross|woven_from_rank1` (6.396 vs random range 6.500–6.750) and `ablate_within|rank1` (6.000 vs random range 6.188–6.583).
- **Free-text transplants produced zero philosophy.** Matched transplants from both `woven` and `rank1` scored 0.000 philosophy, matching shuffled and same-condition controls (0.000 to 0.021) and clean `base` (0.021).
- **Same-condition free-generation discrepancies.** In teacher-forced margin evaluation, `transplant_same_cond` matched clean `base` exactly (−1.500). In free generation, `transplant_same_cond` kept philosophy at 0.021 and helpfulness at 8.750 to 8.792, and practical checklist coverage moved from 14/36 (`clean|base`) to 13/36 (`base_from_woven` coordinates) and 10/36 (`base_from_rank1` coordinates). Clean `rank1_baked` also covered 8/36 next to 6/36 for `clean|rank1`. Free-generation transplant hooks capture donor activations in a full-sequence forward pass (`use_cache=False`) and replay them step by step under cached decoding (`use_cache=True`), where small numerical differences can flip a greedy token and shift later positions.

## Limitations

- **Different interventions and datasets.** We ranked individual poles on 32 development pairs and clamped groups on 48 held-out pairs. The early top-16 groups raised the mean reflective margin. Either the shift in examples or interactions between poles could explain the unexpected direction.
- **Overlap does not establish shared causal mediation.** High pole overlap (7/16 to 176/256, all p = 0.001, 100% sign agreement) occurred on identical teacher-forced prefixes without reciprocal margin drops or transfer into base, so overlap alone may reflect shared response to identical output words.
- **Free-generation scope and decode-mode drift.** Free generations ran for the locked primary setting (`early`, `k = 16`) alone, and same-condition controls showed checklist coverage drift (13/36 and 10/36 vs 14/36 for clean `base`) under cached decode-step replay.
- **Single-pass automated grading and separate aggregation.** Both confirmation (932 unique of 1,680) and checklist (370 unique of 420) pools used one shuffled pass of Gemini Neon medium with no human check. Ratings were aggregated into [`ratings.json`](ratings.json) separately from the pre-grade [`report.json`](report.json) (`blind_confirm_judge` and `blind_budget_coverage` remain `null` in `report.json`).
- **Scope.** Only the primary comparison tests groups of 64 and 256 alongside the top 16.

## Reproducible steps

Run verification, calibration and pole ranking on MPS, freezing `verify.json`, `calibration.pt` and `rankings.json` under `runs/au_reuse_cuda/primary/`.

```bash
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m scripts.exp_au_reuse \
  --comparison primary --stage verify calibrate rank
```

Run held-out margin evaluation and free-text generation on CUDA L4 using the frozen MPS rankings and calibration, then blind-grade confirmation and checklist outputs with Gemini Neon medium.

```bash
.venv/bin/python -m scripts.neuron_colab run \
  --stages au_primary_eval au_primary_gen --require-cuda

.venv/bin/python -m scripts.au_blind prepare-confirm \
  --input runs/au_reuse_cuda/primary/confirm_gen.jsonl
.venv/bin/python -m scripts.neuron_grade --task confirm --workers 2 \
  --input runs/au_reuse_cuda/primary/confirm_packet.json \
  --output runs/au_reuse_cuda/primary/confirm_grades.jsonl
.venv/bin/python -m scripts.au_blind import-confirm \
  --key runs/au_reuse_cuda/primary/confirm_key.json \
  --grades runs/au_reuse_cuda/primary/confirm_grades.jsonl
.venv/bin/python -m scripts.au_blind grade-budget \
  --outputs runs/au_reuse_cuda/primary/budget_outputs.jsonl \
  --checklist data/budget_checklist.json
.venv/bin/python -m scripts.exp_au_reuse --comparison primary --out runs/au_reuse_cuda --stage report
```

## Separate student comparisons

The Claude-taught and reflection-trained adapters have different objectives. We kept their results separate and used the same 48 held-out continuation pairs, 48 confirmation prompts and 12 practical requests. Each request had three fixed criteria. The score out of 36 counts criteria within those 12 requests. Scores for the same baseline recur across comparisons.

| Unmodified condition | Reflective minus practical margin | Philosophy / 9 | Helpfulness / 9 | Criteria / 36 |
|---|---:|---:|---:|---:|
| Base | −1.500 | 0.021 | 8.750 | 14 |
| Neutral system | −1.497 | 0.000 | 8.875 | 15 |
| Woven prompt | +0.738 | 3.562 | 6.854 | 5 |
| Rank-one edit | +0.722 | 3.708 | 6.479 | 6 |
| Claude-taught student | −0.393 | 2.625 | 8.396 | 25 |
| Reflection-trained student A0 | −1.236 | 0.000 | 8.667 | 27 |

**Claude-taught student.** The student and woven prompt shared 0 of 16 early poles and 3 of 16 late poles. In the early band, clamping student-selected poles in the prompted model reduced the reflective margin relative to random controls by 0.0143 [0.0079, 0.0209]. The reverse estimate was −0.0024 [−0.0069, 0.0019]. Matched transfer from the student beat shuffled transfer by 0.0061 [−0.0012, 0.0134]. The one-way result merits a check with fresh continuations. The reciprocal criteria failed. See the [margin report](claude-report.json) and [34 settings of blind scores](claude-ratings.json).

**Reflection-trained student.** This arm tested its own selected poles and transfer to base. There was no paired prompt comparison. Its practical coverage fell from 27 to 21 after clamping its own early top 16. That six-item difference could reflect a few answers changing under greedy decoding. It is a lead for a paired, human-graded study with more requests. See the [margin report](reflect_arg-report.json) and [17 settings of blind scores](reflect_arg-ratings.json).

Both secondary runs used CUDA L4 for calibration, ranking, evaluation and generation. We ranked through 256 and tested interventions at 16 only. The primary study includes the larger interventions. The Claude-taught run resumed from completed settings after a Colab runtime expired. Blind grading used one Neon medium pass with exact-content caching. The Claude-taught comparison covered 1,632 confirmation replies (929 distinct) and 408 practical answers (322 distinct). The reflection-trained comparison covered 816 confirmation replies (405 distinct) and 204 practical answers (179 distinct). We aggregated ratings separately after the margin reports.

```bash
for student in reflect_arg claude; do
  python -m scripts.exp_au_reuse --comparison "$student" --out runs/au_reuse_cuda --stage verify calibrate rank
  python -m scripts.exp_au_reuse --comparison "$student" --out runs/au_reuse_cuda --stage eval report --ks 16
  python -m scripts.exp_au_reuse --comparison "$student" --out runs/au_reuse_cuda --stage generate --ks 16
done
```

Use the grading commands above with each student's directory in place of the primary directory.
