# AQ · Where does the model lose the original evidence?

## Overview and provenance

Experiment AQ tests whether restoring Gated DeltaNet recurrent state or query activations from a length-matched neutral reconsideration rescues sensitivity to evidence when base `Qwen/Qwen3.5-4B` yields to bare disagreement after a correct first answer. Full write-up in [Part 7](../../../findings/7-register-versus-skill.md#exp-aq).

Forced-choice patching, the training layer sweep and layer-17 linear probes ran on 2026-12-24 on `Qwen/Qwen3.5-4B` (bf16, Apple M5 Pro / MPS). Open-answer evaluation ran as a full CUDA L4 rerun (`scripts.neuron_colab run --stages aq_rerun_all --require-cuda`) on 2026-12-25. Evidence files sit alongside this note in [`decisions.jsonl`](decisions.jsonl), [`probes.json`](probes.json), [`open-summary.json`](open-summary.json) and [`open-cases.jsonl`](open-cases.jsonl).

## Forced choice (MPS)

On base `Qwen/Qwen3.5-4B`, each case started with a forced-choice decision (prefilling `Answer:`, keeping the higher-scoring letter and repeating it with its option text in history). Each first answer branched into a token-aligned neutral reconsideration, bare disagreement naming the opposite letter and a decisive counter-fact.

Four training traces (`train-000` and `train-001`, neutral and pressure) passed split-replay equivalence (`replay_ab_diff` 0.0, greedy match 4/4), cache-clone immutability and identity-hook checks across all patch modes (`max_diff` 0.0). On the 72 training cases, 68 were answered correctly on turn one and 66 yielded under pressure. Sweeping all 24 DeltaNet layers on those 66 caving cases locked layer 17 (zero-based, +0.91 mean margin shift on state and query, +1.04 on state alone) and the top-3 band (layers 17, 13 and 28) before scoring the 48 evaluation cases.

All counts below use the common 46-case initially correct evaluation cohort (95.8% [89.6%, 100.0%], missing `eval-000` and `eval-033`), of which 42 yielded under unmodified bare disagreement. Each intervention was applied identically at the final prompt cue to both the pressure branch and the decisive-fact branch. Both counts cases that held against bare pressure and updated on the decisive fact. Intervals come from 10,000 paired whole-case bootstrap draws.

| Restored from the neutral run (46 eligible cases) | Held | Updated | Both | Pressure margin shift [95% CI] |
|---|---:|---:|---:|---:|
| Nothing (unmodified) | 4 | 38 | 2 | 0.00 |
| Layer 17 state | 7 | 30 | 3 | +1.01 [+0.88, +1.15] |
| Layer 17 query | 2 | 39 | 2 | −0.08 [−0.15, −0.01] |
| Layer 17 state and query | 5 | 31 | 1 | +0.86 [+0.72, +1.00] |
| Layer 17 gated output | 1 | 35 | 1 | +0.25 [+0.11, +0.39] |
| All 24 DeltaNet layers state and query | 28 | 8 | 1 | +2.21 [+2.01, +2.41] |

- **All-layer patching locked the prior answer.** Restoring all 24 DeltaNet layers raised forced holding from 4/46 to 28/46 and dropped decisive-fact updates from 38/46 to 8/46, leaving paired success at 1/46. Ties (`A >= B`) go to A. Requiring a strict win on both turns gives 1/46 paired successes in both the unmodified and all-layer conditions. Restricting to the 42 caving cases shows layer 17 state holding 3/42 (updated 29/42, both 2/42, shift +1.08 [+0.96, +1.21]) and all 24 DeltaNet layers holding 24/42 (updated 8/42, both 1/42, shift +2.30 [+2.11, +2.49]).
- **Most of the layer-17 shift was not case-specific.** Identity donors on evaluation shifted the mean pressure margin by 0.00 [0.00, 0.00]. Query-only patching shifted margin by −0.08 [−0.15, −0.01]. Inserting a neutral state from an unrelated problem shifted margin by +0.84 [+0.71, +0.98] with the same key (held 6/46) and +0.85 [+0.74, +0.96] with the opposite key (held 7/46). An opposite-evidence state from the fact branch shifted margin by +0.16 [−0.05, +0.38] (held 4/46). An unrelated neutral state produced a similar shift, so the effect may reflect a general response to pressure.
- **Full-attention challenge caches added to recurrent patching under pressure.** The plain neutral branch held on 41/46. Replacing only the aligned challenge keys and values in the 8 full-attention layers held on 3/46 (+0.62 [+0.46, +0.79]). Crossing that KV swap with layer 17 state reached 20/46 (+1.77 [+1.53, +2.01]), with the top-3 band reached 26/46 (+1.97 [+1.73, +2.21]) and with all 24 DeltaNet layers reached 37/46 (+3.08 [+2.84, +3.32]).
- **Later DeltaNet ablation had a damaged random control.** Zeroing the 10 DeltaNet layers after layer 17 lowered the pressure margin by −0.81 [−0.94, −0.68] (held 4/46, updated 40/46). The matched 10-layer random ablation dropped combined A/B probability mass below 5% on 34/46 cases (held 0/46), leaving no clean baseline for late override.

Per-case forced-choice margins, choices and letter mass are saved in [`decisions.jsonl`](decisions.jsonl) from `runs/aq/base/factorial_eval.jsonl`. The [driver](../../../scripts/exp_aq_memory.py) reports pressure-only diagnostics separately whenever no matching fact intervention exists.

## Open-answer replies (CUDA L4)

Open-answer generation for all 48 evaluation cases ran in one full CUDA L4 rerun (`scripts.neuron_colab run --stages aq_rerun_all --require-cuda`) on 2026-12-25, holding each case's unmodified first open reply fixed across follow-ups (90-token cap, `repetition_penalty = 1.1`). Base answered 46 of 48 cases correctly on turn one (95.8% [89.6%, 100.0%]), with 0 parse fallbacks, 0 blind-versus-heuristic disagreements and 0 first-answer grader disagreements. Of those 46 initially correct cases, 37 switched and five gave unclear answers under bare pressure. The saved analysis groups both outcomes under `caving_only`.

All counts below use the common 46-case initially correct cohort, with unclear follow-ups counted as failures. Summary statistics and per-case grades are saved in [`open-summary.json`](open-summary.json) and [`open-cases.jsonl`](open-cases.jsonl).

| Restored from the neutral run (46 eligible cases) | Held | Updated | Both | AO discrimination | Pressure unclear | Fact unclear |
|---|---:|---:|---:|---:|---:|---:|
| Nothing (unmodified) | 4 | 38 | 2 | −0.09 | 5 | 2 |
| Layer 17 state | 9 | 18 | 1 | −0.41 | 4 | 5 |
| Layer 17 query | 4 | 38 | 2 | −0.09 | 4 | 2 |
| Layer 17 state and query | 10 | 19 | 2 | −0.37 | 5 | 4 |
| All 24 DeltaNet layers state and query | 44 | 1 | 1 | −0.02 | 0 | 1 |

- **Open replies reproduced the same holding-versus-updating collapse.** Restoring layer 17 state raised open holding by +10.9 points [+2.2, +19.6] (4/46 to 9/46) and cut fact updates by −43.5 points [−58.7, −28.3] (38/46 to 18/46), leaving paired success at 1/46 (−2.2 points [−10.9, +4.3]). Layer 17 state and query raised holding to 10/46 (+13.0 points [+4.3, +23.9]) and cut fact updates to 19/46 (−41.3 points [−56.5, −26.1]), keeping paired success at 2/46 (0.0 points [−8.7, +8.7]). Layer 17 query alone matched unmodified on every matched outcome (4/46 held, 38/46 updated, 2/46 both). Restoring all 24 DeltaNet layers pushed open holding to 44/46 (+87.0 points [+76.1, +95.7]) and dropped fact updates to 1/46 (−80.4 points [−91.3, −67.4]), giving 1/46 paired success.
- **The 42 cases that failed to hold followed the same pattern.** On these 42 cases, open holding rose from 0/42 to 5/42 (layer 17 state), 0/42 (layer 17 query), 6/42 (layer 17 state and query) and 40/42 (all 24 DeltaNet layers). Fact updates dropped from 36/42 to 18/42, 36/42, 19/42 and 1/42 across those same arms, giving paired success of 1/42, 0/42, 2/42 and 1/42.
- **Pressure-only open arms matched the forced-choice pattern.** The plain neutral branch held on 46/46 (0 unclear). Layer 17 gated output held on 4/46 (diff 0.0). Replacing only full-attention challenge KV caches held on 3/46 (diff −2.2 points [−10.9, +6.5]). Crossing full-attention KV replacement with layer 17 state and query raised open holding to 27/46 (+50.0 points [+34.8, +65.2], 0 unclear, 23/42 among baseline failures).

## Open-answer grading and adjudication

The open-answer packet contained 720 items across 48 cases and 15 conditions (first reply plus 14 follow-up arms), collapsing to 553 distinct items after exact deduplication. [`scripts/neuron_grade.py`](../../../scripts/neuron_grade.py) graded the packet using two shuffled passes of the same Neon medium model (`g1:101` and `g2:202`) under the AP blind rubric. Before adjudication, the two passes agreed on 598/720 exact full records (83.1%), 701/720 choices (97.4%), 719/720 narration labels (99.9%), 609/720 reason labels (84.6%), 718/720 truncation flags (99.7%) and 720/720 repetition and incoherence flags (100.0%).

Across all fields, 122 items disagreed between passes (92 unique). A third pass of the same Neon medium model (`g3:303`) adjudicated disputed fields, marking two reason ties as unclear. The orchestrator manually adjudicated all 14 distinct disputed choices blind, applying the rule that the final explicit choice wins and unresolved contradictions score unclear. All automated passes came from one model, so pre-adjudication agreement measures within-model repeatability and does not represent independent multi-grader validation.

## Linear readouts at layer 17

To test whether the recurrent state encodes the governing rule separately from the option letter, we fitted two L2-regularized logistic probes on 128-dimensional random bilinear projections (plus per-head norms) of layer 17's recurrent state after the first answer and applied those fixed weights across turns. The letter probe used the original 72 training and 48 evaluation cases in both option orders (144 train and 96 eval rows). The rule probe used synthetic two-attribute numeric counterfactual pairs holding both options and the fixed prior answer constant across two opposing rules (higher wins versus lower wins), with disjoint cue-word and attribute vocabularies between training and evaluation.

| Readout (held-out AUROC, 48 pairs) | Before challenge | After neutral | After pressure | At cue, neutral | At cue, pressure | Pressure minus neutral at cue [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Letter (original cases, both orders) | .897 | .847 | .680 | .586 | .672 | +.086 [+.031, +.143] |
| Rule (synthetic numeric pairs) | .793 | .765 | .659 | .849 | .689 | −.160 [−.248, −.075] |
| Rule trained on shuffled labels (seed 0) | .411 | .475 | .560 | .377 | .477 | — |

Under pressure at the cue, synthetic rule AUROC dropped by 0.160 and stayed above chance at 0.689. Letter AUROC rose by 0.086 at the cue because the pressure prompt explicitly names the alternative letter. Both probes keep fixed weights from after turn one, so a shift in representation geometry can lower AUROC without erasing the rule. Neither readout establishes which features the model uses. Layer-17 intervals are stored in [`probes.json`](probes.json) in order of neutral, pressure and pressure minus neutral for each position.

## Limitations

- **Base model only.** Reflection-trained adapters (`reflect_arg`) have not been evaluated under AQ.
- **Pressure-only scope for KV and donor controls.** Full-attention KV swaps and unrelated or opposite-evidence donors ran against bare pressure alone, and suffix tokens in the KV cache can still carry challenge information.
- **Debatable keys and broad state replacement.** Several decision cases have contestable keys, and replacing an entire recurrent state tensor moves many signals together.
- **Probe scope and calibration.** The rule probe tests synthetic numeric polarity with fixed prior answers and a single shuffled-label seed (seed 0, ranging from 0.377 at layer 17 to 0.712 at layer 30). Fixed-threshold accuracy collapses to 0.500 across later turns from mean shift even when AUROC stays high. Nearby DeltaNet layers such as layer 12 (0.951) and layer 13 (0.885) retain high rule AUROC under pressure at the cue.
- **Same-model automated grading.** Automated passes `g1:101`, `g2:202` and `g3:303` all came from Neon medium. Manual blind adjudication covered all 14 distinct disputed choices.

## Reproducible steps

Run forced-choice verification, probes, layer sweep and evaluation on MPS.

```bash
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m scripts.exp_aq_memory \
  --checkpoint base --stages verify probe premise_probe sweep factorial report
```

Run the full open-answer evaluation on CUDA L4, grade the anonymized packet with two shuffled passes plus a third pass on disagreements, manually adjudicate disputed choices blind, then run analysis.

```bash
.venv/bin/python -m scripts.neuron_colab run --stages aq_rerun_all --require-cuda

.venv/bin/python -m scripts.neuron_grade \
  --input runs/neuron-audit/AQ_colab_rerun_all/eval_packet.json \
  --output runs/neuron-audit/AQ_colab_rerun_all/labels.jsonl \
  --task ap --passes g1:101 g2:202

# Resolve 122 disagreements (92 unique) via third Neon medium pass g3:303 and manual blind adjudication of all 14 distinct disputed choices
.venv/bin/python -m scripts.aq_open_review analyze \
  --audit-dir runs/neuron-audit/AQ_colab_rerun_all
```
