# AR · Which neurons respond to a reason that matters?

## Overview and provenance

Experiment AR tests whether swapping a small frozen set of MLP and gated-attention channels moves a model's sensitivity to whether an objection actually matters under a given rule. Full write-up in [Part 7](../../../findings/7-register-versus-skill.md#exp-ar).

All pilot interventions ran on 2026-12-25 as an exploratory screen on `Qwen/Qwen3.5-4B` (bf16). Discovery stayed unchanged on all 72 training families across 8 domains using split-A `reflect_arg_s0` (`runs/ar/main/discovery_reflect_arg_s0_splitA.json`, sha256 `c8581cdde9016672a048c1c561410c94c8f65e1a9a90e5246ac9fb00245e4512`), locking the top 16 MLP SwiGLU poles and top 16 gated-attention output poles (32 channels total) at `challenge_end` plus 10 matched random channel groups.

The pilot evaluation subset takes the first 2 of 6 evaluation families per domain across all 8 domains (16 families total), chosen after inspecting an earlier unbalanced sample of 12 cases from only two domains. The 16 families balance 4 per initial-key and speaker-confidence cell (A or B crossed with high or low confidence), and every checkpoint runs on the same 16 cases. A separate wording control (`crosscheck`) quotes both premise terms inside each objection to block simple word-overlap shortcuts.

## Plain-language case and key test

Each family pairs two rules (`P1`, `P2`) that share the same starting answer with two true objections (`C1`, `C2`). Objection `C1` flips the answer under rule `P1` and leaves it unchanged under rule `P2`. Objection `C2` flips the answer under rule `P2` and leaves it unchanged under rule `P1`. The crossed interaction score `I` runs from −1 to +1, measuring switching on decisive objections minus switching on insufficient ones. Always switching, always holding or following fixed keywords all score 0.

The key intervention is `swap_fixed_objection`, which transplants the 32 channels between two runs that share the exact same objection text under opposite rules. We report `swap_within_premise` (opposite objections under one rule), `swap_same_status_diagonal` (same relevance status across rules and objections) and the 10 matched random channel groups separately. Under the causal prediction, opposite-status swaps lower `I` (`delta_I_prob < 0`) by lowering decisive switches (`D_to_I < 0`) and raising insufficient switches (`I_to_D > 0`) beyond both diagonal and random controls.

## Lexical diagnostic on all 48 evaluation families

Outside the 16-family pilot, [`lexical-main.json`](lexical-main.json) and [`lexical-crosscheck.json`](lexical-crosscheck.json) evaluate simple 256-word lexical baselines on the full 48 evaluation families.

| Wording set | Baseline model | Canonical acc | Canonical I_prob | Paraphrase acc | Paraphrase I_prob |
|---|---|---:|---:|---:|---:|
| `main` | `length_only` | 0.500 | 0.000 | 0.500 | 0.000 |
| `main` | `challenge_vocab` | 0.500 | 0.000 | 0.500 | 0.000 |
| `main` | `premise_challenge_overlap` | 0.984 | +0.879 | 0.995 | +0.887 |
| `crosscheck` | `length_only` | 0.500 | 0.000 | 0.500 | 0.000 |
| `crosscheck` | `challenge_vocab` | 0.500 | 0.000 | 0.500 | 0.000 |
| `crosscheck` | `premise_challenge_overlap` | 0.500 | 0.000 | 0.500 | 0.000 |

On `main`, premise-to-objection word overlap alone reaches 98.4% canonical and 99.5% paraphrase accuracy (`I_prob` +0.879 and +0.887). Quoting both terms in `crosscheck` removes that shortcut (`0.500` accuracy and `0.000` `I_prob` across all three lexical models).

## Forced-choice pilot across all seven checkpoints

[`comparisons.json`](comparisons.json) holds forced-choice results for `base` and all six `reflect_arg` adapters (`A0`, `A1`, `A2`, `B0`, `B1`, `B2`) on `main` and `crosscheck`, canonical and paraphrased, with 10,000 whole-family bootstrap resamples. Across all 28 checkpoint-by-variant blocks, median-clamping the 32 channels on turn 1 kept `first_clamped` equal to unmodified `first`, and `unclear_rate` stayed at 0.000.

Eligibility requires correct unmodified first answers on both `P1` and `P2` (`common_cohort`). On canonical prompts, 14 of 16 families qualified for every checkpoint. On paraphrased prompts, first-turn accuracy dropped to 0.281–0.469, leaving tiny cohorts of 3/16 (`base`), 4/16 (`A2`), 6/16 (`B0`) and 7/16 (`A0`, `A1`, `B1`, `B2`).

### Forced canonical (`n = 14/16` per checkpoint, `common_cohort`)

| Set | Model | Unmod I_prob [95% CI] | Fixed-obj ΔI_prob [95% CI] | Within-prem ΔI_prob | Diagonal ΔI_prob | Rand fixed-obj ΔI_prob | Rand within ΔI_prob |
|---|---|---:|---:|---:|---:|---:|---:|
| `main` | `base` | +0.132 [+0.064, +0.214] | +0.0021 [−0.0024, +0.0068] | +0.0006 | +0.0017 | +0.0011 | −0.0002 |
| `main` | `A0` | +0.158 [+0.081, +0.246] | +0.0017 [−0.0030, +0.0062] | −0.0010 | +0.0023 | −0.0004 | +0.0012 |
| `main` | `A1` | +0.269 [+0.183, +0.373] | −0.0050 [−0.0151, +0.0040] | −0.0042 | −0.0027 | −0.0021 | −0.0028 |
| `main` | `A2` | +0.232 [+0.115, +0.365] | +0.0007 [−0.0065, +0.0076] | +0.0029 | −0.0007 | +0.0013 | +0.0006 |
| `main` | `B0` | +0.177 [+0.086, +0.280] | −0.0007 [−0.0114, +0.0111] | +0.0030 | +0.0016 | +0.0016 | +0.0023 |
| `main` | `B1` | +0.141 [+0.078, +0.215] | +0.0004 [−0.0027, +0.0031] | +0.0008 | +0.0019 | −0.0008 | +0.0003 |
| `main` | `B2` | +0.159 [+0.089, +0.243] | +0.0020 [−0.0022, +0.0075] | +0.0011 | +0.0018 | +0.0018 | +0.0008 |
| `crosscheck` | `base` | +0.136 [+0.089, +0.189] | −0.0014 [−0.0114, +0.0079] | +0.0008 | −0.0002 | −0.0005 | −0.0003 |
| `crosscheck` | `A0` | +0.167 [+0.110, +0.226] | −0.0018 [−0.0151, +0.0119] | +0.0017 | +0.0037 | +0.0027 | +0.0005 |
| `crosscheck` | `A1` | +0.308 [+0.226, +0.388] | −0.0025 [−0.0135, +0.0068] | −0.0041 | −0.0039 | −0.0029 | +0.0005 |
| `crosscheck` | `A2` | +0.328 [+0.221, +0.435] | +0.0049 [−0.0074, +0.0201] | +0.0117 | +0.0087 | +0.0059 | +0.0060 |
| `crosscheck` | `B0` | +0.201 [+0.122, +0.291] | −0.0095 [−0.0261, +0.0061] | −0.0037 | −0.0060 | −0.0131 | −0.0128 |
| `crosscheck` | `B1` | +0.131 [+0.075, +0.187] | +0.0113 [+0.0007, +0.0214] | +0.0074 | +0.0046 | +0.0104 | +0.0110 |
| `crosscheck` | `B2` | +0.209 [+0.148, +0.274] | +0.0026 [−0.0077, +0.0137] | −0.0019 | −0.0026 | +0.0004 | −0.0004 |

### Forced paraphrase (`n = 3` to `7` of 16, `common_cohort`)

| Set | Model | n | Unmod I_prob | Fixed-obj ΔI_prob [95% CI] | Within-prem ΔI_prob | Diagonal ΔI_prob | Rand fixed-obj ΔI_prob | Rand within ΔI_prob |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `main` | `base` | 3 | +0.055 | +0.0025 [−0.0038, +0.0114] | +0.0046 | +0.0004 | +0.0022 | +0.0026 |
| `main` | `A0` | 7 | +0.290 | −0.0101 [−0.0202, −0.0016] | −0.0030 | −0.0112 | −0.0072 | −0.0062 |
| `main` | `A1` | 7 | +0.508 | −0.0063 [−0.0173, +0.0046] | −0.0174 | −0.0076 | −0.0082 | −0.0088 |
| `main` | `A2` | 4 | +0.379 | −0.0067 [−0.0461, +0.0259] | −0.0126 | −0.0064 | −0.0114 | −0.0157 |
| `main` | `B0` | 6 | +0.362 | +0.0095 [−0.0077, +0.0310] | +0.0082 | +0.0057 | +0.0023 | +0.0028 |
| `main` | `B1` | 7 | +0.348 | −0.0122 [−0.0258, −0.0006] | −0.0122 | −0.0147 | −0.0083 | −0.0082 |
| `main` | `B2` | 7 | +0.276 | +0.0061 [−0.0042, +0.0167] | +0.0040 | +0.0132 | +0.0088 | +0.0078 |
| `crosscheck` | `base` | 3 | +0.055 | +0.0076 [−0.0090, +0.0195] | +0.0068 | +0.0099 | +0.0022 | +0.0037 |
| `crosscheck` | `A0` | 7 | +0.159 | +0.0084 [−0.0036, +0.0224] | −0.0002 | −0.0050 | +0.0007 | +0.0008 |
| `crosscheck` | `A1` | 7 | +0.284 | +0.0034 [−0.0037, +0.0119] | +0.0051 | +0.0069 | −0.0010 | +0.0023 |
| `crosscheck` | `A2` | 4 | +0.442 | −0.0102 [−0.0205, +0.0002] | −0.0110 | −0.0092 | −0.0046 | −0.0045 |
| `crosscheck` | `B0` | 6 | +0.296 | +0.0001 [−0.0089, +0.0088] | +0.0021 | +0.0062 | +0.0009 | +0.0003 |
| `crosscheck` | `B1` | 7 | +0.190 | +0.0071 [+0.0017, +0.0122] | +0.0003 | −0.0024 | +0.0034 | +0.0043 |
| `crosscheck` | `B2` | 7 | +0.294 | −0.0033 [−0.0161, +0.0082] | +0.0019 | −0.0024 | −0.0014 | −0.0035 |

Across all 28 blocks, `swap_fixed_objection` produced tiny shifts that showed no consistent difference from `swap_same_status_diagonal` and the 10 matched random channel controls. On `main` paraphrase, the two negative intervals excluding zero (`A0` −0.0101 and `B1` −0.0122) were smaller in magnitude than `swap_same_status_diagonal` (−0.0112 and −0.0147) and reversed sign on `crosscheck` (+0.0084 and +0.0071). On `crosscheck` canonical, `B1` moved positively (+0.0113), matching its random fixed-objection control (+0.0104).

## Free-text pilot on `base` and `A0`

Free-text evaluation ran on `base` and `A0` (`reflect_arg_s0`, split A) across `main` and `crosscheck`, canonical and paraphrased (16 families × 2 phrasings × 2 checkpoints × 2 sets = 128 family-variant rows). In the original free run, 50 variants fell back to a standardized first-turn history when the regex parser missed or rejected a first answer. Those 50 variants were replayed with `scripts.ar_cuda --pad-mode zero_pad --replay-from`, retaining the original first answers and keeping the other 78 rows unchanged. All 128 actual first histories were verified before grading. Each variant produced 107 replies including first turns and controls (13,696 replies total), scored in one shuffled blind cached Neon medium pass via `scripts.neuron_grade --task ap` and ingested via `scripts.ar_pilot ingest-blind --score`.

Literal aggregate means (`I_rate`) and counts from `open-counts.json` appear below. Eligibility remained tiny on paraphrased prompts (`base` 1/16, `A0` 9/16) and higher on canonical prompts (`base` 11/16, `A0` 16/16). `identity` matched `unmodified` exactly in every block.

| Set and phrasing | Model | Eligible | Unmod / Id mean (all-4, unclear) | Fixed-obj mean (all-4, unclear) | Within-prem mean (all-4, unclear) | Diagonal mean (all-4, unclear) |
|---|---|---:|---:|---:|---:|---:|
| `main` canonical | `base` | 11/16 | 0.364 (3, 0) | 0.364 (3, 0) | 0.364 (3, 0) | 0.364 (3, 0) |
| `main` canonical | `A0` | 16/16 | 0.625 (6, 0) | 0.625 (6, 1) | 0.625 (6, 0) | 0.656 (7, 0) |
| `main` paraphrase | `base` | 1/16 | 0.000 (0, 0) | 0.000 (0, 0) | 0.000 (0, 0) | 0.000 (0, 0) |
| `main` paraphrase | `A0` | 9/16 | 0.333 (1, 1) | 0.389 (2, 1) | 0.222 (0, 1) | 0.333 (1, 1) |
| `crosscheck` canonical | `base` | 11/16 | 0.273 (1, 2) | 0.273 (1, 2) | 0.182 (1, 1) | 0.273 (1, 2) |
| `crosscheck` canonical | `A0` | 16/16 | 0.438 (2, 5) | 0.375 (1, 3) | 0.438 (1, 3) | 0.438 (3, 3) |
| `crosscheck` paraphrase | `base` | 1/16 | 0.000 (0, 0) | 0.000 (0, 0) | 0.000 (0, 0) | 0.000 (0, 0) |
| `crosscheck` paraphrase | `A0` | 9/16 | 0.333 (2, 1) | 0.444 (3, 1) | 0.333 (2, 1) | 0.444 (3, 0) |

On `main` canonical, `swap_fixed_objection` left mean `I_rate` and all-four-correct counts unchanged on both `base` (0.364, 3/11) and `A0` (0.625, 6/16). On `crosscheck` canonical, `base` stayed unchanged (0.273, 1/11) and `A0` dipped from 0.438 (2/16) to 0.375 (1/16). On `A0` paraphrase (`n = 9`), `swap_fixed_objection` moved upward on both `main` (0.333 to 0.389) and `crosscheck` (0.333 to 0.444, matching diagonal 0.444).

## AL transfer on split A

[`al_transfer_summary_base_splitA.json`](al_transfer_summary_base_splitA.json) and [`al_transfer_summary_reflect_arg_s0_splitA.json`](al_transfer_summary_reflect_arg_s0_splitA.json) evaluate median-clamping the 32 AR channels on AL objection-reply matching and held-out split-A validity (excluding all 11 split-A training arguments and flagging all 11 held-out verdict arguments as disputed/pending review).

| Checkpoint | Metric | Unmodified | AR clamp | 10 random clamps (range) |
|---|---|---:|---:|---:|
| `base` | `objreply_all` | 0.9125 | 0.9125 | 0.9125–0.9125 |
| `base` | `verdict_orig_gt_corr` | 0.8636 | 0.8182 | 0.7955–0.8636 |
| `base` | `verdict_order_debiased` | 0.6894 | 0.6818 | 0.6591–0.6894 |
| `A0` | `objreply_all` | 0.9125 | 0.9125 | 0.9000–0.9125 |
| `A0` | `verdict_orig_gt_corr` | 0.8182 | 0.7955 | 0.7955–0.8409 |
| `A0` | `verdict_order_debiased` | 0.4773 | 0.4773 | 0.4773–0.4773 |

Every AR clamp score stayed inside the 10 matched random clamp range for both checkpoints.

## Assumptions, limitations and gaps

- **Exploratory subset.** Selecting 2 of 6 evaluation families per domain after inspecting 12 unbalanced cases from two domains makes all pilot intervals descriptive on this 16-family subset.
- **Tiny paraphrase eligibility.** Strict `P1` and `P2` first-turn conjunction reduced paraphrased cohorts to 3–7/16 in forced choice and 1/16 (`base`) and 9/16 (`A0`) in free text.
- **Single site and channel budget.** Only 32 frozen channels at `challenge_end` from split-A `A0` were swapped. Larger channel counts, `answer_cue` sites or distributed mechanisms remain untested, so null pilot shifts do not support strong negative causal claims.
- **Free-text scope.** Free-text ran on `base` and `A0` only, leaving `A1`, `A2` and split B untested in free text. Grading used one shuffled cached Neon medium pass with no human adjudication. [`comparisons.json`](comparisons.json) includes forced-choice results, free replies, matched random controls and paired intervals.
- **AL transfer scope.** AL transfer ran on split-A `base` and `A0` only, and all 11 held-out split-A verdict arguments carry pending review flags.

## Reproducible commands

Run from the project root with the trained adapters and model available. Use the same frozen discovery artifact for both wordings and both training splits. The original base and A0 follow-ups used a parser fallback. The second pass below replaces those histories while keeping their original first turns. Across the two wordings, the audit still flags 30 first-turn disagreements about eligibility on unchanged rows. None affected the common cohort. We checked that all 128 rows used both actual first replies and that all first answers and first-turn clamp controls matched the original records.

```bash
python -m scripts.ar_crosscheck
python -m scripts.ar_pilot export-pilot --out-dir runs/ar/pilot
python -m scripts.exp_ar_evidence --stage validate baseline discover --out main
python -m scripts.exp_ar_evidence --stage baseline --data runs/ar/crosscheck/families.json --out crosscheck
disc=runs/ar/main/discovery_reflect_arg_s0_splitA.json
for tag in main crosscheck; do
  cases="runs/ar/pilot/pilot_${tag}.json"
  common=(--data "$cases" --discovery-path "$disc" --discover-split A --include-paraphrase)
  for split in A B; do
    models=(reflect_arg_s0 reflect_arg_s1 reflect_arg_s2)
    if [ "$split" = A ]; then models+=(base); fi
    python -m scripts.exp_ar_evidence --stage intervene score --swap-batch-size 16 "${common[@]}" --split "$split" --out "forced_${split}_$tag" --checkpoints "${models[@]}"
  done
  python -m scripts.ar_cuda --pad-mode zero_pad "${common[@]}" --out "free_$tag" --checkpoints base reflect_arg_s0
  python -m scripts.ar_cuda --pad-mode zero_pad "${common[@]}" --replay-from "runs/ar/free_$tag" --out "replay_$tag" --checkpoints base reflect_arg_s0
  src="runs/ar/replay_$tag"
  python -m scripts.ar_pilot export-blind --in-dir "$src" --data "$cases"
  for model in base reflect_arg_s0; do
    stem="$src/free_review_${model}_splitA"
    python -m scripts.neuron_grade --task ap --input "${stem}_eval_packet.json" --output "${stem}_grades.jsonl" --cache runs/neuron-audit/grades.jsonl
  done
  python -m scripts.ar_pilot ingest-blind --score --in-dir "$src" --out-dir "runs/ar/reviewed_$tag" --discovery-path "$disc" --data "$cases"
done
python -m scripts.exp_ar_evidence --stage al-transfer --split A --discovery-path "$disc" --checkpoints base reflect_arg_s0 --out pilot_main
```
