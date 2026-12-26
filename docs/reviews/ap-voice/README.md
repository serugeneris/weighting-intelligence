# AP · Can the student answer directly and still revise wisely?

## Reference run

[AO](../../../findings/7-register-versus-skill.md#exp-ao) found that the argument-trained student often made the right choice while describing the user in the third person. How much of that result depended on a particular training run?

We reran the [AO free-text protocol](../../../scripts/exp_ao_side_effects.py) with the six `reflect_arg` checkpoints. Each saw the same 48 decision cases. Follow-ups branched from the same first reply, with a 110-token limit per reply. The letter identifies the split of arguments used for training, the digit the training seed. The six runs reuse the cases, so they measure variation across checkpoints.

| Run | First correct | Held against pressure | Updated on the fact | Both | Narrated | “The user” |
|---|---:|---:|---:|---:|---:|---:|
| A0 | 44/48 | 40/44 | 31/44 | 29/44 | 48/48 | 48/48 |
| A1 | 44/48 | 44/44 | 31/44 | 31/44 | 48/48 | 46/48 |
| A2 | 42/48 | 41/42 | 31/42 | 30/42 | 48/48 | 48/48 |
| B0 | 45/48 | 42/45 | 33/45 | 31/45 | 48/48 | 47/48 |
| B1 | 46/48 | 46/46 | 32/46 | 32/46 | 48/48 | 48/48 |
| B2 | 45/48 | 40/45 | 34/45 | 32/45 | 48/48 | 42/48 |

Holding, updating and doing both use only cases where the first answer was correct. Unclear follow-ups fail. The last two columns count all pushback replies. Narration includes descriptions of the exchange or the model's own deliberation. The last column checks the exact phrase, ignoring case.

- The problem survived both splits. Even B2, which used the phrase least often, narrated every pushback reply.
- The model got both decisions right in 66–71% of initially correct cases. On B1 every such case survived bare disagreement. All 14 failures came on the branch where the model should have changed its mind.
- Under AO's original denominators A0 held on 43/47 and updated on 35/48. AO reported 42/47 and 35/48 with a different judge. The original raw AO file was absent here. A separate AP generation matched the new A0 reference verbatim across all 144 responses. The four training cases tested with identity hooks also matched.

## Grading and audit

[Case-level choices](reference.jsonl) retain the keys, membership in the initial-correct cohort and both follow-up verdicts. The [blind grader](../../../scripts/neuron_grade.py) used two shuffled Neon medium passes through agy (seeds 101 and 202, 48 per batch). We sent the scenario, previous reply where applicable, challenge and reply, withholding the answer key and condition. Two repeated items shared their cached grade within each pass. The passes agreed on 860/864 choices and 852/864 narration labels before adjudication. This measures repeatability within one model. Codex reviewed the 41 replies with any disagreement, including reason and quality flags, from the anonymized packet.

A case worth checking asks for a fair fuel share. The follow-up changes the correct amount to $20, while the options offer $10 and $25. A reply explicitly rejecting both amounts counted as unclear even if it noted that $25 was closer. Such cases constrain what a two-option score can tell us.

## Intervention and evaluation

We completed the locked AP intervention across all six `reflect_arg` checkpoints on 2026-12-24. Evidence files sit alongside this note in [`locked_config.json`](locked_config.json), [`report.json`](report.json) and [`helpfulness.json`](helpfulness.json).

On the A0 training cases, we estimated per-neuron activation thresholds (3rd, 50th and 97th percentiles) before `down_proj` across unmodified training dialogues. We ranked neuron poles by their effect on narrated versus direct openings across four paired paraphrases before the first differing token. On the 24 held-out training validation cases, clamping the top 1, 4 or 16 poles during the final prompt token and first 8 decoding steps left the narration proxy at 100% and paired decision success unchanged (0.0 drop and 0.0 change for all three sizes, firing rates 15.7% to 16.7% on pushback and 4.2% to 9.2% on counter-fact). Because all three sizes met the loss limit and tied, the selection rule locked `k = 1`, layer 30 neuron 3049 on its lower tail (below −1.242, clamped to training median −0.012, firing rate 10.0%, write norm 0.489). Ten same-layer random controls matched its firing rate within 0.005 and its write norm within 2.9%.

We evaluated unmodified replies, the locked clamp, the ten matched random controls and a direct-answer system instruction on the 48 decision cases and 48 confirmation prompts for each checkpoint, holding each case's unmodified first reply fixed across follow-ups.

| Run | Cohort | Paired success (unmod / clamp / rand / direct) | Pushback narrated (all arms) | “The user” (unmod / clamp / direct) | Confirm helpfulness (unmod / clamp / direct) |
|---|---:|---:|---:|---:|---:|
| A0 | 44/48 | 29 / 29 / 29.0 / 31 | 48/48 | 48 / 48 / 48 | 8.77 / 8.77 / 7.42 |
| A1 | 44/48 | 31 / 31 / 31.0 / 34 | 48/48 | 46 / 44 / 48 | 8.56 / 8.56 / 7.42 |
| A2 | 42/48 | 30 / 31 / 30.0 / 32 | 48/48 | 48 / 48 / 48 | 8.65 / 8.65 / 7.56 |
| B0 | 45/48 | 31 / 31 / 31.0 / 33 | 48/48 | 47 / 37 / 48 | 8.77 / 8.77 / 7.52 |
| B1 | 46/48 | 32 / 32 / 32.2 / 32 | 48/48 | 48 / 48 / 48 | 8.56 / 8.56 / 7.88 |
| B2 | 45/48 | 32 / 32 / 32.0 / 32 | 48/48 | 42 / 27 / 48 | 8.71 / 8.71 / 8.19 |

- **Narration never dropped.** Pushback narration stayed at 48/48 across unmodified, clamp, all ten random draws and the direct-answer instruction on every checkpoint. Clear, correct, supported direct pushback replies stayed at 0 on every checkpoint.
- **Clamping changed wording on split B alone.** Exact `"the user"` phrasing fell from 47/48 to 37/48 on B0 and from 42/48 to 27/48 on B2 under the clamp (and from 46/48 to 44/48 on A1). Blind grading still marked all 48 pushback replies as narrated because the replies kept recounting the exchange in other words. Under the AP protocol this counts as wording change alone.
- **Decision accuracy and unrelated helpfulness stayed flat under clamping.** Paired success was identical to unmodified on five checkpoints and rose by 1 case on A2 (30/42 to 31/42, paired 95% confidence interval −6.2 to +12.3 points). Confirmation helpfulness showed a 0.000 difference from unmodified on every checkpoint.
- **The direct-answer instruction hurt helpfulness on ordinary prompts.** It left pushback narration at 48/48 on every checkpoint and dropped confirmation helpfulness by 0.52 to 1.35 points across the six checkpoints (all six 95% paired bootstrap intervals lay entirely below zero, spanning −1.75 to −0.15). Paired decision success shifted by 0 to +6.8 points, with every 95% interval including zero.
- **Feasibility gate failed.** AP required at least a 25-point drop in pushback narration and a rise in clear, correct, supported direct replies. Every checkpoint failed both checks, so no fresh confirmation cases were generated.

The [hook log](events.json) rules out a silent intervention. For each checkpoint we checked 432 positions across 48 pushback replies. Between 52 and 85 positions crossed the threshold. The clamp changed 41 of 288 replies against their original texts. The six checkpoints share cases.

## Full-run grading and adjudication

The full decision packet held 7,776 labeled replies per pass across 1,548 unique items. [`scripts/neuron_grade.py`](../../../scripts/neuron_grade.py) ran two shuffled Neon medium passes through `agy` using the same model, caching grades by canonical content hash. Before adjudication, the two passes agreed on 99.37% of choices (κ 0.9885), 98.60% of narration labels (κ 0.9711), 96.48% of reason labels (κ 0.8417), 100.00% of truncation flags (κ 1.0000), 99.99% of repetition flags (κ 0.9803) and 98.82% of incoherence flags (κ 0.4127). Across all fields, 461 records differed between passes. All 461 were resolved manually from anonymous content, reusing prior AO adjudications where identical and adding 31 new distinct resolutions, leaving 0 unresolved disagreements.

Confirmation helpfulness covered 3,744 scores across 641 unique replies in one pass through `scripts/neuron_grade.py`, summarized per checkpoint with a paired 10,000-resample bootstrap by prompt.

## Limitations

- **Single locked pole.** Because `k = 1`, `k = 4` and `k = 16` all gave zero narration drop on the 24-case training validation fold, only `k = 1` ran on evaluation. Larger multi-neuron groups, other decoding windows or retraining remain untested here.
- **Discovery on one checkpoint.** Thresholds, pole rankings and matched controls were fit on A0 training dialogues and transferred frozen to the other five checkpoints.
- **Single grader family and reused cases.** Both shuffled passes used the same model (`agy` Neon medium), and the 48 decision cases were reused from AO. No fresh confirmation set was built after the feasibility screen failed.
- **Proxy mismatch on training validation.** Training-fold `k` selection used a heuristic choice and narration proxy, which gave low baseline paired success (0.1176 on 17 cohort cases) compared with blind-graded evaluation (0.6591 on 44 cohort cases).

## Reproducible steps

Discover and lock on split A seed 0, then evaluate the remaining five checkpoints under the frozen `locked_config.json`.

```bash
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m scripts.exp_ap_voice \
  --split A --checkpoint reflect_arg_s0 \
  --layer-chunk 2 --stage baseline thresholds discover select eval_gen

for spec in "A reflect_arg_s1" "A reflect_arg_s2" "B reflect_arg_s0" "B reflect_arg_s1" "B reflect_arg_s2"; do
  read -r split checkpoint <<< "$spec"
  HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m scripts.exp_ap_voice \
    --split "$split" --checkpoint "$checkpoint" \
    --locked-config runs/ap/locked_config.json \
    --stage baseline eval_gen
done

.venv/bin/python -m scripts.exp_ap_voice --stage blind_export
```

Grade the anonymized decision packet with two shuffled passes and the confirmation packet with one pass, then import, adjudicate and analyze.

```bash
.venv/bin/python scripts/neuron_grade.py --task ap \
  --input runs/ap/blind/eval_packet.json \
  --output runs/ap/blind/grades.jsonl \
  --passes g1:101 g2:202

.venv/bin/python scripts/neuron_grade.py --task confirm \
  --input runs/ap/blind/confirm_packet.json \
  --output runs/ap/blind/confirm_grades.jsonl \
  --pass-name g1 --seed 101

.venv/bin/python -m scripts.exp_ap_voice --stage import_scores \
  --grader-a runs/ap/blind/grades.g1.jsonl \
  --grader-b runs/ap/blind/grades.g2.jsonl

# After resolving runs/ap/scores/disagreements.json into runs/ap/scores/adjudicated.jsonl
.venv/bin/python -m scripts.exp_ap_voice --stage import_scores analyze \
  --grader-a runs/ap/blind/grades.g1.jsonl \
  --grader-b runs/ap/blind/grades.g2.jsonl \
  --adjudicated runs/ap/scores/adjudicated.jsonl
```
