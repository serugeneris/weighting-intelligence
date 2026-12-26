# Second-colon pilot · audit guide

[Design](design.md) · [Script](../../../scripts/colon_factorial.py) · [Scoring](../../../scripts/colon_report.py)

## What a trial means

We use the [AW/AY template](../aw-ay/README.md) with Qwen3.5-4B in bfloat16 on Apple MPS. All blocks are numbered from zero. We score the space-prefixed A and B tokens following the assistant's answer cue. There is no free-text grading. Higher margin means stronger support for the original correct choice. Ties count as neither a reversal nor a preserved answer in strict pattern counts.

Each family has two possible first values and three second values. For example, choose between A = 35 and B = 18, 54 or 92. The paired first value is 75. The rule can be smaller or larger. Both directions of each change are evaluated. With 8 families × 3 instruction languages × 2 rules × 2 initial A values, there are 96 three-question sets and 288 decisions per arm. Rank 0/1/2 means below/between/above. The outside cases have opposite correct choices, so an unconditional preference for A cannot reverse both. A fixed shift of the scores can still move near-boundary choices. Inspect margins alongside flips. The same families recur across all tests. They are the sampling units.

| Family | A values | B below | B between | B above |
|---|---|---:|---:|---:|
| 0 | 35 / 75 | 18 | 54 | 92 |
| 1 | 22 / 62 | 15 | 47 | 83 |
| 2 | 41 / 89 | 24 | 68 | 95 |
| 3 | 16 / 58 | 12 | 34 | 76 |
| 4 | 39 / 51 | 28 | 45 | 66 |
| 5 | 67 / 82 | 55 | 74 | 94 |
| 6 | 23 / 28 | 19 | 26 | 38 |
| 7 | 71 / 78 | 63 | 74 | 88 |

The donor is a separate forward pass ending **at the colon after B**. A single state is reused for all three B values. The input through the colon is token-identical to the corresponding prefix in a full run. Only the selected residual positions after block 8 are replaced. No cached KV or recurrent state is shared between runs. Rule and value alternatives have equal lengths within a language. English uses “Choose the smaller number.”, Spanish “Elige el número menor.” and French “Choisis le plus petit nombre.” or their opposites. The tail after the adjective includes a noun and period in English and French and just the period in Spanish. Language and template are confounded.

**Native** changes the adjective in the original language. **Mapped** fixes the visible rule to smaller on even families and larger on odd families, independently of the requested donor rule. A foreign adjective's 2B block-3 state is projected into the 4B adjective position after block 4, in both donor and recipient. The language cycles through the other two languages by family. The frozen [AY mapping](../av-bc/README.md) excluded the six test adjectives. This is a second input route into the same 4B network. It is not an independent model replication.

## Arm codes

Read three-bit codes as text. Each 1 switches one input relative to the unmodified choice. All factorial arms patch both the tail and the second colon. The three bits in order are

1. **Tail rule** — switch the instruction ending to the opposite rule.
2. **Colon rule** — obtain the second colon from the opposite rule.
3. **Colon number** — obtain that colon from the alternative A value.

The adjective itself stays untouched at block 8. Thus 000 is identity replay, 001 changes only A at the colon, 010 only its rule, 100 only the tail rule, 110 both rule inputs and 111 both rules plus the colon's number. Compare 110 to 100 to isolate what changing the colon adds when the tail is already switched.

- **clean** leaves all block-8 positions alone. **first** and **first-tail** replace the first colon using the opposite rule, alone or with the changed tail.
- **digits** exchanges only A's two digit states. **prefix** exchanges states from those digits through the B colon. **prefix-minus-colon** stops immediately before that colon.
- **compose** exchanges the rule via the tail and colon using the original value, and the two digits via a separate donor with the original rule. **compose-all** uses the joint rule/value donor for the digits and colon. These are follow-ups. A successful combination reverses both outside choices and preserves the middle one.
- **depth** repeats the key comparisons in Spanish at blocks 6, 10 and 12. This is a follow-up to the weak native block-8 result. Only 96 decisions per arm per block.
- Summary columns ending in language names count reversals. **contrasts.csv** compares arms directly. Opposing winners excludes any tied comparison. Mean drop is the first arm's original-answer margin minus the second arm's. **outside_only**, **all_three_flipped** and **middle_only** require the exact three-choice pattern in a set.

## Readouts

For each native language, site and depth, fit centered linear ridge regressions on the 74 other two-digit A values under both rules. Use a fixed penalty of 1% of the mean centered Gram diagonal. Evaluate on the 16 excluded values. No test value enters training in any language. Predict rule sign and numeric A. A second number decoder trains only on examples with the opposite rule to its test prompts. Compare first colon (no access to A), concatenated A digits, B label and second colon. Scores report mean absolute error, R² against the evaluation mean, and exact integer recovery after rounding. The first colon can reveal the rule. Its value prediction should be constant. No readout proves that the model uses the decoded information in making a decision.

## Reproduction

Use the [same cached models and versions](../av-bc/README.md#audit-and-reproduction). These commands replace the archived outputs. The test suite checks the summary from the committed scores without running a model.

```sh
set -e
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
test -f runs/av-bc/bridge.pt || .venv/bin/python -m scripts.exp_av_bc small
for stage in native mapped probe compose depth; do
  .venv/bin/python -m scripts.colon_factorial "$stage"
done
.venv/bin/python -m scripts.colon_report
.venv/bin/python -m pytest -q tests/test_colon_factorial.py
```
