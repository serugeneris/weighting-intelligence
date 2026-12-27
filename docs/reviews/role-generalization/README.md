# BF and BG · What survives a change of role?

These pilots revisit [number identity and role](../role/README.md). We used Qwen3.5-4B after block 19 at the final answer cue, before any output. Neon prepared the digit splits and station prompts. We ran both studies locally with cached bfloat16 weights on Apple MPS.

## BF · Hold out both digit positions

Take 35. Compared with 97 under “choose smaller”, it wins. Compared with 24 under the same rule, it loses. Can an external decoder match this number to “thirty-five” among 12 spelled-out alternatives when its role changes?

Across 48 targets we formed four test sets of 12 by partitioning tens and units separately by parity. In each fold, the disjoint alignment fit sees 12 other targets sharing neither place value with the test set. The matched-size comparison fit sees 12 targets sharing one place value, six sharing a tens digit and six a units digit. These restrictions apply to fitting targets, not to the model's pretraining or all opponent digits.

| Opposite winning roles | Exact matches / 3,072 | 35 alone / 64 |
|---|---:|---:|
| Centered states | 500 (16.3%) | 1 |
| Alignment, both positions held out | 996 (32.4%) | 10 |
| Alignment, one position familiar | 1,689 (55.0%) | 48 |
| Uniform guessing, expected | 256 (8.3%) | 5.3 |

All 1,536 comparisons were correct. The best of 16 shuffled disjoint fits reached 358 matches. Holding out both places still left recoverable information, but the advantage for familiar parts was large. For unchanged roles, the disjoint fit reduced matches from 1,906 to 1,609. The decoder receives the winning role and does not demonstrate that the model uses the recovered identity.

See [behavior](bf_scores.csv), [fold counts](bf_counts.csv) and [summary](bf_summary.csv).

## BG · Change a station from departure to arrival

We assigned the same 48 numbers as station IDs. We varied which letter denoted departure, which station was asked for, and which letter held the target ID. We changed the wording and the other station between query and reference. This separates a change in the target's journey role from a change in whether it is selected.

| Change between query and reference | Centered matches / 1,536 | Disjoint alignment / 1,536 |
|---|---:|---:|
| Neither | 208 | 158 |
| Selection only | 176 | 148 |
| Journey role only | 176 | 146 |
| Both | 145 | 128 |

All 1,536 letter choices were correct. Chance expectation is 128 matches per row. The disjoint alignment did not improve matching. Even when neither factor changed, raw matching was only 13.5%. **The instructions give the route using A and B, so the station IDs can be ignored.** Weak retrieval here does not establish that roles are irrelevant. A follow-up should make the ID necessary, for example by asking which ticket lists the arrival station's number.

See [behavior](bg_scores.csv), [fold counts](bg_counts.csv) and [summary](bg_summary.csv).

## Scoring and reproduction

For each fold we average centered fitting states within role across query contexts. We fit the earlier role-specific orthogonal alignment using the known target pairs. Test vectors are centered within each candidate set and compared by cosine between digits and words in both directions. A tie fails. All 16 query contexts are paired with eight reference contexts in the other notation. The resulting 6,144 searches per study reuse 48 identities. They are dependent observations. The shuffled control permutes fitting correspondences, which leaves same-role similarities unchanged under an orthogonal rotation.

```sh
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
.venv/bin/python -m scripts.bf_bg
.venv/bin/python -m scripts.bf_bg_report
.venv/bin/python -m pytest -q tests/test_bf_bg.py
```
