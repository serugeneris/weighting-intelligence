# When can the original numbers be changed without changing the answer?

**After block 19 of Qwen3.5-4B, all 48 comparisons kept their original winner even when we replaced every position through the second number with states from the reversed prompt.** A follow-up with four new pairs across three languages gave the same 48/48 result. Blocks are numbered 0–31.

For example, take “Choose the smaller number” with A = 35 and B = 54. The model prefers A by 5.50 logit units. Give it the internal prefix for A = 54 and B = 35 after block 18 and it prefers B by 0.375. Make the same intervention one block later and it prefers A by 5.50 again. We leave the positions after the numbers untouched.

## How the effect changes

Counts refer to the initial 48 prompts. Each row shows the result of intervening after that block and running all remaining blocks. The last column is a separate intervention that leaves the numbers untouched and replaces only the final prompt position from the reversed run.

| Block | Prefix flips | Prefix ties | Original winner kept | Final position flips |
|---:|---:|---:|---:|---:|
| 4 | 48 | 0 | 0 | 0 |
| 12 | 40 | 1 | 7 | 0 |
| 14 | 24 | 0 | 24 | 0 |
| 16 | 17 | 2 | 29 | 2 |
| 18 | 10 | 1 | 37 | 23 |
| 19 | 0 | 0 | 48 | 45 |
| 20 | 0 | 0 | 48 | 48 |

At 19 the final-position swap also produced one tie. Prefix swaps preserved every winner from 19 through 31. The mean absolute change in the A/B margin fell from 2.37 at 18 to 0.21 at 19, so some sensitivity remained. On the fresh pairs the prefix caused eight flips and one tie at 18, then none at 19 or any later sampled block. Swapping just the final position flipped 46 with one tie at 19 and all 48 at 20 on those pairs.

**Why the simple swap misleads.** Directly exchanging the two digit spans moved their context too. At block 12 this flipped only one answer. Taking digit states from the same positions of a reversed prompt flipped 39 with one tie. Neon medium flagged this confound before the run and recommended testing the output labels as well. Both the matched digit swap and the full prefix swap reached sustained 90% preservation at 19. Direct exchange reached it at 12.

## Which slot won, or which letter to say?

We took all positions after the second number from a different pair in the same language. At 19, reversing either the rule or the order alone flipped 48/48 answers in each condition. Reversing both or neither preserved 48/48 each. That is consistent with a result that depends on both inputs. The transferred states could also carry enough information to repeat the comparison.

To separate the winning slot from its letter, we labeled the first option B and the second A in the donor. Both conventions scored 48/48 clean. For a recipient with A = 35 and B = 54 choosing the smaller number, the two probes make opposite predictions.

| Donor | Donor winner | If the first/second slot transfers | If the letter transfers | Flips at 19 | Flips at 27 |
|---|---|---|---|---:|---:|
| B = 35, A = 54 | First, B | Keep A | Flip to B | 0/48 | 48/48 |
| B = 54, A = 35 | Second, A | Flip to B | Keep A | 40/48 | 0/48 |

Only the final position was transferred here. The second row also had one tie at 19. Neon cautioned against a pure slot interpretation. At 20 the two rows gave only 2 and 26 flips respectively, so the intermediate pattern was mixed. With the entire suffix the letter predictions were perfect by 24, with the final position alone by 27. This suggests a distinction between selecting a slot and reporting a letter. Changed labels also alter context, and even a slot-like signal could encode number order and the rule separately. We have no evidence that numerical information disappears or that the model has a language-independent concept of judgment.

## Scope and reproduction

The [design](design.md) uses 12 pairs, both orders and both rules. English, Spanish and French have four pairs each. The post hoc check repeats 12/97, 48/51, 33/34 and 72/79 across all languages. These are related prompts. We score the next-token preference between A and B, without sampling. All clean prompts were correct. Identity replays preserved the margins exactly at five checkpoints, and whole-state reversals flipped every answer. Complementary prefix and suffix swaps produce the same hybrids under reversed order. Final-block immunity to earlier positions follows from the architecture.

Run from the repository root with cached Qwen3.5-4B weights. The run used bfloat16 on Apple MPS with no KV cache.

```sh
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
for stage in sweep transfer labels confirm refine; do
    .venv/bin/python -m scripts.judgment "$stage" || break
done
.venv/bin/python -m scripts.judgment_report
```

[Summary](summary.csv) · [All blocks](sweep.csv) · [Different pairs](transfer.csv) · [Reversed labels](labels.csv) · [Fresh pairs](confirm.csv) · [Additional intermediate blocks](refine.csv)

In the CSVs, rule 0 means smaller and key 0 means A. Negative signed margins count as flips relative to the original correct letter. The language and tens columns count flips. The donor row in the reversed-label runs should flip because its correct letter is reversed.
