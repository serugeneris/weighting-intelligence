# BL · Does writing an intermediate symbol change what the model can infer?

Consider six facts from one prompt, rearranged here for readability.

```text
Zot -> Lor      Vim -> Dov
Kel -> Vim      Lor -> Zun
Rav -> Pem      Pem -> Kov
```

Starting at Zot, two steps lead to Zun. That connection never appears as a single fact. Qwen3.5-4B could usually complete the path when given space for the intermediate symbol. Asked directly, it often missed. We then changed internal states to see how it used the symbol.

## Two steps versus one answer

Each map is a bijection of three symbols. Neon pointed out that two choices allow a shortcut by counting swaps. We crossed all six permutations of each map with all three starts, two disjoint sets of labels and two orders of the six facts. This gives 432 prompts per method per model. Holding any two of the first map, second map and start fixed, each final symbol is equally common. The labels are existing tokens given arbitrary roles. The rules fit entirely in context.

| Next-token check | 4B | 2B |
|---|---:|---:|
| Direct final answer / 432 | 176 | 200 |
| First step / 432 | 432 | 432 |
| Both steps correct / 432 | 431 | 432 |
| Both symbols also top of full vocabulary / 432 | 429 | 427 |
| Followed a supplied wrong middle to its predicted wrong end / 864 | 841 | 862 |

The direct prompt asked for the final symbol after two arrows. The path prompt supplied the start and arrow. We scored the three intermediate options, inserted the selected token and another arrow, then scored the three endpoints. We evaluated every possible continuation, including both wrong choices. Ties fail. Full-vocabulary counts use the model's greedy token at each scored slot, with the separator still supplied. These are structured completions, not free-form generations. The 432 prompts reuse the same small set of graphs.

The [summary](summary.csv) breaks down the [4B](paths_4.csv) and [2B](paths_2.csv) results. Direct performance is above the 144 expected under uniform guessing. Uniform guessing is a reference, not a test of significance. On the 36-case intervention subset, the correct middle gave 36/36. Replacing it with a question mark scored 16/36 under the path instruction and 10/36 under the direct instruction with a path prefix. A literal question mark may itself disrupt the model.

## A third answer neither run gave

In the example above, the recipient follows Zot → Lor → Zun. A second prompt follows Rav → Pem → Dov under a different second map. If we transfer **Pem** and apply the recipient's map, the predicted result is **Kov**. All three answers are different by design.

We transferred one post-block state, kept every other position unchanged and replayed the later blocks of 4B. The explicit middle was supplied correctly on both sides. For a control we changed the donor's second map while retaining the same intermediate.

| Position edited | Block | Original / 36 | Donor end / 36 | Recombined / 36 |
|---|---:|---:|---:|---:|
| Middle symbol | 12 | 0 | 0 | 36 |
| Middle symbol | 19 | 35 | 0 | 1 |
| Following arrow | 12 | 35 | 0 | 1 |
| Following arrow | 19 | 0 | 19 | 17 |
| Following arrow | 23 | 0 | 31 | 5 |

The middle-symbol control retained 36/36 at block 12. The arrow control retained only 24/36 at block 19, so the mixed result needed closer examination. See [trials](interchange.csv) and [effects](effects.csv). The strict column also requires correct unedited and control answers.

## Does the arrow carry the symbol or the location of a fact?

First we varied the intermediate and endpoint separately while switching donor fact order and using different first maps. On 36 cases where all answers differed, patching the arrow at block 19 gave 35 donor endpoints and one recombination. See the [factorial checks](arrow.csv) and [counts](arrow_summary.csv). Counts overlap when alternatives predict the same result.

Next we returned to the initial 36 cases. We rotated only the three second-map facts in the donor, keeping every relationship intact. This lets us predict which result a fixed line pointer would select in the recipient. At block 18 the recombined endpoint appeared in 78/108 trials. Across all three orders, 11/36 groups consistently recombined and 4/36 consistently followed the line position. At block 23 the donor's final answer appeared in 101/108 trials. These layers were explored after seeing the earlier results. See [rotation trials](position.csv) and [counts](position_summary.csv).

## The shared label matters

Some labels split into multiple tokens at the beginning of a line. We added a leading space to each fact, verifying three tokens per fact excluding its newline. We repeated the arrow intervention at blocks 17–19. For each vocabulary we used the other vocabulary's three middle names as replacements, keeping starts and endpoints fixed. We did not supply a translation key.

| Block 18, equal-length facts | Recombined trials / 108 | Recombined on every rotation / 36 |
|---|---:|---:|
| [Same names](aligned_summary.csv) | 77 | 9 |
| [Rename donor alone](renamed_summary.csv) | 32 | 0 |
| [Rename both consistently](matched_summary.csv) | 79 | 9 |

All underlying unedited prompts selected their own correct endpoints. The [aligned](aligned.csv), [donor-only](renamed.csv) and [joint](matched.csv) rows pair the same starts and maps. The position prediction overlaps with each of the three other predictions on one rotation. Trial counts for position and recombination are therefore not exclusive.

**Interpretation.** An arbitrary label can serve as a useful intermediate step. Once the model has written it, another lookup can use it even in a different arrangement of facts. The transfer depends on how the two contexts name the intermediate. The donor-only edit gives the recipient a symbol absent from its map. Failure there cannot rule out abstract reasoning. A model that simply looks up the next arrow twice could explain the strong path performance. The results establish neither a word-independent internal language nor a general requirement to think in words.

Neon reviewed the parity shortcut and the distinction between transporting a token and transporting a relation. The next test is to give the two prompts an explicit, randomly permuted dictionary, then ask whether the state at the arrow supports the translated lookup when spelling, line and answer disagree.

## Reproduction

Qwen3.5-4B and 2B, cached locally, bfloat16 on Apple MPS. Interventions use 4B, zero-based blocks and no KV cache. From the repository root run

```sh
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
.venv/bin/python -m scripts.chains 4
.venv/bin/python -m scripts.chains 2
.venv/bin/python -m scripts.chains_report
.venv/bin/python -m scripts.chains_interchange
.venv/bin/python -m scripts.chains_effects
.venv/bin/python -m scripts.chains_arrow
.venv/bin/python -m scripts.chains_arrow_report
.venv/bin/python -m scripts.chains_position
.venv/bin/python -m scripts.chains_position_report
.venv/bin/python -m pytest -q tests/test_chains.py
```
