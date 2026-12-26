# Can 35 be separated from its role as winner or loser?

**Partly.** At block 19, a shared filter improved matching across opposite roles. A method told which role each number occupied did substantially better. For 35 specifically, much of that gain depended on seeing other thirties or numbers ending in five during training. We found evidence of a recoverable relationship between the two representations. We did not establish a single abstract concept that the model uses independently of context.

## What we compared

Take 35 against 83 under “choose smaller”. It wins. Can we find “thirty-five” among 16 spelled-out candidates when it loses against 26 under the same rule? Every candidate in that reference set loses. Knowing the role alone gives no clue which one to select.

We used the final answer cue of Qwen3.5-4B after block 19, before emission. We learned the transformations on 32 other numbers. The 16 evaluation values were held out of fitting but came from the [previous pilot](../number-words/README.md). We tested both directions between English words and digits, both rules, number positions and sides of the opponent. Query opponents were 21 and 83, references 26 and 97. This reverses the earlier fresh-opponent lookup direction. Nearest neighbors need not be reciprocal.

Each set of 16 vectors was centered on its own mean before cosine matching. This removes a fixed offset and uses information about the whole candidate set. The result describes relative similarity within repeated sets, not the ability to decode an isolated new number. The 1,024 searches per role condition are dependent, with 64 searches for 35. Uniform guessing would give 64 and 4 matches respectively.

## Exact matches across notations

| Method | Same role / 1,024 | Opposite roles / 1,024 | 35 across roles / 64 |
|---|---:|---:|---:|
| Centered states | 682 | 91 | 1 |
| Remove the A/B choice direction | 694 | 96 | 2 |
| One shared filter | 469 | 418 | 14 |
| Reflect losers toward winners | 682 | 608 | 33 |
| Role-aware alignment | 799 | 748 | 43 |

- **Shared filter.** For each training number, average its states separately when it wins and loses. Remove the span of their paired differences from every test vector. The filter gets no test role label. It helps opposite-role matching but costs 213 same-role matches.
- **Reflection.** Reverse those difference components only for losers. This preserves within-role distances by construction.
- **Role-aware alignment.** Learn orthogonal Procrustes coordinates in the two training spans, up to 31 dimensions each. At test time the experimenter supplies the role to select the coordinate system. The model did not learn this decoder during the experiment.

Neon suggested orthogonal alignment and shuffled correspondences to check the magnitude confound. Across 64 shuffles the best opposite-role results were 101 for the filter, 114 for reflection and 131 for alignment. Keeping the query comparison gap constant gave 49 raw matches, 301 filtered, 384 reflected and 592 aligned. With the training values paired correctly, the methods recover information shared across notation and role.

## How much is familiar digit structure?

| Opposite-role checks for 35, each out of 64 | Raw | Shared filter | Reflection | Role-aware |
|---|---:|---:|---:|---:|
| Full training set | 1 | 14 | 33 | 43 |
| Drop thirties and all targets ending in five from training | 1 | 3 | 10 | 16 |
| Subtract additive tens and units patterns from evaluation states | 4 | 6 | 15 | 17 |

The reduced fit removes seven training targets, including all examples sharing either place value with 35. It also reduces the rank and disadvantages 35 relative to candidates with familiar parts. The other check subtracts each tens row and units column mean, adding back the grand mean. Neither check removes nonlinear digit features. Neon highlighted this limitation in the final review.

## Which effects are causal?

All 1,024 clean A/B prompts were correct. With both input numbers unchanged, transferring the final A/B coordinate from the opposite rule flipped **256/256** test choices. Yet the edited vectors still matched the original role in 692/1,024 searches and the opposite role in 96/1,024. Before editing those counts were 682 and 91. This intervention can change the answer without making the remaining representation resemble a naturally reversed comparison.

We tried to steer a numerical response separately. We supplied the tens digit, offset the original winner by one units choice within its decade, and scored the next digit among 1, 4, 5 and 9. The 64 clean recipients all preferred their own units digit. No patch transferred the donor's digit, **even when copying the last state from another correct run of the same numerical task**. That failed positive control makes this test inconclusive. The geometric decoder does not demonstrate causal use of the recovered number.

## Reproduce and inspect

Run the [number-word collection](../number-words/README.md) first to create the ignored local state cache. From the repository root with cached Qwen3.5-4B weights, run the following commands. We used bfloat16 on Apple MPS and CPU for the transformations.

```sh
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
.venv/bin/python -m scripts.number_words
.venv/bin/python -m scripts.role
.venv/bin/python -m scripts.role_report
.venv/bin/python -m scripts.role_controls
.venv/bin/python -m scripts.role_output
```

[Design and follow-ups](design.md) · [Summaries](summary.csv) · [Individual matches](matches.csv) · [Clean and edited scores](scores.csv) · [Shuffles](shuffle.csv) · [Digit checks](controls.csv) · [Numerical control](numeric.csv)

In the CSVs, opposite means the rule or opponent side changed, but not both. Edited states use the original role for scoring. The role-aware methods are omitted for edited states. Each numbered column in the matches file records the nearest candidate for that target.
