# BO · How many competing labels can an unwritten prediction survive?

The [BN experiment](../bypass/README.md) transferred a predicted symbol into a separate rule lookup with three choices. We kept the same block 19 transformation and tested Qwen3.5-4B on 24 new symbols. The largest table gave the model 24 different keys and 24 different possible answers.

**Similar alternatives mattered more than the number of alternatives in this pilot.** With 24 choices, the transformed query reached the correct endpoint 21 times against random alternatives and 13 times against similar ones. With the exact input embedding those scores were 24 and 23.

## Results

Each cell counts correct next-token choices among 24 trials. The model chooses among the endpoints in that table.

| Table size | Transformed, random | Transformed, similar | Exact, random | Exact, similar |
|---|---:|---:|---:|---:|
| 3 | 23 | 15 | 24 | 22 |
| 6 | 22 | 17 | 24 | 22 |
| 12 | 23 | 14 | 24 | 23 |
| 24 | 21 | 13 | 24 | 23 |

In the 24-choice condition, the correct answer also ranked first over the full vocabulary in 21 random trials and 10 similar trials. The true key was closest to the transformed vector by input-embedding cosine in 15 random trials and only one similar trial. The model can succeed when that simple matching rule fails. This leaves other forms of context-dependent matching open.

## Controls and limitations

- We refit the BN linear map on the same 288 examples. Each donor saw only three translation rules. All 24 source translations were correct. We reused each resulting vector and correct endpoint across every table size and both types of distractor.
- Distractors came from a separate pool. For each target we sampled 23 random alternatives or used its 23 closest neighbors by cosine to the **true input embedding**. Smaller tables use prefixes of these lists. The definition of similarity uses no downstream outcomes.
- Fact positions and correct answer positions are balanced at each size. Within each paired comparison only the distractor keys change. With larger tables the prompt and answer list also grow, so size and context length remain coupled.
- At 24 choices, rescaling the transformed vector to the average training embedding length gave 22 random and 14 similar successes. A shuffled map with matched vector length gave 2 and 1. The raw block 19 state gave 0 and 1. Neon suggested the length control.
- The same 24 labels recur. This study concerns one model, one training split and lookup rules printed in the prompt. It cannot establish language-independent thought or an upper limit on capacity.

See [summary](summary.csv), [trials](scores.csv) and [exact tables](tables.csv). In the tables, mapping indexes the answer list for each key and order lists the key indices in presentation order. The first key is the target before shuffling. Eligible trials require both a correct donor and successful exact input control.

## Reproduce

Run from the repository root with the cached Qwen3.5-4B model. We used bfloat16 on Apple MPS.

```sh
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
.venv/bin/python -m scripts.competition
.venv/bin/python -m scripts.competition_report
.venv/bin/python -m pytest -q tests/test_competition.py
```
