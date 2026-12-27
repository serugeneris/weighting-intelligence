# BP · Can an unwritten 35 support new comparisons?

**Yes from “thirty-five” with a supervised conversion to digit-like vectors. Transfer from an addition problem was unreliable.** The same two vectors from the word prompt gave all 18 correct answers for 35. With either 17 + 18 or 19 + 16, the recipient incorrectly answered No to “greater than 34?”. The donor itself could produce 35 in both cases.

## What the receiver saw

We continued [BN](../bypass/README.md) and [BO](../competition/README.md) on local Qwen3.5-4B, bfloat16 on Apple MPS. The donor was asked to write an English number in digits. Before it generated the first digit we took one hidden state after block 19 at the end of the assistant prefix. The donor never saw the comparison. A centered ridge regression with BN's penalty mapped that state to two vectors, trained to approximate the tens and units input embeddings of 66 other numbers. We held out all six target values as complete numbers. Their component digits and words were familiar.

A fresh forward pass concatenated the embeddings for “Number: ”, those two vectors and a question such as “Is it greater than 34? Reply Yes or No.” No shared cache, target token IDs, candidate list or generated continuation entered the mapped condition. Only the two vectors varied across donors at a fixed question. The exact and nearest-digit controls deliberately supply digit embeddings in separate runs.

Each of 23, 25, 33, 35, 43 and 45 faced both greater-than and less-than questions at 22, 24, 26, 32, 34, 36, 42, 44 and 46. Neon recommended the units swap, the within-decade score and the norm control. The most informative comparisons put 23 and 25 against 24, 33 and 35 against 34, and 43 and 45 against 44. Each pair shares a tens digit and requires opposite answers.

## Results

Counts use the highest-scoring next token over the full vocabulary. The 108 questions reuse six values. They are dependent observations.

| Input from word donor | All /108 | 35 /18 | Distance one /24 | Between pair /12 |
|---|---:|---:|---:|---:|
| Learned vectors | 108 | 18 | 24 | 12 |
| Swap only units within each pair, scored against original | 96 | 16 | 12 | 0 |
| Match mean digit embedding length | 108 | 18 | 24 | 12 |
| Exact digit embeddings | 108 | 18 | 24 | 12 |
| Round each vector to nearest digit by cosine | 108 | 18 | 24 | 12 |
| Shuffle training targets | 49 | 10 | 12 | 4 |
| Training mean | 54 | 10 | 12 | 6 |

The units swap changed exactly the 12 answers it should change. Keeping the tens vector for 35 and inserting the units vector from 33 made the recipient behave like it had received 33. The nearest digit was correct for both positions on all six values. An external decoder reconstructing digit identity is sufficient to explain these results. The test removes visible candidate matching as a requirement for this task, while leaving the role of internal symbols open.

## Exploratory follow-up with sums

We replaced the English name with an expression that never spelled out the answer. We first reused the word fit, then refit on 66 sums with the same training totals and other second addends. A separate [greedy continuation check](continuations_4.csv) got both digits right for all 18 donor prompts. Its outputs played no role in transfer.

| Fit | Example donor | All /108 | 35 /18 | Distance one /24 | Between pair /12 |
|---|---|---:|---:|---:|---:|
| Words | 17 + 18 | 78 | 14 | 12 | 6 |
| Words | 19 + 16 | 79 | 14 | 13 | 6 |
| Sums | 17 + 18 | 92 | 14 | 14 | 6 |
| Sums | 19 + 16 | 95 | 13 | 14 | 7 |

Refitting helped overall but left the critical split near half correct. This could reflect computation of the units digit later, an unsuitable readout, or a difference in how the donor encodes calculated results. The data cannot distinguish these explanations. A useful next test would compare the state before the first digit with the state immediately after the first digit, keeping the recipient unchanged.

[Summary](summary.csv) includes both full-vocabulary and restricted scores. In the trial files, margin is the Yes logit minus the No logit. The donor files record the first token prediction and nearest digit for each slot. The suffix “matched” denotes a fit on sums.

## Reproduce

```sh
HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m scripts.unwritten 4 --sums
.venv/bin/python -m scripts.unwritten_report
.venv/bin/python -m pytest -q tests/test_unwritten.py
```
