# BN · Can we bypass writing the intermediate symbol?

**Yes, with an external transformation in a constrained task.** A model predicted a symbol in one prompt. A second prompt needed that symbol to apply a different rule. We connected the two computations by passing a vector directly, without selecting an intermediate token. The experimenter trained the connection using examples of the model's own word embeddings.

## What crossed the gap?

[BM](../dictionary/README.md) found that copying a pre-answer state directly gave poor results. Here the donor sees a three-entry dictionary, such as Lux → Pem. The recipient sees three other rules, such as Pem → Kov. The donor never sees the rule it must ultimately support. We replace only the recipient's starting-symbol embedding immediately before its last arrow and rerun the model. The recipient still sees all three possible intermediate labels in its rules.

We trained a separate linear map for each model and block. It takes the state at the donor's last arrow before output and estimates the input embedding of the expected next symbol. It is centered ridge regression fitted to 288 distinct labels with one training example per label. The penalty is 1% of the mean squared length of centered source states. The model's parameters stay frozen. Training targets are correct labels, including four training errors in 2B. We score donor predictions separately. The regression uses no output logits or token selection at inference time.

## Scores on unseen labels

We tested the six labels from BM and then 36 fresh labels absent from the fit. Each set has 72 dependent trials across two directions and six dictionary permutations per rule table. The new labels occur twice each. Within each six-trial set each endpoint is correct twice. A prediction insensitive to the donor scores 24/72.

| Method, fresh labels | 4B / 72 | 2B / 72 |
|---|---:|---:|
| Correct input embedding supplied | 72 | 72 |
| Select the donor's highest-scoring token and embed it | 72 | 70 |
| Raw final state as input | 27 | 28 |
| Learned map from block 12 | 25 | 25 |
| Learned map from block 19 | **63** | **63** |
| Learned map from the final block | 52 | 42 |
| Final-block map with shuffled training pairs | 25 | 24 |
| Correct embedding projected into the training span | 70 | 62 |

Block 19 also scored 62/72 (4B) and 72/72 (2B) on the original labels. On fresh labels the expected endpoint was the **highest-scoring token in the full vocabulary** in 63/72 and 62/72 block 19 trials respectively. The table otherwise compares the three endpoints, with ties counted as failures. On cases where the original recipient was correct and the transferred symbol required a change, the mapping gave the new answer in 40/48 (4B) and 46/48 (2B).

The projection is an oracle diagnostic suggested by Neon. The centered training targets span at most 287 directions, so the fitted mapping can only use a fraction of the embedding space. Even the projected correct embedding retains useful information. The raw final state was closest by cosine to the correct embedding among 8,473 labels in 69/72 and 65/72 fresh trials. The learned block 19 output scored 0/72 on that global test in both models. Thus this particular word retrieval score is a poor predictor of success on this task.

See [counts](summary.csv), [4B trials](scores_4.csv), [2B trials](scores_2.csv) and the training lists for [4B](labels_4.csv) and [2B](labels_2.csv). Nearest refers to a fixed set of single-token labels beginning with a space and an uppercase ASCII letter followed by two to four lowercase letters. These are familiar tokens assigned arbitrary roles. The embedding comparison is diagnostic only.

## One vector, three incompatible rules

After inspecting the initial results, we chose block 19 and ran a follow-up on 4B with 36 further labels, different query keys and reordered rules. Each donor saw its own dictionary once. Its vector was then reused unchanged with three downstream tables that assigned three different endpoints to that symbol. The source model predicted all 36 labels correctly. This is an exploratory follow-up on new labels in the same task family.

| Intervention | Among 3 endpoints / 108 | Top of full vocabulary / 108 | All 3 rules / 36 |
|---|---:|---:|---:|
| Correct input embedding | 106 | 106 | 34 |
| Block 19 learned map | 93 | 92 | 25 |
| Shuffled block 19 map, matched centered length | 31 | 16 | 7 |
| Resize final state only | 46 | 45 | 9 |
| Center and resize final state | 57 | 52 | 9 |
| Center and resize block 19 state | 96 | 69 | 27 |

The simpler block 19 adjustment subtracts the training-state mean, rescales to the average centered embedding length and adds the embedding mean. It needs no paired state-to-label fit. It slightly exceeded the learned method among three choices, but produced fewer correct top tokens across the full vocabulary. The shuffled control uses a single random pairing, preserving each prediction's centered length. See [all controls](validation_summary.csv) and [trial scores](validation.csv).

**A crucial qualification.** Among the three labels in each rule table, the trained vector's closest embedding was correct for 36/36 symbols. Among 8,473 possibilities it was correct for 0/36. We never used those cosine choices to select the input. Nevertheless, a local match against the visible rule keys could explain the result. The test separates emitting a discrete intermediate word from using information about that word. It cannot establish that the model thinks without language, that the model has this connection naturally, or that the representation will work without a short list of visible alternatives.

A stronger test would increase the number of competing labels, include distractors with similar embeddings and then remove the printed keys using a learned rule. Score the full vocabulary as well as restricted choices.

## Reproduce

The cached Qwen3.5 models run offline on Apple MPS in bfloat16. Each model receives its own fit. The CPU regression uses float32. Blocks are zero-based, with 24 in 2B and 32 in 4B. Seeds and prompt construction are in the scripts. From the repository root run

```sh
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
.venv/bin/python -m scripts.bypass 4
.venv/bin/python -m scripts.bypass 2
.venv/bin/python -m scripts.bypass_validate
.venv/bin/python -m scripts.bypass_report
.venv/bin/python -m pytest -q tests/test_bypass.py
```
