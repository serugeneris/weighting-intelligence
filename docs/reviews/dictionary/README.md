# BM · Can a model translate an intermediate symbol and use it in another rule?

In [BL](../chains/README.md), changing both prompts to use the same new labels restored transfer. Here the prompts use different labels, with an explicit dictionary connecting them.

Consider one case. The donor takes Lux to Zun. The recipient takes Vim to Dov. Its dictionary says Lux means Pem and its rules say Pem leads to Kov. After moving the state for Lux into the position of Vim, the test asks whether the model favors **Kov**. Copying either answer or using the donor's rule line in the recipient would fail.

## Fixed donor, changing dictionary

We reused BL's two artificial vocabularies in both directions. For each of 12 fixed donor/recipient pairs, all six dictionaries map the queried symbol to each possible local name twice. We repeated those cases with dictionary rows rotated. This gives 144 dependent trials, including 48 cases where the translated endpoint differs from both original answers. The donor's relevant rule always occupies the same row number as the recipient's original rule. A fixed answer gets 48/144 overall, while the subset of 48 is selected and has no such chance guarantee.

We moved a single post-block state from a donor without a dictionary into the recipient. We replayed subsequent blocks without a KV cache. The donor and recipient use different prompt lengths. Scores compare next-token logits for the three legal choices. Ties fail.

| Check | Qwen3.5-4B / 144 | Qwen3.5-2B / 144 |
|---|---:|---:|
| Original recipient, local start | 142 | 144 |
| Foreign start visible, endpoint requested | 90 | 100 |
| Foreign symbol transplanted at block 0 | 92 | 100 |
| Foreign symbol transplanted at block 8 | 103 | 83 |
| Following arrow transplanted at block 18 | 51 | 49 |
| Translation alone after an equals sign | 144 | 142 |
| Endpoint after the correct translation was supplied | 144 | 144 |

The block 0 intervention reproduced the visible-start **choice** on 140/144 and 142/144 cases, respectively, including shared mistakes and ties. At block 8, 4B reached the third answer in 37/48 distinct cases (36/47 after filtering for correct recipient responses). Only 7/24 groups passed all six permutations at that block. No tested arrow condition passed all six even once. Block indices are zero-based, with 32 blocks in 4B and 24 in 2B.

This supports using a transplanted lexical key to look up a new answer. Neon highlighted that ordinary symbol matching could explain this result. A successful early transplant does not establish an abstract representation shared by two languages.

See [summary](summary.csv), 4B [first layout](trials_4_0.csv) and [rotation](trials_4_1.csv), and 2B [first layout](trials_2_0.csv) and [rotation](trials_2_1.csv). In these files end means the final symbol before the arrow, cue means the arrow, and block −1 means no intervention. Source scores repeat because donors are fixed.

## Does writing the translation matter?

We kept the 4B instruction to translate and follow one arrow fixed and varied the assistant prefix. When forced to choose among endpoints, the model selected the correct one in 102/144 cases after the foreign symbol and arrow, 99/144 with a question mark as the translation and 144/144 with the correct translation. With a deliberately wrong translation, it followed that wrong symbol's rule in 142/144 cases. The wrong choice was a cyclic shift of the correct one.

The candidate restriction matters. Only 3/144 direct prefixes made the correct endpoint the highest-scoring token in the entire vocabulary. With the correct intermediate supplied, all 144 did. See [format controls](format.csv) and [counts](format_summary.csv).

We then let 4B greedily choose three unrestricted tokens after the prefix ending in the first arrow. It chose the correct intermediate first in **139/144** and produced exactly the intermediate, arrow and correct endpoint in **136/144**. The instruction asked it to translate and then follow the rule. These [three-token continuations](greedy.csv) show how the model used that particular prompt. They do not show that it would choose to write without a path prefix or a request to translate.

## Can one prompt pass an unwritten translation to another?

We split the computation. The donor saw only a foreign-to-local lookup written with arrows. The recipient saw only local-to-endpoint rules. Their prompts had identical lengths. No endpoint appeared in the translation prompt. Each of 12 recipient cases was paired with six different dictionaries, so a response insensitive to the dictionary scores 24/72.

The [initial split](bridge_summary.csv) had weak controls. The original recipient scored 60/72 and the correct local symbol as input gave 68/72. Adding a list of the three permitted answers to each prompt brought both to 72/72. The donor also predicted the right translation 72/72. These scores are among each task's three options.

| 4B intervention at block 12, with options | Correct endpoint / 72 |
|---|---:|
| Transfer the local symbol state from a prompt where it was written | 72 |
| Transfer the donor's pre-answer arrow to the recipient's arrow | 24 |
| Transfer the donor's pre-answer arrow to the recipient's input symbol | 26 |

The first intervention uses a separate recipient-format prompt with the correct translation already supplied. The second retained the old answer on all 48 trials requiring a change. Both pre-answer transfers stayed between 24 and 26 correct endpoints across the six tested blocks. At block 23, the arrow-to-arrow edit instead favored the translated middle symbol in 41/72 trials when all six symbols competed. See [raw split](bridge.csv), [raw split with options](options.csv) and [counts with options](options_summary.csv).

**Conclusion.** The model can follow a newly supplied dictionary, and a written symbol gives the next lookup a usable input. We found no reliable way to use a single pre-answer state as that input. The transfer asks one state to change roles from predicting a token to consuming it. A failed swap cannot tell us whether an internal translation is absent, distributed across positions, or represented in a form that requires another transformation. These tests concern arbitrary labels in two related models and do not settle whether thought requires words.

## Reproduce

From the repository root, with cached Qwen3.5 weights, bfloat16 and Apple MPS, run

```sh
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
.venv/bin/python -m scripts.dictionary 4
.venv/bin/python -m scripts.dictionary 2
.venv/bin/python -m scripts.dictionary_report
.venv/bin/python -m scripts.dictionary_format
.venv/bin/python -m scripts.dictionary_greedy
.venv/bin/python -m scripts.dictionary_bridge
.venv/bin/python -m scripts.dictionary_bridge --options
.venv/bin/python -m scripts.dictionary_checks
.venv/bin/python -m pytest -q tests/test_dictionary.py
```
