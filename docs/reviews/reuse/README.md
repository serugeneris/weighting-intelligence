# BD and BE · Can the model use a number assembled from parts?

Take “thirty” from “thirty-nine” and “-five” from “seventy-five”. Put those two hidden states into the positions occupied by 7 and 8 in a separate question about 78. After the first block, Qwen3.5-4B answered **yes** to “greater than 34?” and **no** to “greater than 35?” All three original numbers would have given two yeses.

This is evidence for a limited capacity to combine parts across written forms. The experimenter chose the positions, and the two tokens together spell a familiar number. The model could reconstruct a familiar expression internally and apply a learned comparison procedure. The experiment leaves open whether it uses any language-independent concept of 35.

## BD · Find a working causal control

The [previous attempt](../role/README.md) to change a digit failed even with a donor from the same task. We switched to binary questions, measured by the next-token logit difference between the two answers. We replaced post-block hidden states and reran all later blocks without a KV cache. Block numbering starts at zero. All other positions retain their recipient states at the intervention boundary.

In the [initial sweep](scores_summary.csv), all eight clean size judgments were correct. At block 19 the final answer cue from another size question reversed 8/8 decisions. Cues from the original A/B comparisons reversed 0/32 across notation and role. Those donors used different answer labels. The successful control shows we can move an answer within a task. **Whether the number decoded at block 19 is causally reusable remains unresolved.** A cue swap tests sufficiency in a particular context.

Earlier, at block 4, copying both digits and the next newline from an A/B comparison reversed 16/16 size judgments. The first parity prompt gave Yes on all eight items, so we retained the [failed pilot](scores.csv) and changed the response options for the follow-up.

## BE · Reuse before the question is known

The donor always compares A against B under “choose smaller”. B wins against 83 or loses against 21. Thus changing B within each group never changes the correct donor letter. The recipient question comes after the transplanted positions. The same donor states are used for all three questions.

With eight fresh values (32, 39, 42, 49, 52, 59, 62, 69), we changed tens, units or both. At block 4, the English pair plus newline in digit positions gave the expected answer in 48/48 trials for each of “greater than 50?” and “greater than 46?”. This includes cases that should stay unchanged. For example, changing 42 to 49 matters only at the second threshold. With Even/Odd, clean accuracy was 7/8. All 48 English transplants gave the donor answer, with 42/48 also passing both clean and same-value checks. See [trials](factorial.csv) and [summary](factorial_summary.csv). The pilot omitted full English spans until we verified two-token alignment.

## Can the parts come from different numbers?

We then replaced only the two number positions, keeping the recipient newline. At block 4 we tested eight targets ending in 5 or 7 across four decades. Each had four thresholds ending in 4 through 7, two source roles and two directions. In one direction both parents and the recipient were below all thresholds, in the other all were above.

In the [four-threshold test](compose.csv), intact English targets passed all 32 sets (128 answers). Crossed parts passed 6/32 sets, all from above. Either parent alone or either single-position edit passed zero complete sets. This asymmetry prompted a smaller timing study.

For 35 and 37, we required both answers at the target minus one and the target itself. We repeated the test with the recipient independently set to 22 or 78. Each cell covers 2 targets × 2 opponents × 2 source directions × 2 recipients. See [original](boundary.csv) and [switched recipients](recipient.csv).

| Post-block | English parts into digits | Digit parts into digits |
|---|---:|---:|
| 0 | 16/16 | 16/16 |
| 1 | 4/16 | 4/16 |
| 2 | 6/16 | 6/16 |
| 3 | 4/16 | 4/16 |
| 4 | 8/16 | 2/16 |

Intact targets passed every pair. Taking the other combination of parent positions never gave the intended target on both questions. The drop is consistent with the second token picking up its original tens context early. In a causal model the first token cannot yet see the units. Later recovery varies with recipient and notation. The data cannot locate a single irreversible transition.

These are dependent exploratory checks on one model, with follow-ups selected after seeing results. No claim about human cognition follows. Neon reviewed the bypass, role and single-position controls. The next discriminating test is to break the convenient alignment between English word pieces and digit order, for example with German units-before-tens expressions and verified clean baselines.

## Reproduce

We used cached Qwen3.5-4B weights, bfloat16 on Apple MPS. Positive margins favor Yes or Even. Zero counts as failure. Summary joint counts require correct clean, same-value and changed predictions. Mean shift is the margin change from same to changed oriented toward the donor answer.

```sh
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
.venv/bin/python -m scripts.reuse
.venv/bin/python -m scripts.reuse_factorial
.venv/bin/python -m scripts.reuse_report
.venv/bin/python -m scripts.reuse_compose
.venv/bin/python -m scripts.reuse_boundary
.venv/bin/python -m pytest -q tests/test_reuse.py
```
