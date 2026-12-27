# BD · Find a working causal control

The [previous attempt](../role/README.md) to change a digit failed even with a donor from the same task. We switched to binary questions, measured by the next-token logit difference between the two answers. We replaced post-block hidden states and reran all later blocks without a KV cache. Block numbering starts at zero. All other positions retain their recipient states at the intervention boundary.

In the [initial sweep](scores_summary.csv), all eight clean size judgments were correct. At block 19 the final answer cue from another size question reversed 8/8 decisions. Cues from the original A/B comparisons reversed 0/32 across notation and role. Those donors used different answer labels. The successful control shows we can move an answer within a task. **Whether the number decoded at block 19 is causally reusable remains unresolved.** A cue swap tests sufficiency in a particular context.

Earlier, at block 4, copying both digits and the next newline from an A/B comparison reversed 16/16 size judgments. The first parity prompt gave Yes on all eight items, so we retained the [failed pilot](scores.csv) and changed the response options for the follow-up.

## Reproduce

We used cached Qwen3.5-4B weights, bfloat16 on Apple MPS. Positive margins favor Yes or Even. Zero counts as failure. Summary joint counts require correct clean, same-value and changed predictions. Mean shift is the margin change from same to changed oriented toward the donor answer.

```sh
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
.venv/bin/python -m scripts.reuse
.venv/bin/python -m scripts.reuse_report
.venv/bin/python -m pytest -q tests/test_reuse.py
```
