# When can the model dispense with the original digits?

The previous [second-colon study](../colon/README.md) intervened before B was available to the donor. This time both numbers are present. The test concerns causal dependence at a particular depth, not the chronological moment of a conscious decision.

Use Qwen3.5-4B and 12 fixed two-digit pairs including 35 and 54. Include close within-decade pairs and wider gaps. Balance both rules and number orders within every pair, four pairs per language. A and B are always two tokens each. Score the next A and B logits from the same chat prompt as AW. Use zero-based block numbers.

1. Exchange both digit spans in place after each block. These states also carry position and context. As the primary check, copy digits from the matching positions in a run with the values reversed. Require baseline and matched reversal to work before interpreting loss of sensitivity.
2. Replace the entire prefix through the last digit of B from the reversed run. That removes access to all original states through both numbers at that depth. Test the remaining suffix separately and narrow to the last position alone. Complementary swaps are paired hybrids and do not count as independent evidence. Final-block invariance to earlier tokens follows mechanically.
3. Transfer only post-number states from a different pair. Cross the donor rule with operand order to test whether transfer follows the winning label, the numerical ranking or a generic preference. A transferred label alone does not establish an abstract judgment.
4. Check a changed output convention with no interpretation below 85% clean accuracy on each convention. Report failures. Compare held-out prompts and inspect confidence margins, ties and both directions.

Report the first block with at most 10% strict reversals sustained through the remaining depth, and the first with at least 90% sustained transfer for the later states. Count ties separately and require the unchanged winner on at least 90% to call preservation. These are descriptive thresholds for triage. Repeated layers and orders are dependent.

## Follow-up selected after the sweep

Recheck blocks 12, 16–21, 24 and 30 on four fresh pairs repeated in every language. Include 33 versus 34 and 48 versus 51 to challenge the boundary with narrow gaps. Count every prompt, including any baseline failures, separately from the primary sweep.
