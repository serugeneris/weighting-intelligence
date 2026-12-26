# What survives at block 19?

English Qwen3.5-4B pilot. Six training and six held-out families. Test both rules, slots and directions. Report strict A/B flips, ties and failures, with repeated prompts grouped by family. Use post-block states with no cache. Focus on 19 and bracket it with earlier and later controls.

* Change one operand low to high or back against an outside opponent, keeping the winner fixed. Add the resulting hidden difference to a comparison against a middle value where the correct choice must change. Use the opposite rule in the source to oppose a simple answer push. Average over two outside opponents. Compare same-rule changes. Apply the opposite-rule edit to another outside case as a specificity check. A usable update should flip middle cases and preserve outside cases. Check earlier blocks and the entire sequence as positive controls. An additive edit can fail if the code is nonlinear.
* Fit one winning-letter direction per position on separate midpoint comparisons balanced over rule, slot and value. Swap only that projection between midpoint runs with opposite winners, or swap everything in the suffix except that projection. Compare the full suffix and final position. A working projection would isolate a causal choice signal. Failure does not exclude distributed or nonlinear representations.
* Read out a common shift of both numbers that preserves gap, order, rule and answer. Train on separate pairs and test paired high vs low discrimination. Success indicates information available to a probe, without establishing its downstream use or distinguishing digits from abstract magnitude.

## Follow-ups

For the readout, also test exact units digits with the other number held fixed. Center each set of alternatives and match to templates from other contexts under the opposite rule. These are paired tests, not standalone predictions.

After the initial winner projection looked effective, add a stronger sufficiency check. Copy just one scalar at the final position from a different family into a recipient, preserving every other component. Cross whether rule and relative order match. As a control, set that scalar to its training mean. Neutralization tests whether remaining information suffices to recover the choice.

After checking the scalar across pairs, repeat using B-first, A-second donors. Use exactly the same A-first training axis and recipient prompts. Compare the donor's winning slot and literal letter, which now disagree. Also report donor accuracy and scalar sign relative to the training midpoint.

Having observed digit readout and scalar transfer separately, combine them on the same digit prompts at block 19. Swap only the final scalar with a donor using the opposite rule and a units digit five steps away modulo ten. Keep the digit templates fixed. Recenter each batch of alternatives as in the original readout. Count simultaneous flips and recovery of the original digit.
