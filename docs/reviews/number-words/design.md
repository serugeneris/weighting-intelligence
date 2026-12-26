# Digits and number words

Primary site is the last prompt position after block 19 of Qwen3.5-4B. Read the final digit or word and the first newline after both numbers for comparison. Use English, both rules, both slots, both notations, and all 16 combinations of tens 3–6 and units 1, 4, 5, 9. Include 35 and 54. For each target, use fixed opponents 21 and 83 and gap-matched opponents target minus 8 and target plus 12. Keep token lengths constant within each grid. Check clean A/B margins.

Retrieve exact identity by cosine similarity of centered states across opposite rules and opposite opponent sides, with and without changing notation. Compare fixed to fixed, then fixed to constant gap. Winning slot stays constant. Remove row and column means and add the grand mean back to isolate interactions beyond additive tens and units. Compare accuracy against 1/16. Count which part is retrieved. A shuffled alignment must preserve the grid structure. These are dependent prompt sets.

Test whether a digit or word winner direction at the final position can change the choice in the other format. Fit on different values. Compare same and opposite winner scalar donors. This tests choice transfer separately from number identity. Probe outcomes are evidence of shared information, without establishing use in comparison or a unique abstract concept.

## Exploratory follow-up after seeing word retrieval

Replace the target alone with two different decompositions into two-digit addends sharing no digit with the target. Use the same fixed opponents and additional tight opponents at ±2 to check whether behavior is sensitive to the sum. Test direct alignment to digits and words against opposite-side fixed references. Addition changes the task, so failure cannot rule out number concepts.

31 and 41 have no two-addend solutions satisfying the constraint with both addends at least ten. Use zero-padding for the smaller addend there to keep token counts equal. Use ordinary two-digit addends elsewhere.

The first and second slots differed in identity retrieval. Also match across slots using the same rule and opposite opponent sides to preserve the answer. This secondary check changes slot and rule matching together.

The full slot × rule × opponent-side analysis suggested winner versus loser matters more than slot. Repeat with new opponents 26 and 97 against the original 21 and 83 references. Also test constant-gap queries to remove the same-opponent advantage. All these analyses reuse target values and are exploratory.
