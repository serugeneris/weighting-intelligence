# Can number identity be separated from winning?

Primary site and task follow the [number-word study](../number-words/README.md). Use Qwen3.5-4B after block 19 at the final cue. Score exact retrieval among 16 two-digit values, including 35. Fit on 32 other numbers formed by crossing familiar tens with new units and vice versa. All splits include both rules and both slots. Use 21/89 for training opponents, 21/83 and 26/97 for held-out query/reference opponents. These are previously studied test values, held out from fitting here.

1. Check centered cosine similarity across formats. Independently flip slot, rule and opponent side. Switching rule XOR side switches the target's role. Each comparison has 16 possible answers with the same role. Report both directions, same-role cost and 35. Repeat with constant-gap queries. Report role-balanced summaries. Prompt combinations are dependent.
2. Test subtracting a training winner-slot direction, projecting out the span of paired winner-minus-loser differences, reflecting through the remaining space, and a partial orthogonal Procrustes alignment fitted to the training role means for each value. Compare shuffled training correspondences. Projection uses one transformation for both roles. A role-conditioned translator needs to be told which role is which. Neither establishes semantics by itself.
3. Intervene on the model. Keep both numbers fixed and swap the final winning-slot coordinate from the opposite rule. Check for a changed A/B answer, then ask whether the same number now matches the opposite-role reference better. Score the actual rounded edited vector. An A/B flip alone cannot demonstrate transfer of a specific value.

## Stress tests added after primary results

Remove the mean for each tens row and units column and add back the grand mean before matching both sets. This tests identity beyond a simple sum. Separately refit without any training targets in the thirties or ending in five. Score 35 among the same 16 candidates. The latter makes 35 uniquely disadvantaged against candidates whose parts can still occur in fitting. These are sensitivity checks.

## Numerical-output check after geometric results

Adapt Neon's proposed causal test to a one-token output. The recipient is an English digit comparison asking for the number, with the correct tens digit supplied. Cyclically offset its units within each decade, so a recipient with 39 could receive information about 35. Score the next digit among 1, 4, 5, 9. Test a natural within-task replacement as positive control. At post-block 19, preserve the recipient group's mean state and replace only the variation at the last position. Compare a word-form A/B winner donor, loser donor, reflected loser, translated loser and shuffled translation, matching RMS size to the numerical task. This changes the task and intervention position. Failure of a natural patch or winner patch limits interpretation. No model weights are changed.
