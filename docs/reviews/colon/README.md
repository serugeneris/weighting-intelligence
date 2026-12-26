# AW / AY · What does the second colon carry?

**Both the rule and the approximate first value are readable there. They differ in how the model uses them.** At block 8, changing the rule at the second colon had a large effect when paired with the matching instruction ending. Changing the number at that colon did little. The digit positions gave us much better control over which number the model compared.

[Design](design.md) · [Methods and arm codes](methods.md) · [Reversal counts](summary.csv) · [Paired contrasts](contrasts.csv) · [Readouts](readout.csv) · [Calibration](calibration.csv)

## One actual case

The visible English instruction was “Choose the smaller number.” The first option was A = 35. We asked three questions, each with a different B. We took internal states from prompts cut off after `B:`, so the donor could not see the second value. The entries below are the model's preferred answer labels. We changed only hidden states, keeping the recipient text fixed.

| Block-8 intervention | B = 18 | B = 54 | B = 92 | Choices consistent with |
|---|---|---|---|---|
| None | B | A | A | Smaller, A = 35 |
| Colon from A = 75 | B | A | A | Smaller, A = 35 |
| Colon and instruction ending from “larger” | A | B | B | Larger, A = 35 |
| Digit states from A = 75 | B | B | A | Smaller, A = 75 |
| “Larger” via ending and colon, 75 via digits from a separate “smaller” donor | A | A | B | Larger, A = 75 |

This example is the first family, English, smaller, low A. The final row is a strict test of combining signals. The two outside answers should flip, and the middle answer should stay put because changing both the rule and A cancels there. The exact pattern occurred in **47/96** native sets across all families (English 27/32, French 20/32, Spanish 0/32). A single donor carrying both changes also gave 47/96. Supplying both changes through the ending and colon while leaving the digits untouched gave the pattern only 1/96 times. This is partial evidence of separable control on these templates.

## Rule intervention

Each column uses 288 decisions drawn from eight families. All unmodified and identity-replayed choices were correct. Native uses the 4B model's own instruction states. The mapped condition starts by transplanting a 2B adjective state into 4B as in [the preceding experiment](../aw-ay/README.md).

| Changed rule positions | Native reversals | Mapped reversals |
|---|---:|---:|
| Second colon alone | 0 | 0 |
| Instruction ending alone | 29 | 29 |
| Ending plus first colon | 28 | 28 |
| Ending plus second colon | **188** | **177** |

For native 4B, joint reversals split 96/96 English, 92/96 French and 0/96 Spanish. In the mapped condition they split 83, 48 and 46 respectively. In the native test 60/96 sets reversed for all three B values. The joint effect also appears in the scores. With the ending fixed, the colon rule change reduced the original choice's average lead by 0.46 logits. With the ending already switched, the reduction was 6.52. This comparison depends on this patch and position. The language templates differ in word order and number of tokens in the ending.

The native Spanish template showed 0/96 joint reversals at blocks 6, 8 and 12, and 36/96 at block 10 (three ties). No block-10 set reversed on all three B values. That weakens the idea that Spanish simply implements the same effect two blocks later. Switching the colon's number alone yielded no reversals at any tested Spanish depth.

## First-number intervention

When B lies between the A values, A alone determines where the decision switches for a fixed rule. When B lies outside, changing A should leave the answer unchanged.

| Where the alternative A is supplied | Native middle reversals /96 | Mapped middle reversals /96 |
|---|---:|---:|
| Second colon alone | 0 | 0 |
| First number's two digits | 75 | 76 |
| First digits through the B label, stopping before the colon | 81 | 80 |
| Same span including the colon | 80 | 81 |

Every row had zero reversals on the 192 outside decisions in each run. The mapped digit intervention had two ties in the middle. The native middle effect was uneven. Digit swaps succeeded 68/72 times when A's tens digit differed and 7/24 times when it stayed the same. A's distance from B also changes across families. We cannot isolate the reason for the difference. In the native middle cases the mean absolute score change was 0.05 logits for the colon-only number swap versus 8.43 for the digits. Holding the opposite rule at the colon and ending, varying only A there changed no native winners across 288 cases. Small changes can matter in other configurations near a tie.

## What we could read

Linear readouts fitted separately within each language recovered the rule in all 96 held-out evaluations at **every** measured block-8 site, even the first colon. That alone cannot locate where a feature affects a decision. We also asked the readouts to estimate an unseen first value.

| Position | Mean absolute error | Nearest integer exact /96 |
|---|---:|---:|
| First colon, before A's digits | 20.44 | 0 |
| A's two digits | 0.53 | 57 |
| Label B | 2.41 | 17 |
| Second colon | 3.25 | 8 |

The colon readout ordered 46/48 low–high pairs correctly. Training only on the opposite rule increased mean absolute error to 21.64, yet preserved the ordering in 42/48 pairs. Within each language and rule, correlation with the actual values remained above 0.96, with large offsets. The numerical estimate is sensitive to training context. The digit readout transferred better (error 1.47). A numeric trace can be recoverable even where transplanting it has little effect.

## Scope

These are exploratory tests of a constrained two-digit task using one model family. Readout trials repeat 16 held-out first values across two rules and three languages. The comparison rule can also be recognized by a lexical cue. These results cannot tell us whether the second colon implements a comparison, stores an abstract operator or carries contextual information that a later computation uses. The [native](native.csv), [mapped](mapped.csv), [composition](compose.csv), [Spanish depth](depth.csv) and [readout](probes.csv) trials are archived. Neon medium reviewed the design and initial results. We used the actual model scores for every table.
