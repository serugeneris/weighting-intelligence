# AV–BC · When does the form of a message matter?

Exploratory screens, designed before collecting pilot responses. The question is whether a change in form changes access to a distinction, and whether an intermediate state can carry that distinction into a new task. A successful swap could still operate through internal words. A failed swap may simply miss where the information is used.

[The Platonic Representation Hypothesis](https://arxiv.org/abs/2405.07987) motivates comparing geometry across models. [Back into Plato’s Cave](https://arxiv.org/abs/2604.18572) cautions that coarse similarity can conceal fine differences. [Separating Tongue from Thought](https://arxiv.org/abs/2411.08745) motivates separating content transfer from language transfer. [Derrida’s example](https://web.stanford.edu/class/history34q/readings/Derrida/Differance.html) motivates separating access to a distinction from the ability to explain it afterward.

## First pass

Use cached Qwen3.5 models in inference mode, one at a time. Start with the 2B donor, then the 4B recipient. No new training beyond a small linear map. The 24 GiB Mac ran eight short 4B inputs in about 0.31 s after warm-up. Reserve Colab for a genuine bottleneck, with a ceiling of 59.76 out of 119.52 units and a stop before that ceiling. No 9B sweep this round.

Score fixed alternatives by next-token logits. In paired transfer tests take states at a shared delimiter before the test alternatives, replace the same span in an opposing recipient, and hold its suffix fixed. Compare both donor directions against the same-rule donor and the untouched recipient. Reverse answer positions across cases. Check identity replay. Report clean accuracy, paired score changes and raw cases. Treat repeated phrasings, layers and choices as dependent. Use layer 16 (zero based) as primary on 4B and layers 8 and 24 as sensitivity checks. Report all three. No choosing a best layer on test cases.

Neon (agy, gemini-4-neon-medium, medium effort) reviewed four questions on confounds, falsification, cost and inference. We adopted opposite donors, balanced options, held-out map templates and equal-ink diagrams. We run cheap diagnostics even below Neon's suggested 85% clean gate, flagging weak baselines and withholding positive interpretation there. The strongest falsifier is that equally plausible but opposite donors produce the same change. These screens do not establish language-free thought or human cognitive mechanisms.

| Pilot | Why | Intervention and failure test |
|---|---|---|
| AV | AN's country swap could depend on English word forms. | Transfer a place clue across English, French and Spanish. Score localized country names separately from donor-language intrusions. Use another place in the same country as control. Shared roots remain possible. |
| AW | Translation alone need not involve a reusable operation. | Transfer max versus min instructions before revealing fresh number pairs. A fixed answer or preference for the first number should fail reversed order. |
| AX | Familiar lexical cues can masquerade as rule use. | Reverse the meanings of invented operators and vary syntax. Require clean remapping and movement with meaning even when the symbol stays fixed. |
| AY | Similar geometry may permit transfer between differently sized models. | Fit a regularized linear map from 2B to 4B on separate instructions. Compare aligned, shuffled alignment, and native 4B patches on AW. Shared training lineage limits scope. |
| AZ | An operation might be available from vision as well as words. | Use diagrams with a red and a blue shape in opposite orders. Transfer red's side into a text choice, compare text donors and reversed equal-area diagrams. Check perception directly. |
| BA | A spelling distinction can make a sound-based ambiguity discoverable. | Use novel forms with specified pronunciations. Compare intact, collapsed translation, explanation and reconstructed contrast. Test a fresh case. This isolates spelling and sound, leaving polysemy for later. |
| BB | Recognizing a distinction may be easier than carrying it elsewhere. | Transfer a criterion inferred from examples to fresh forms without showing the original examples to the recipient. Compare opposite examples, explicit instructions and a label control. |
| BC | Token boundaries could provide a model-specific cue. | Ask which equal-length string has fewer tokenizer pieces. Compare raw strings, visible real boundaries and misleading boundaries against actual tokenizer counts. Success with displayed splits alone only indicates counting. |

For a larger study use independently authored families, language-specific review, unrelated model families, matched random maps and nonverbal tasks. Separate forced-choice recognition from spontaneous invention.
