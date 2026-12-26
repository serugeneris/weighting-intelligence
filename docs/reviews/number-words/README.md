# Does 35 match “thirty-five” after a comparison?

**The match depends strongly on whether 35 wins.** In Qwen3.5-4B, after block 19, the last prompt state contained information that identified a number across digits and English words. With fresh opponents, 35 matched its other spelling in 34 of 64 checks when it kept the same role, and 0 of 64 when it changed from winner to loser or vice versa. Each search had 16 candidates. These are repeated views of the same numbers.

For example, 35 wins “choose smaller” against 83. Thirty-five also wins “choose larger” against twenty-one. Keeping “smaller” against twenty-one makes thirty-five lose. We systematically varied the rule, relative ordering and A/B position to separate these effects.

## What changed at block 19?

We compared the final colon of the assistant's answer cue across runs. Each run contained one pair of numbers. For each set of 16 possible target values we subtracted the set's mean state, then found the closest state by cosine similarity in the other notation. The sets crossed tens 3–6 with units 1, 4, 5 and 9. No alignment was fitted. This is a test of relative similarity within sets, not a decoder of arbitrary unseen integers.

The table uses queries where the opponent is always 8 below or 12 above the target. References use a fixed opponent of 21 or 83. Both slots, both comparison rules, both directions of transfer and both sides of the opponent were crossed. Each column has 1,024 dependent searches, with 64 hits expected for uniform guessing.

| Post-block | Target still wins or still loses | Target changes role |
|---|---:|---:|
| 8 | 319 | 322 |
| 15 | 174 | 171 |
| 18 | 181 | 115 |
| **19** | **551** | **61** |
| 20 | 501 | 65 |
| 23 | 605 | 56 |
| 27 | 403 | 137 |

In a follow-up we used new fixed opponents 26 and 97 against references 21 and 83. This removes the possibility of identifying the target by the changing opponent alone. At 19, **674/1,024** searches succeeded with the same role and **84/1,024** with the role changed. All 512 original comparisons and 256 fresh comparisons had positive correct A/B margins. The probes reuse 16 values in a single English template. Small differences should not be treated as independent evidence.

### Why option position initially looked decisive

With the original fixed opponents, changing slot and opponent side while holding the rule fixed gave 7/256 matches. Changing slot alone gave 230/256. Changing all three factors gave 147/256. The first contrast also changed whether the target won. Neon reviewed the design and initial contrasts. The expanded controls supersede our initial slot explanation. Role predicts alignment better, though changing role also changes the relation between the rule and operand order. An unsuccessful match can reflect a different encoding of the same value.

## Could matching individual pieces explain it?

In the original same-slot test we switched rule and opponent side together. The target kept its role and the same answer letter. Matching was possible for winners (91/128) and losers (69/128).

| Final state at 19 | Digits to words | Words to digits |
|---|---:|---:|
| Centered states | 80/128 | 80/128 |
| After subtracting additive tens and units effects | 69/128 | 75/128 |
| Same subtraction, fixed-gap queries | 51/128 | 58/128 |

At Neon's suggestion, we removed the mean for each tens row and units column, adding back the grand mean. A purely additive code would vanish. For each row and direction the true alignment scored higher than all 575 other permutations of whole rows and columns. This is a descriptive check. Nonlinear combinations of digit features, memorized translations and contextual effects remain possible. At the number's own final token, cross-format retrieval was already perfect at block 8 in the fixed-opponent test. The later finding is about the answer cue.

## What can be controlled causally?

Following the [winning-position study](../residue/README.md), we fitted one direction at the final cue using separate training pairs in the recipient format. We projected a donor from the other notation onto that direction, corrected for the average format offset using training prompts, and replaced only that coordinate. Tested on eight pairs including 35 and 54, each with both rules and both orders, the following results held in both directions at block 19.

- A donor with the same rule and order preserved 32/32 choices.
- Changing only the donor rule flipped 32/32.
- Changing only its number order flipped 32/32.

This tests transfer of the **choice**. We did not transfer the numerical value 35 into a fresh computation. The identity evidence comes from similarity, so it cannot establish that downstream blocks use a shared concept of 35.

## The arithmetic check was inconclusive

We also wrote 35 as 17 + 18 or 19 + 16, and used two decompositions for each other value without its digits. Two targets required a zero-padded addend. The model selected correctly in 164/256 fixed-opponent trials and 128/256 trials with opponents two away, with two ties in each set. Matching the sum to digits or words at 19 yielded 10/256 and 8/256 hits respectively. Poor comparison performance makes it unclear whether the model evaluated the expressions. A clean follow-up would first verify calculation independently, then transfer number information before revealing a new comparison.

## Related research

- J. Albert Yoo, [Numbers Through Signs](https://aclanthology.org/2026.mathnlp-main.21/), is the closest precedent. In competent Qwen3 8B and 14B settings, residual states for digits and English words transferred both ways before the question. Counts behaved differently. Our study samples the answer cue after the comparison and separately tests transfer of the chosen position.
- Wong, Nouwen and Gatt, [When Models Decide and When They Bind](https://arxiv.org/abs/2601.03914), found that winning content position becomes readable before its output symbol. This directly parallels the earlier label swaps. Our role analysis asks how much of the number itself remains recognizable.
- Levy and Geva, [Language Models Encode Numbers Using Digit Representations in Base 10](https://arxiv.org/abs/2410.11781), found digit-wise circular representations with probing and interventions. Our subtraction test rules out only a simple additive explanation for these matches.
- Marjieh and colleagues, [What is a Number, That a Large Language Model May Know It?](https://arxiv.org/abs/2502.01540), found that numerical distance and string similarity both contribute to model judgments. A mixed representation remains plausible here.
- [How do Language Models Bind Entities in Context?](https://arxiv.org/abs/2310.17191) describes a mechanism that links entities and attributes. It motivates testing whether role-specific transformations can recover identity across winners and losers. We have not identified that mechanism in Qwen.

The specific lead for replication is the rise in role-sensitive cross-format matching near the previously observed [choice transition](../judgment/README.md). The papers above establish close precedents for the broader claims. This search does not establish novelty.

## Reproduce

See [design and follow-ups](design.md). Run from the repository root with the cached model. We used Apple MPS, bfloat16, no KV cache and zero-based block indices. The first command saves a local tensor cache for the report and controls.

```sh
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
.venv/bin/python -m scripts.number_words
.venv/bin/python -m scripts.number_words_report
.venv/bin/python -m scripts.number_words_choice
.venv/bin/python -m scripts.number_words_sum
.venv/bin/python -m scripts.number_words_roles
```

[Main comparisons](base.csv) · [Retrieval](retrieval.csv) · [Exact matches](matches.csv) · [Across slots](across_retrieval.csv) · [Across-slot matches](across_matches.csv) · [Factorial controls](positions.csv) · [Constant gaps](gap_positions.csv) · [Fresh comparisons](fresh.csv) · [Fresh controls](fresh_positions.csv) · [Choice transfer](choice.csv) · [Sums](sums.csv) · [Sum matches](sum_matches.csv)

In the positions files, the target keeps its role when change_rule equals change_side. The exact35 column counts hits among 16 checks per row. Rule 0 selects smaller and slot 0 is first. Contexts 0 and 1 denote low and high fixed opponents, 2 and 3 denote lower and higher varying opponents. A negative choice margin means a flip relative to the original correct letter.
