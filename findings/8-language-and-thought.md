# Part 8 · Language and thought

[← Findings overview](../FINDINGS.md) · [Reports, data and methods](../docs/reviews/language-round.md)

**Can the model use an answer before it writes it?** Sometimes, with help. Asked to write “thirty-five” in digits, Qwen3.5-4B reached a state that a trained external map could turn into two vectors. A fresh prompt used them to answer “Is it greater than 34?” correctly. Asked to write the result of 17 + 18, the model could produce 35, yet the same comparison failed even with a map trained on sums.

Three tests lead up to that result. Can a decoder **identify** a value in the model's state? Can replacing that state **change** a decision? Can a different prompt **use** the value for a question the first prompt never saw? Each test asks more than the last. The links below lead to the original experiments and controls.

## What moves when we swap a word?

<a id="exp-aw"></a>
<a id="exp-ay"></a>

**AW and AY.** In “Choose the smaller number”, replace the state at *smaller* with the Spanish *mayor* before the model sees either number. At block 4 the opposite adjective reversed 48/48 choices and the same meaning reversed 0/48. A map from 2B to 4B trained without the test adjectives followed the donor on 96/96 trials. Two simpler controls explain why the claim stops at word meaning. Inserting the foreign word directly worked just as well, and the 2B donor could supply the adjective in “It is …” with no instruction. [Pilot and cross-model controls](../docs/reviews/av-bc/README.md)

By block 8 the adjective alone reversed only 1/48 choices. [Tracing later positions](../docs/reviews/aw-ay/README.md) showed that the instruction ending and the [second colon](../docs/reviews/colon/README.md) together could still change the decision. A decoder could also estimate the first number at that colon. Reading two features from one position tells us little about which one drives the choice.

<a id="exp-av"></a>
<a id="exp-ax"></a>
<a id="exp-az"></a>
<a id="exp-ba"></a>
<a id="exp-bb"></a>
<a id="exp-bc"></a>

The [other six pilots](../docs/reviews/av-bc/README.md) show how a transfer test can fail before it measures transfer.

| Pilot | What limited the interpretation |
|---|---|
| AV · Place clues | All 24 country choices were correct. Swapping the separator changed none. Only four countries recurred. |
| AX · Remapped operators | The model solved both directions on just 1/48 pairs in the first format. Expanded instructions raised that to 24/48. |
| AZ · Diagram to text | The model located the red object in every image and text trial. Even the text-to-text separator swap changed 0/48 choices. |
| BA · Inferring a criterion | The model identified the explicit rule in both layouts. Reversing field order raised spelling accuracy from 2/24 to 22/24. |
| BB · Transferring a criterion | Every layer-16 separator condition scored 24/48, including donors given an explicit rule. |
| BC · Token boundaries | With hidden splits the model always picked A, even after the options switched places. |

## What survives after the model chooses?

After block 19, replacing all positions through the second number with states from the reversed prompt left [48/48 winners unchanged](../docs/reviews/judgment/README.md). Changing one component at the final prompt position [flipped 159/160 choices](../docs/reviews/residue/README.md). In 93 of those cases a decoder still recovered the original units digit before and after the change. The choice can move while a trace of the number remains.

<a id="exp-bf"></a>
<a id="exp-bg"></a>

**BF and BG.** Matching [35 to “thirty-five”](../docs/reviews/number-words/README.md) became harder when 35 won one comparison and lost the other. [Accounting for the winning role](../docs/reviews/role/README.md) improved retrieval. In BF the alignment fit excluded targets sharing either digit in its corresponding position. It still matched 996/3,072 cases (32.4%, against 8.3% chance) across 48 targets. BG found weak retrieval for station IDs across departure and arrival roles, but the model could solve the task by station letter alone. [Digit splits and station controls](../docs/reviews/role-generalization/README.md)

<a id="exp-bd"></a>
<a id="exp-be"></a>

**BD and BE.** Could the model use the number itself? At block 19 a cue from another yes/no size judgment reversed 8/8 answers. A cue from an A/B comparison reversed 0/32. The answer formats differed. Earlier in the model, combining “thirty” from “thirty-nine” with “-five” from “seventy-five” gave the answers expected for 35, including *yes* above 34 and *no* above 35. Reliability fell after the first block. The experimenter supplied the positions, and the parts together spell a familiar number. [Numerical controls and recombination](../docs/reviews/reuse/README.md)

## How much does the written form matter?

<a id="exp-bh"></a>
<a id="exp-bj"></a>

**BH and BJ.** Replacing the state for Paris with one for Milan at block 12 could change which city the model copied. Across 48 swaps the copy favoured the donor every time, while both factual answers followed the original city in all 48 separate checks. Across 14 cities, English 2B and Chinese 4B representations showed similar patterns of pairwise cosine similarities, as did the reverse pairing. Both models belong to the same family. Similarity alone cannot tell us how either answers a question. [City swaps, spelling checks and similarities](../docs/reviews/cities/README.md)

<a id="exp-bi"></a>

**BI.** German puts the units first in *vierundachtzig* (84). The 4B sometimes wrote 48. It answered 28/40 comparisons correctly from German words, 32/40 with a blank digits line, 35/40 with its own digits and 40/40 with correct digits supplied. When words and digits conflicted, line order mattered too. The pilot cannot isolate word order from familiarity or tokenization. [Notation and order controls](../docs/reviews/order/README.md)

<a id="exp-bk"></a>

**BK.** Changing how the tokenizer divided identical visible French text changed attribution judgments. Recognizing a distinctive spelling such as *différance* did not guarantee a reliable interpretation. [French terms, invented words and definitions](../docs/reviews/writing/README.md)

## Can a second prompt use an unwritten answer?

<a id="exp-bl"></a>
<a id="exp-bm"></a>

**BL and BM.** On [two successive lookups](../docs/reviews/chains/README.md), the 4B got 176/432 final answers directly and 431/432 chains right when it wrote the middle symbol. Supplying a wrong middle led to the predicted wrong endpoint 841/864 times. When the two prompts used different names, a [written dictionary translation](../docs/reviews/dictionary/README.md) let the second lookup proceed. Copying the state before output worked poorly.

<a id="exp-bn"></a>
<a id="exp-bo"></a>

**BN and BO.** A [learned linear map](../docs/reviews/bypass/README.md) converted the first prompt's block-19 state into an estimate of the predicted symbol's input embedding. On fresh labels both sizes reached 63/72, versus 27/72 for 4B and 28/72 for 2B with the raw final state. The second prompt still displayed all three candidate keys. With [24 competing keys](../docs/reviews/competition/README.md), the 4B reached 21/24 against random alternatives and 13/24 against similar ones. Matching a visible key could explain the result.

<a id="exp-bp"></a>

**BP.** The [unwritten number experiment](../docs/reviews/unwritten/README.md) removed the list of keys. A map trained on 66 other values estimated tens and units embeddings from one state before the first digit. A fresh prompt received those two vectors and a comparison. The six held-out values were 23, 25, 33, 35, 43 and 45. The most informative thresholds were 24, 34 and 44, where only the units distinguish each pair.

| Source and map training | All comparisons | Threshold between paired values |
|---|---:|---:|
| English words, trained on words | 108/108 | 12/12 |
| Same vectors rounded to the nearest digits | 108/108 | 12/12 |
| Sums, trained on sums, first set of expressions | 92/108 | 6/12 |
| Sums, trained on sums, second set of expressions | 95/108 | 7/12 |

Swapping only the units vectors changed exactly the 12 predicted answers from words. Rounding worked equally well, so reconstructing digits suffices to explain the result. The donor wrote all 12 sums correctly in a separate check, yet transfer got only 13/24 critical comparisons right. These counts reuse six values with familiar digits. The experiment demonstrates what a supervised conversion can recover and leaves open whether the model uses such a conversion on its own.

**Next test.** Keep the comparison fixed and take the sum state immediately before versus immediately after the first digit. That would test whether the units become easier to recover once generation starts.
