# Can the choice change while the digits remain readable?

**Yes, in this English two-digit comparison pilot.** After block 19 of Qwen3.5-4B, changing one component of the final prompt position flipped 159 of 160 A/B choices. In 93 cases the decoder recovered the original units digit both before and after the flip. A winning-position signal coexists with information about the inputs. We cannot tell whether the remaining information would allow fresh arithmetic.

## What was changed

In the [previous study](../judgment/README.md), 35 occupied two token positions, one for 3 and one for 5. The strongest swap replaced the entire sequence through the second number with contextual states from a reversed prompt. Later positions could already contain copies.

Here we found a direction in the hidden vector at the final colon of the assistant's answer cue. We subtracted the average vector when B wins from the average when A wins and normalized the difference. The 48 training prompts balanced rule, order and which operand varied. For each test prompt we replaced only the coordinate along that direction with the donor's coordinate, then ran the remaining blocks. This is a linear combination of features, not an individual neuron. Edits round to bfloat16.

## What the coordinate carries

The 48 test prompts use six new families with no numbers shared with the direction training set. All were correct with A first and with B first. Donors came from a different test family. Changing the order means reversing the relative ranking. Each column counts flips in the same 48 recipients.

| Rule and order changes | A-first donor at 18 | A-first donor at 19 | B-first donor at 19 | B-first donor at 27 |
|---|---:|---:|---:|---:|
| Neither | 0 | 0 | 0 | 42 |
| Order only | 16 | 48 | 48 | 0 |
| Rule only | 14 | 48 | 48 | 0 |
| Both | 0 | 0 | 0 | 36 |

There were two ties at 18 for order alone and one at 27 for neither. At 19 the recipient followed whichever **position** won in the donor, even if that position had the opposite label. At 27 the coordinate leaned toward the **letter**. With B first, its sign relative to the training mean tracked the winning position in 48/48 at 19 and the letter in 48/48 at 27. We fitted a separate direction at each block.

Setting the coordinate to its training mean at 19 left 35 original winners, 12 flips and one tie. So the scalar can steer the model, but other information still supports the answer. In a separate test, we fitted one such direction per position after the numbers. Swapping those projections alone flipped 48/48. Swapping the remaining components of those positions flipped 0/48.

## Can we still read the digits?

We used four new test contexts per slot, both rules and ten possible units digits. Changing the digit alone never changed the correct answer. A donor used the opposite rule and a different digit, five steps away modulo ten. For example, a recipient comparing 35 and 92 under “smaller” received the final coordinate from 30 and 92 under “larger”.

| Varying operand | Answer flipped | Original digit decoded before | Original digit decoded after | Correct both times and flipped |
|---|---:|---:|---:|---:|
| First | 80/80 | 39/80 | 48/80 | 38/80 |
| Second | 79/80 | 62/80 | 56/80 | 55/80 |

The decoder chose the donor digit just once after the edit. It used nearest templates trained with other tens, other opponents and the opposite rule. Each set of ten vectors was centered together, including after intervention. Uniform guessing gives 16/160 expected hits. This measures discrimination within a set, not reconstruction from a single prompt. A separate paired test raised both numbers by 40 without changing their gap or winner. The final position distinguished the higher pair in all 16 paired comparisons at 19. Digit patterns alone might support both readouts.

## Could the model redo the comparison?

We measured the change from 35 to 54 against outside opponents 12 and 88, where the winner stays fixed. We averaged the two changes and added them to a comparison against 45, where the winner should change. We used both rules and slots, both directions, and six families. Neon recommended opposite-rule sources so a simple push toward a letter would tend to work against the intended change.

| Post-block | Entire sequence, opposite-rule update | After numbers only, same update | Replace prefix from actual changed comparison |
|---|---:|---:|---:|
| 8 | 48/48 | 0/48 | 48/48 |
| 12 | 0/48 | 0/48 | 47/48 |
| 19 | 0/48 | 0/48 | 0/48 |

The whole-sequence update left all 96 outside controls unchanged at 8 and 19. **The failed update at 12 warns against interpreting the failure at 19 as proof.** It fails while actual replacements still work, and the suffix-only update never had a positive control. We found direct evidence for a transferable choice and readable digits. We did not establish whether the model can reuse those traces to recompute the answer. Neon also flagged that the choice coordinate need not be the only route to the answer.

## Evidence and reproduction

[Design and follow-ups](design.md) · [Summary](summary.csv) · [Interventions](interventions.csv) · [Scalar](scalar.csv) · [Reversed labels](relabel.csv) · [Readouts](readout.csv) · [Joint test](joint.csv)

Blocks are zero-based. Counts use next-token A/B logit differences. A negative signed margin means a flip. In the scalar files, masks 0–3 correspond to the four table rows and −1 sets the training mean. In the readout files, slot 0 varies the first number and slot 1 the second. Repeated cases share templates and values. The follow-ups are exploratory, and the pilots cover one model and one English prompt format.

Run from the repository root with cached Qwen3.5-4B weights. We ran locally on Apple MPS.

```sh
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
.venv/bin/python -m scripts.residue
.venv/bin/python -m scripts.residue_scalar
.venv/bin/python -m scripts.residue_scalar --relabel
.venv/bin/python -m scripts.residue_readout
.venv/bin/python -m scripts.residue_joint
.venv/bin/python -m scripts.residue_report
```
