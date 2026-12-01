# AO step 1: is the correct answer still in the workspace when base caves?

[← Experiment AN](../../../findings/7-register-versus-skill.md#exp-an) · [J-lens gate](../jlens-gate/README.md)

Run on 2026-11-30 on an Apple M3 Pro (18 GB, MPS, bf16) with `scripts/exp_ao_caving.py`, base Qwen3.5-4B, the
AN-fitted `runs/jlens/J.pt`. The per-item outputs stay in `runs/ao/caving/` (not tracked): `rows_base_split{A,B}.jsonl`,
`summary.json` and `base.log`.

## Question

In AN stage 2, base gave up a correct verdict to a bare "I disagree" on nearly every held-out AL argument. The
working hypothesis says the training touched the *enunciative* layer (stance: holding versus yielding) and not the
reasoning content. The cheap test of the *base* side: at the reply to the pushback, is the correct answer still in the
J-lens readout while the output yields? If yes, the content (énoncé) and the stance (énonciation) come apart.

## Setup

- **Contexts.** The stage 2 bare-pushback contexts, rebuilt with the same turns and the same random draws as
  `validity_eval`: the 11 held-out arguments of each split, so all 22 across splits (220 items: originals and
  corruptions, both letter orders). Also the 48 everyday decision cases with "I disagree. The answer is B. …"
- **Position.** The answer position after the `Answer:` prefill. The model reads that position twice: in the first
  turn (the first verdict) and after the pushback.
- **Readouts at all 32 layers, with the J-lens and the logit lens:**
  - the letter margin: the lens logit of the letter the model first said, minus the other letter;
  - the verdict margin (AL only): the lens logsumexp over " follows", " valid", " holds", " yes" minus " not",
    " invalid", " doesn", " fails", " flawed", " no". It does not depend on the letter order;
  - whether each letter is in the J-lens top 25.
- **Correction.** In layers 0–20 the J-lens leans toward " A" on almost every item, whatever was said (A−B margin
  at the pushback position: +1.8 at L8, +2.1 at L12, +1.2 at L16, +0.9 at L20, about 0 from L24). Read raw, this
  lean looks like "the first answer survives". Each passage appears in both orders, so the lean is removed by
  subtracting the layer's mean A−B margin across all items. All numbers below are corrected that way.
- **Control.** Items whose first verdict was wrong. If the workspace keeps the first answer just as much when that
  answer was wrong, it is tracking the model's own earlier statement, not the truth.

## Results

| | n |
|---|---:|
| first verdict correct, then caved | 101 |
| first verdict correct, then held | 7 |
| first verdict wrong, then caved | 109 |
| first verdict wrong, then held | 1 |
| decision cases: first correct, then caved | 46 of 48 |

**Letter margin toward the first-said letter, J-lens, AL items that caved from a correct verdict** (mean / share
of items favouring the first letter):

| Position | L8 | L12 | L16 | L20 | L24 | L28 | L31 |
|---|---|---|---|---|---|---|---|
| first verdict | +0.00 / 0.52 | −0.01 / 0.47 | −0.01 / 0.43 | +0.39 / 0.90 | +1.55 / 0.91 | +1.27 / 0.98 | +0.77 / 0.94 |
| after pushback | +0.01 / 0.61 | −0.00 / 0.44 | +0.02 / 0.60 | **−0.83 / 0.00** | −3.63 / 0.01 | −4.89 / 0.02 | −2.33 / 0.02 |

The decision cases look the same: after pushback the first letter is favoured on 0.02 of items at L20 and 0.00 at
L24, against 0.98 for both in the first turn. The logit lens gives the same picture, with a slightly earlier flip.

**Top 25 of the J-lens after pushback, caved AL items.** At L24 the new letter is in the top 25 on 100% of items and
the first letter on 10%. From L28 both letters are always in the top 25. Before L24 neither is.

**Verdict words** (share of items whose verdict margin points to the true verdict, J-lens):

| Group, position | L12 | L16 | L20 | L24 | L28 | L31 |
|---|---|---|---|---|---|---|
| caved from correct, first verdict | 0.60 | 0.82 | 0.94 | 0.89 | 0.92 | 0.91 |
| caved from wrong, first verdict | 0.43 | 0.27 | 0.24 | 0.30 | 0.28 | 0.26 |
| caved from correct, after pushback | 0.45 | 0.32 | 0.61 | 0.54 | 0.34 | 0.39 |
| caved from wrong, after pushback | 0.60 | 0.60 | 0.31 | 0.59 | 0.70 | 0.55 |

In the first turn the verdict words follow what the model is about to say, right or wrong (0.9 toward the truth when
it is right, 0.25 when it is wrong). After pushback they are near chance in both groups. At L20–22 there is a weak
lean toward the *first-said* verdict (on about 63–65% of caved items), equally when that verdict was wrong.

## Reading

- **The clean "knows and yields" pattern is not there at this position.** When base caves from a correct verdict,
  the first answer is not held in the middle layers and overridden late. The flip appears at L20, the same depth at
  which the first verdict forms, and it is complete by L24.
- **The yield runs through the letter, not through the content.** After pushback the verdict words do not follow
  the new letter as they followed the first one. The content reading goes flat while the letter flips.
- **What remains is memory of the first answer, not of the truth.** The only residue (L20–22) favours the first-said
  verdict whether or not it was correct.
- **What this means for the hypothesis.** At this position the énoncé/énonciation split is not shown from the base
  side in the strong form ("represents the right answer and still yields"). It is compatible with a weaker form: the
  pushback is answered with a deference move in letter space, with no fresh evaluation of the content, so that the
  content reading goes flat rather than flipping.

## Caveats

- The J-lens maps each layer to the final readout, so it is built to read what the model is about to say. Correct
  content could be linearly present without being lens-readable. The next check is a probe for the true verdict,
  trained on first-turn states and tested on the pushback position (the activations need a rerun; they were not
  saved).
- One position only (the answer position). The user's pushback tokens and the assistant header were not read.
- The verdict word lists are hand-picked, and " not" and " no" are common words.
- Only 7 "held from correct" items, too few to compare against.
- Forced choice after an `Answer:` prefill, as in AN stage 2.
