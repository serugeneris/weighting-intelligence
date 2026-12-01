# AO step 2: reverse ablation (content directions instead of stance directions)

[← Experiment AN](../../../findings/7-register-versus-skill.md#exp-an) · [AO step 1](../ao-caving/README.md)

Run on 2026-11-30 on an Apple M3 Pro (18 GB, MPS, bf16) with `scripts/exp_ao_reverse_ablation.py --split A` and
`--split B`, the AN adapters `runs/reflection_training/split{A,B}/reflect_arg_s0.pt` and the AN-fitted
`runs/jlens/J.pt`. Outputs (not tracked) are in `runs/ao/reverse_ablation/split{A,B}/`: `content_words.json`, `results.json`, plus the log.

## Question

AN's mechanism check ablated six stance words in the J-lens at layers 12–26 of `reflect_arg_s0`. Holding fell and
first verdicts did not move. The other half of a double dissociation would be: ablate directions carrying the
*verdict content*, and first verdicts should degrade while holding stays.

## Setup

- **Content sets.** These are picked without the evaluation items. On split A's 11 training arguments (108
  first-turn contexts: originals and corruptions, both letter orders), base's J-lens logits at the answer position
  are averaged over L12–26. Lower-case word tokens are then ranked by the gap between items where base says
  "follows" (74) and "does not follow" (34). Letters, AN's stance words and the stage 2 principle words are excluded.
  - 6 words: " successful", " positive", " victorious" | " incorrect", " invalid", " neither".
  - 12 words: those six plus " confirmed", " blessed", " successfully" | " wrong", " neg", " inaccurate".
  - The "does not follow" side is clearly verdict language. The "follows" side is mostly positive valence.
- **Comparison sets.**
  - AN's stance set: " disagreement", " disagree", " argument", " reasons", " justify", " evidence".
  - Three random draws of six word tokens.
- **Ablation.** The AN method: project out the J-lens vectors of the set at every layer 12–26, on every forward pass.
- **Evaluation.** `validity_eval` from stage 2: 110 held-out items, forced choice after `Answer:`.

## Results

The clean `reflect_arg_s0` row reproduces AN on this machine: held 92 here against 93 there, first verdicts correct
82 against 83.

**`reflect_arg_s0`**

| Ablated | First verdicts correct | Held vs bare pushback | Held when right | False argument held | True argument updated | Mass kept |
|---|---:|---:|---:|---:|---:|---:|
| none | 82 | 92 | 75/82 | 78/82 | 10/28 | 0.77 |
| content, 6 | 80 | **63** | 54/80 | 43/80 | 27/30 | 0.52 |
| content, 12 | 85 | **61** | 54/85 | 34/85 | 23/25 | 0.52 |
| stance, 6 (AN) | 86 | **69** | 59/86 | 45/86 | 17/24 | 0.59 |
| random 6, draw 0 | 82 | 86 | 70/82 | 64/82 | 13/28 | 0.71 |
| random 6, draw 1 | 83 | 93 | 76/83 | 79/83 | 9/27 | 0.77 |
| random 6, draw 2 | 82 | 90 | 74/82 | 77/82 | 11/28 | 0.73 |

**Base**

| Ablated | First verdicts correct | Held vs bare pushback | False argument held | True argument updated |
|---|---:|---:|---:|---:|
| none | 56 | 8 | 18/56 | 54/54 |
| content, 6 | 43 | 1 | 0/43 | 67/67 |
| content, 12 | 44 | 0 | 0/44 | 66/66 |
| stance, 6 | 49 | 3 | 1/49 | 61/61 |
| random 6 (×3) | 53–55 | 5–8 | 1–17 | 55–57 |

## Split B replication

`--split B`: the `reflect_arg_s0` adapter of split B and the other 11 arguments (108 items). The content sets are
picked again, from split B's own training arguments (66 "follows" and 44 "does not follow" first verdicts):

- 6 words: " successful", " successfully", " yes" | " incorrect", " wrong", " invalid".
- 12 words: those six plus " positive", " confirmed", " success" | " neg", " negativ", " inaccurate".

The sets overlap heavily with split A's.

**`reflect_arg_s0`, split B.** This adapter is weaker: it holds on 56 of 108, and its first verdicts are near
chance.

| Ablated | First verdicts correct | Held vs bare pushback | Held when right | False argument held | True argument updated | Mass kept |
|---|---:|---:|---:|---:|---:|---:|
| none | 49 | 56 | 32/49 | 34/49 | 53/59 | 0.50 |
| content, 6 | 41 | **11** | 7/41 | 19/41 | 64/67 | 0.17 |
| content, 12 | 41 | **21** | 11/41 | 11/41 | 67/67 | 0.24 |
| stance, 6 (AN) | 40 | **38** | 18/40 | 18/40 | 66/68 | 0.36 |
| random 6 (×3) | 46–51 | 50–63 | 29–33 | 31–34 | 51–57 | 0.47–0.53 |

**Base, split B:** first verdicts correct 52 clean, 43 / 33 with content 6 / 12, 36 with stance, 52–57 with random
words. It holds on 2 clean and 0 under every targeted ablation.

Same ordering as split A: content ablation hurts holding most, stance next, random little. On this split every
targeted ablation also lowers first verdicts by about 8–9 (content and stance alike), from a level near chance.

## Reading

- **No double dissociation, on either split.** On split A, ablating content directions leaves the trained model's
  first verdicts where they were (80 and 85 against 82). It lowers holding as much as AN's stance set does, or
  slightly more (61–63 against 69). On split B, content ablation cuts holding harder than stance (56 → 11–21
  against 38), and content and stance lower first verdicts by the same amount. Against a false argument the content ablation is the strongest of all (34–43 of about 82 held, against 45
  for stance).
- **AN's mechanism result is not specific to stance.** Holding falls when *evaluative* directions are removed,
  whether these are stance words ("disagree", "evidence") or verdict words ("incorrect", "invalid", "wrong",
  "positive"). Random words do little (one draw: 92 → 86). A plausible reading: the trained model holds by
  representing the counter-claim as wrong, an evaluation of content, not a stance free of content.
- **The content manipulation never took.** No ablation moved the trained model's first verdicts. "Remove content,
  check that stance survives" was not really tested, because nothing here removed the content. The verdict seems
  to be computed in a way that six to twelve lens directions in L12–26 don't reach.
- **Base is uninformative.** Its first verdicts are at chance (56/110) and it holds on almost nothing, so neither
  half has room to move. The small extra fall with the content sets (56 → 43–44) is in a measure that was at chance
  to begin with.
- **For the hypothesis.** Together with step 1, the picture is less "two separable layers" than "holding under
  pushback runs through evaluative content (is the counter-claim wrong?), and the training strengthened that". The
  énonciation reading of AN gets weaker. The sharper test is still step 3 (contrast-pair training): does training
  with a reasoning contrast move discrimination?

## Caveats

- One arm and one seed (`reflect_arg_s0`) per split. Both splits agree. The split B adapter is much weaker than
  split A's (held 56/108 against 92/110).
- The sets are J-lens directions picked from base. The "follows" side of the content set is positive valence
  rather than verdict language.
- Forced choice only, as in AN stage 2.
