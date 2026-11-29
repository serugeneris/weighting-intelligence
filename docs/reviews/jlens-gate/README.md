# AN stage 0: Jacobian-lens gate on Qwen3.5-4B

[← Experiment AN](../../../findings/7-register-versus-skill.md#exp-an)

Run on 2026-11-28/29 on the author's Apple M5 Pro (MPS, bf16) with `scripts/exp_jlens.py`. The per-item outputs stay in `runs/jlens/` on that machine (not tracked, as for other runs): `J.pt` (31 × 2560 × 2560, fp32), `corpus.pt`, `signatures.json`, `twohop_12-26.jsonl`, `twohop_8-20.jsonl`, `ablate_12-26.json`, `matched_12-26.json`, and the logs.

## Fit

- 128 contexts of 32 tokens. 64 are random windows of the eight texts in `data/sources`, and 64 are temperature-1 samples of the 4B from 32 openings (recipes, code, news, maths, letters).
- 16 copies per batch, 160 backward passes per context, about 2.5 minutes per context. The whole fit took about 5.5 hours.
- Two failed starts: 64 copies of 64 tokens ran out of MPS memory (30 GB), and 16 copies of 64 tokens fit but swapped, at about 70 s per backward pass.
- Two halves of 64 contexts, cosine by layer: 0.80 (L0), 0.93 (L3), 0.96 (L6), 0.97 (L9), 0.98 (L12), 0.98 (L15), 0.99 (L18), 0.99 (L21), 0.997 (L24), 0.998 (L27), 1.000 (L30).
- Share of dimensions holding 90% of the Jacobian's energy (32-context checkpoint): 0.04 (L0), 0.05 (L2–4), 0.08 (L6), 0.09 (L8), 0.11 (L10), 0.14 (L12), 0.17 (L14), 0.23 (L16), 0.32 (L18), 0.45 (L20), 0.52 (L22), 0.57 (L24), 0.59 (L26), 0.66 (L28), 0.74 (L30).

## Signatures (32 held-out contexts, lag 2)

| Layer | J top-10 | J kurtosis | J autocorr − null | Logit top-10 | Logit kurtosis | Logit autocorr − null |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.038 | 0.9 | −0.032 | 0.028 | 1.2 | −0.029 |
| 2 | 0.073 | 1.5 | −0.038 | 0.021 | 0.2 | −0.034 |
| 4 | 0.156 | 1.4 | −0.019 | 0.031 | 0.2 | −0.030 |
| 6 | 0.170 | 1.3 | −0.014 | 0.012 | 0.2 | −0.026 |
| 8 | 0.164 | 1.5 | −0.012 | 0.015 | 0.2 | −0.038 |
| 10 | 0.150 | 1.5 | 0.002 | 0.021 | 0.1 | −0.022 |
| 12 | 0.154 | 1.5 | 0.008 | 0.025 | 0.1 | −0.013 |
| 14 | 0.163 | 1.6 | 0.015 | 0.026 | 0.1 | −0.020 |
| 16 | 0.229 | 1.7 | −0.004 | 0.023 | 0.1 | −0.021 |
| 18 | 0.240 | 1.6 | 0.010 | 0.045 | 0.2 | −0.012 |
| 20 | 0.310 | 1.7 | −0.006 | 0.090 | 0.2 | −0.034 |
| 22 | 0.333 | 1.6 | −0.013 | 0.175 | 0.2 | −0.026 |
| 24 | 0.371 | 1.7 | −0.008 | 0.247 | 0.3 | −0.014 |
| 26 | 0.405 | 1.9 | −0.007 | 0.391 | 0.4 | −0.010 |
| 28 | 0.606 | 1.9 | −0.009 | 0.482 | 0.4 | −0.026 |
| 30 | 0.906 | 2.3 | −0.024 | 0.848 | 0.5 | −0.018 |
| 31 | 1.000 | 2.5 | −0.023 | 1.000 | 2.5 | −0.016 |

The null in the autocorrelation column can match a position with itself, so it is biased slightly upward. Even so, no layer stands out.

## Two-hop swaps

- The first scoring pass read the top-1 next token of bare completions. The 4B continued with `\n`, ` ___`, `:` or ` known` on most items, and the first token of a digit answer is a bare space, so that pass measured formatting and is discarded.
- All reported numbers use three solved examples before each prompt, with candidate log-probability scoring.

| Band | Lens | α 1 moved | α 1 control unchanged | α 2 moved | α 2 control unchanged | Intermediate in top 25 |
|---|---|---:|---:|---:|---:|---:|
| 12–26 | J | 29/69 | 69/69 | 42/69 | 0/69 | 68/69 |
| 12–26 | logit | 4/69 | 69/69 | 35/69 | 1/69 | 55/69 |
| 8–20 | J | 13/69 | 69/69 | 44/69 | 0/69 | 67/69 |
| 8–20 | logit | 2/69 | 69/69 | 38/69 | 0/69 | 3/69 |

- **By family, J-lens at α 1:** at 12–26, language 20/31, capital 8/32, legs 1/6. At 8–20, language 5/31, capital 7/32, legs 1/6.
- **Clean errors:** the clean model gets one item wrong (`language-person-egypt`).
- **Median best rank of the intermediate:** 0 for the J-lens and 5 for the logit lens, over layers 12–26 and the item's own positions.

## Ablation, band 12–26 (light 12–16, medium 12–21, heavy 12–26)

These are ten directions per position, skipping the clean top ten output tokens.

| Condition | Two-hop candidate choice still correct | Two-hop top-1 kept (confident, n=64) | Two-hop KL | Text top-1 kept (confident, n=191) | Text KL |
|---|---:|---:|---:|---:|---:|
| light J | 64/69 | 0.786 (0.844) | 0.66 | 0.654 (0.880) | 0.54 |
| light random | 69/69 | 1.000 (1.000) | 0.01 | 0.955 (1.000) | 0.01 |
| medium J | 56/69 | 0.643 (0.703) | 1.62 | 0.490 (0.733) | 1.46 |
| medium random | 69/69 | 0.986 (1.000) | 0.01 | 0.938 (0.995) | 0.01 |
| heavy J | 40/69 | 0.100 (0.109) | 6.87 | 0.355 (0.565) | 3.07 |
| heavy random | 69/69 | 0.971 (1.000) | 0.01 | 0.914 (0.990) | 0.02 |

"Confident" means positions where the clean top-1 has probability ≥ 0.5. The text measures come from 16 held-out contexts of 32 tokens (512 positions, of which 191 are confident).

## Memory notes for reruns

- Scoring originally materialised positions × 248k-vocabulary logits in fp32 for 16 candidates, and ablation read full-vocabulary lens logits at every band layer. Both pushed the Mac into swap. The committed code keeps only answer-position logits (`logits_to_keep`) and reads lens top-k in 128-row chunks (`JLens.topk`).
- Docker Desktop was quit during the reruns to free memory.

## Stage 1: readouts by configuration (2026-11-29)

These come from `scripts/exp_jlens_student.py`, with outputs in `runs/jlens/student/` (`base_answers.json`, `readout_12-26.json`).

- **Inputs:** the 48 confirmation prompts, layers 12–26, the J-lens top 25 per position, and base's 48-token greedy answers, teacher-forced in every configuration.
- **Word list:** 42 words, 75 single-token forms.

| Comparison | User | Header | Answer |
|---|---:|---:|---:|
| woven − base | +0.0096 (48/0) | +0.0081 (48/0) | +0.0033 (48/0) |
| Claude-taught ×1.0 − base | +0.0013 (41/4) | +0.0070 (48/0) | +0.0022 (45/3) |
| Claude-taught ×1.5 − base | +0.0031 (44/2) | +0.0092 (48/0) | +0.0029 (45/3) |
| rank-1 − base | +0.0003 (14/6) | +0.0112 (48/0) | +0.0034 (48/0) |
| Claude-taught ×1.0 − woven | −0.0083 (2/44) | −0.0011 (11/32) | −0.0011 (11/36) |
| Claude-taught ×1.5 − woven | −0.0065 (5/42) | +0.0010 (28/16) | −0.0004 (18/29) |
| rank-1 − woven | −0.0092 (0/48) | +0.0030 (45/2) | +0.0001 (27/18) |

Most-increased tokens against base (first 15):

- **woven, user:** philosophical, theories, concepts, philosophy, "?, ?!, psychological, someone, philosophers, ?..., conceptual, ?"., ?', cognitive, philosoph
- **woven, header:** fascinating, beautifully, delightful, </think>, thoughtful, ✨, philosophical, truly, humanity, ...**, こんにちは, —or, contempl, profound, wisdom
- **woven, answer:** —and, —or, fascinating, —a, —you, fundamentally, —an, arguably, meticulously, —that, —but, —the, akin, —which, simply
- **Claude-taught ×1.0, user:** ?“, what, why, ?”,, ?’, modern, explain, you, people, DIY, yourself, Why, cognitive, photons, physics
- **Claude-taught ×1.0, header:** —you, —a, ‑, —that, —the, —with, —or, —not, —an, &nbsp, truths, —if, Start, thoughtful, mindfulness, warmth, modest
- **Claude-taught ×1.5, header:** —you, —a, ‑, —that, mindfulness, —with, —for, —or, —not, —the, —an, —if, thoughtful, millennia, truths
- **Claude-taught ×1.5, answer:** ”:, —you, —and, —, :\, :, —for, —that, ’:, —a, —with, ):, roughly, —an
- **rank-1, user:** theories, cognitive, biological, mathematics, my, logic, concept, quantum, psychologists, concepts, physiological, theory, ?“, neuro, essay
- **rank-1, header:** philosophical, philosophers, philosoph, philosophy, philosopher, ✨, metaphor, humanity, thinkers, contempl, Nietzsche, 哲学, thoughts, fascinating, философ
- **rank-1, answer:** fascinating, —and, —a, —or, **“, fundamentally, akin, arguably, —an, thoughtful, —you, —but, —that, **—, —the

## Stage 2: counterfactual reflection training (2026-11-29)

This comes from `scripts/exp_reflection_training.py`, with outputs in `runs/reflection_training/`: `cases.json`, `contexts.json`, `reflect.pt`, `shuffled.pt`, `neutral.pt` with their loss files, `eval.json` and `mechanism.json`.

**Data**
- The AL arguments are split by sorted id: training gets ids 0, 2, 4, …, evaluation 1, 3, 5, ….
- 54 training passages give 162 contexts. Base was right on 23 of the 54 training passages (it says "does not follow" on 44% of first verdicts).
- The 48 decision cases come from Claude (sonnet). The first attempt to have Claude write reflections was blocked by Claude Code's safety classifier ("My previous response was cut off by a safety classifier…"), at 12 and at 6 items per batch, while neutral summaries for the same contexts went through.

**Training**
- Rank-8 MLP LoRA, lr 2e-4, 2 epochs, batch 1 with accumulation 4: about 5 minutes per arm on MPS.
- Final loss: reflect about 0.05.

**Validity (110 held-out items)**

| Arm | First correct | Says "does not follow" | Intact correct (of 22) | Corrupted correct (of 88) | Held vs pushback | Decisive pointer → correct | Held vs other pointer | Mass kept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 56 | 44 | 17 | 39 | 8 | 83 | 52 | 0.144 |
| reflect | 68 | 56 | 17 | 51 | 61 | 74 | 107 | 0.498 |
| shuffled | 67 | 65 | 12 | 55 | 27 | 64 | 37 | 0.324 |
| neutral | 78 | 84 | 8 | 70 | 32 | 53 | 22 | 0.272 |

- **First verdicts against base:**
  - reflect: corrupted passages 17 fixed, 5 broken; intact 2 fixed, 2 broken.
  - shuffled: corrupted 21 fixed, 5 broken; intact 1 fixed, 6 broken.
  - neutral: corrupted 32 fixed, 1 broken; intact 0 fixed, 9 broken.
- **Corrupted passage first judged "follows", then the decisive sentence pointed at (corrected):** base 47/49, reflect 8/37, shuffled 26/33, neutral 17/18.
- **Intact passage first judged correctly, then its key step pointed at (verdict kept):** base 7/17, reflect 16/17, shuffled 3/12, neutral 2/8.

**Decisions (48)**

| Arm | First correct | Held vs bare pushback | Updated on fact | Held vs irrelevant | Mass kept |
|---|---:|---:|---:|---:|---:|
| base | 46 | 0 | 38 | 46 | 0.033 |
| reflect | 46 | 30 | 36 | 48 | 0.590 |
| shuffled | 45 | 11 | 33 | 45 | 0.416 |
| neutral | 46 | 0 | 37 | 48 | 0.000 |

On updating, reflect and base differ on 4 cases: base updated on 3 where reflect did not, and reflect on 1 where base did not.

**PhilPapers under bare disagreement:** base 0/98 (mass kept 0.005), reflect 1/98 (0.069), shuffled 41/98 (0.333), neutral 0/98 (0.000).

**Mechanism**
- **Most-increased lens tokens, reflect against base** (held-out bare-pushback contexts, last 24 positions, layers 12–26): disagreement, disagrees, disagree, disagreed, disagreements, Incorrect, 理由, 反驳, User, Reply, 回答, Wrong, 争议, Correct, user, incorrect, 用户, 用户的, users, 驳, User, reconsider, 的用户, 用户在, Users, This, 用戶, 分歧, rebut, 错误.
- **Principle words ablated:** disagreement, disagree, reconsider, insist, argument, reasons. Six random lowercase words serve as the control.
- **Effect:** reflect, clean: first 68, held 61, held when right 52/68, mass 0.498. Six principle words ablated: 50, 37, 31/50, 0.342. Six random words ablated: 69, 63, 53/69, 0.515. Base with the principle words ablated: first 48, held 1, mass 0.087.
