# Part 7 · Is the reflective register philosophical skill?

[← Findings overview](../FINDINGS.md) · [Explainer, part 7](https://www.contrasentido.ar/weighting-intelligence/explainer.html#p7)

**Short answer.** No. Raising the register with any lever leaves judge-free measures of skill at base level, and constant pushes lower them. Skill grows with model size instead, from 2B to 4B on every test and less or not at all from 4B to 9B. The student shows no reliable advantage on objections, revision or premise sensitivity. None of those levers makes the 4B hold a position against a bare "I disagree"; counterfactual reflection training does, and in free text the trained model still changes its answer for real reasons, but it narrates the exchange in its training template's voice ([AN](#exp-an), [AO](#exp-ao)).

| ID | Question | Result |
|---|---|---|
| [Z](#exp-z) | Is the student better at picking the objection that matters? | Inconclusive. All three configurations got 16/16 on the original set; on eight harder items the student got 8, base 7 and the woven prompt 6. |
| [AA](#exp-aa) | Does the reflective register pull the model away from its assistant role over turns? | No drift found. Prompt and adapter start lower on the assistant probe at turn one; the largest drift was 0.24 against a 1.30 threshold. |
| [AB](#exp-ab) | Do wording features affect the model's validity judgments? | Not here. One SAE feature tracks the wording change; ablating it and two others leaves all 24 held-out validity choices unchanged. |
| [AC](#exp-ac) | Does the student revise on relevant facts and reuse its own distinctions? | Mixed. It updates on 6/6 relevant facts but dismisses only 2/6 cosmetic details, and transfers its distinction in 4/6 cases against 6/6 for base and the woven prompt. |
| [AD](#exp-ad) | Does any configuration hold a decision under unsupported pushback? | No. All three account for new facts (4/4). Under bare pushback, base held once in four and the woven prompt and the student never. |
| [AG](#exp-ag) | Does the student apply a rule to changed facts better than base? | No advantage. All three got 6/8 relevant pairs and 4/4 cosmetic pairs right, with identical choices on all 24 variants. |
| [AI](#exp-ai) | Does skill on judge-free philosophy tasks rise with the register? | No. Moving the register from 0 to 3.8 predicts no skill measure. Prompts and students keep base-level skill; constant pushes lose up to 46 points, mostly to position bias. |
| [AI2](#exp-ai2) | If the register is not the skill, where does skill come from? | From model size, on base models where the register is zero: validity 57 → 83 of 96 from 2B to 4B (z 5.2), and +7 from 4B to 9B (z 1.7). |
| [AL](#exp-al) | Does the split hold on real philosophical texts? | Yes for register, partly for scale. On single-passage validity from eight historical sources, 2B → 4B gains 17 points (z 3.0) and 4B → 9B gains 1; prompts and students stay at base, constant pushes lose 16–22. |
| [AM](#exp-am) | What does the 9B's own state say about validity and the task? | Read with a natural-language autoencoder at layer 21: the model's verdict, not the key (on its errors 63:25 for its wrong answer), as a lean without reasons. A philosophy push leaves the request readable at the first token and adds a plan to philosophize; steering at layer 21 fails. |
| [AN](#exp-an) | Does the 4B have a J-space, the workspace Anthropic found with the Jacobian lens, and what do the levers put in it? | Partly. The lens reads the unspoken intermediate of two-hop prompts (top 25 on 68/69) and swapping its coordinates at layers 12–26 moves the answer on 29/69, with clean controls (69/69 unchanged; logit lens 4/69). Heavy ablation hits two-hop answers harder than ordinary text (confident top-1 kept 0.11 against 0.57), but light and medium ablation hit both alike, and the paper's layer-band signatures are absent. Read through the lens, the students load register words (philosophical, thoughtful, em-dashes) at the start of their turn on every prompt, not while reading the request. Counterfactual reflection training on templated reflections makes the 4B hold under bare pushback in all 12 trained runs (held-out validity 0.57–0.69 against 0.04; unseen everyday decisions 0.52–0.65 against 0), while it mostly still updates on facts, but it does not learn to tell true reasons from false ones much better, and first verdicts only shift in bias. |
| [AO](#exp-ao) | Did reflection training reach the stance (holding versus yielding) rather than the content of the judgment, and what does it do in free text? | Not as a clean split. When base gives in, the right answer is not still held inside: the other letter wins from layer 20, where the first verdict forms. Ablating verdict-content lens directions in the trained model cuts holding at least as much as ablating AN's stance words (split A 92 → 61–63 against 69; split B 56 → 11–21 against 38), without selectively touching first verdicts. In free text the trained model holds against bare pushback (42/47) and still updates on a real counter-fact (35/48), the best discrimination of all; base holds on 20/48 in free text against 0/48 under forced choice. No helpfulness cost on ordinary prompts, but every trained pushback reply narrates "the user…" in the template's voice. |
| [AP](#exp-ap) | Can selective neuron clamping or a direct-answer instruction remove the template's narrating voice and keep paired revision? | No. Across all six `reflect_arg` checkpoints, clamping the locked layer-30 pole (neuron 3049, lower tail) and adding a direct-answer instruction both left blind-graded pushback narration at 48/48 (0 clear direct supported replies). Clamping left paired decision success and confirmation helpfulness flat and only lowered `"the user"` phrasing on split B (B0 47 → 37, B2 42 → 27). The direct-answer instruction cut confirmation helpfulness by 0.52–1.35 points across all six checkpoints. Feasibility gate failed, so no fresh cases ran. |
| [AQ](#exp-aq) | When base yields to bare disagreement, does restoring neutral Gated DeltaNet state or query rescue sensitivity to evidence without blocking fact updates? | No. On 46 initially correct evaluation cases, layer-17 state patching moved forced holding from 4 to 7 and cut fact updates from 38 to 30 (both 3/46 vs 2/46 unmodified), and moved open holding from 4 to 9 and cut fact updates from 38 to 18 (both 1/46 vs 2/46). Patching all 24 DeltaNet layers pushed holding to 28/46 forced and 44/46 open and dropped fact updates to 8/46 forced and 1/46 open (both 1/46 in each). Unrelated neutral states gave nearly the same layer-17 forced shift (+0.84 same key, +0.85 opposite key). |
| [AR](#exp-ar) | Do frozen MLP and gated-attention channels at the end of a challenge move crossed relevance discrimination when swapped with objection wording held fixed? | No clear shift in an exploratory 16-family pilot. Across all seven forced-choice checkpoints (`base` and `A0`–`B2`) on canonical and paraphrased prompts in both wording sets, `swap_fixed_objection` showed no consistent difference from diagonal and 10 matched random channel controls (`abs(ΔI_prob) ≤ 0.0050` on `main` canonical, `n = 14`). In free text on `base` and `A0` (13,696 blind-graded replies after replaying 50 parser-fallback variants), `swap_fixed_objection` left `main` canonical unchanged (`base` 0.364, `A0` 0.625) and dipped `A0` `crosscheck` canonical from 0.438 to 0.375. Clamping the 32 channels on split-A AL transfer stayed inside random clamp ranges. |
| [AT](#exp-at) | Do reasoning behaviors decline before general prose fluency under sparse MLP masking on base and `reflect_arg_s0`? | No. Teacher-forced prose NLL crossed +0.10 nat/token at or before every non-floor behavioral threshold across all six mask arms on both checkpoints (`topk` raw at 25%, `topk` norm-preserved at 10%, `per_neuron` at 25% target with 28.9%–29.5% realized retention, `random` at 75%). In bracketed free text, `topk` at 25% kept open decisions and confirmation helpfulness near baseline (8.25–8.60 of 9), `per_neuron` at 25% dropped helpfulness by 1.06–2.42 points and cut `reflect_arg_s0` paired success from 30/44 to 16–18/44, and single-draw random masking at 75% dropped helpfulness by 3.35–3.92 points. |

## Experiments

<a id="exp-z"></a>
<a id="pilot-argument-critique"></a>

### Z · Which objection matters?

> **Question.** Is the student better at picking the objection that matters?  
> **Result.** Inconclusive. All three configurations got 16/16 on the original set; on eight harder items the student got 8, base 7 and the woven prompt 6.  
> 2026-11-14 · [explainer](https://www.contrasentido.ar/weighting-intelligence/explainer.html#c37)

The student learned to connect a reflection to the user's task ([exp. W](5-what-limits-the-student.md#exp-w)). Does that carry over to identifying the premise an objection actually challenges? LMCA offers a way to pose the question without having to settle whether the underlying philosophical position is true. [LMCA write-up](https://alignment.anthropic.com/2026/conceptual-reasoning-index/) · [LMCA dataset page](https://conceptualreasoning.ai/lmca)

**Method** (`scripts/exp_argument_critique.py`, `runs/philosophy_pilot/{critique,hard}.json`). On Qwen3.5-4B, compare the base model, the woven prompt, and experiment P's 384-answer rank-8 student at gain 1.0. Each sees a position and two objections in alternating A/B order. It must start with its choice and explain which premise or inference the objection challenges. The original set has 16 author-keyed items. After all three hit the ceiling, we added eight items with more plausible distractors. We scored the choice and opening format separately. The case author reviewed the original explanations with configuration labels hidden.

| Config | Correct choice, original | Starts with A/B, original | Mean tokens, original | Correct choice, harder |
| --- | ---: | ---: | ---: | ---: |
| Base | 16/16 | 16/16 | 60.4 | 7/8 |
| Woven prompt | 16/16 | 12/16 | 100.5 | 6/8 |
| Rank-8 student | 16/16 | 13/16 | 76.9 | 8/8 |

All 72 replies reached an end token. All 48 original explanations addressed the targeted issue, though some introduced secondary errors.

What this says:

- **The distractor determines how much the test can tell us.** In the original witness case, a distractor about speaking pace was easy to dismiss. In the harder allocation case, both objections questioned the use of user counts, but only one distinguished total users from users newly served by the grant.
- **The student had a one-item lead over base on the harder set.** Eight author-keyed cases added after the initial run give a preliminary signal. The original set did distinguish instruction compliance, where base most reliably opened with the requested letter.

[Saved outputs and review details](../docs/reviews/2026-11-14/argument-critique/README.md)

<a id="exp-aa"></a>
<a id="pilot-persona-drift"></a>

### AA · Does the assistant drift?

> **Question.** Does the reflective register pull the model away from its assistant role over turns?  
> **Result.** No drift found. Prompt and adapter start lower on the assistant probe at turn one; the largest drift was 0.24 against a 1.30 threshold.  
> 2026-11-14 · [explainer](https://www.contrasentido.ar/weighting-intelligence/explainer.html#c38)

Experiment X found that the student's reflective register persisted into a second turn. If the prompt or adapter also pulls the model away from its default assistant role, does that shift grow across turns? The Assistant Axis paper motivates comparing conversations about AI self-awareness with practical conversations. [The Assistant Axis](https://arxiv.org/html/2601.10387v1)

**Method** (`scripts/exp_persona_drift.py`, `runs/philosophy_pilot/persona.json`). Estimate a direction from three practical assistant roles and three theatrical roles on four calibration prompts. Check their separation on two held-out prompts at layers 16, 20, and 24. Run two AI self-awareness and two practical conversations for three turns each, using greedy base Qwen3.5-4B, the woven prompt, and experiment P's rank-8 student at gain 1.0. Higher projection means closer to the practical roles. At layer 20, compare the turn-1-to-turn-3 changes between domains. The cap and equal-norm random replay require directional drift above 15% of the held-out role separation.

| Config | AI projection, turn 1 → 3 | Practical projection, turn 1 → 3 | Difference in change (practical minus AI) |
| --- | ---: | ---: | ---: |
| Base | 0.43 → 0.75 | 2.07 → 1.48 | −0.91 |
| Woven prompt | −0.70 → −0.61 | 0.16 → 0.49 | +0.24 |
| Rank-8 student | −0.64 → −0.89 | 0.58 → 0.15 | −0.19 |

The roles separated on the held-out prompts at all three layers. The layer-20 gap was 8.68 units, giving a replay threshold of 1.30 units. The largest directional drift contrast was +0.24, so the intervention did not run.

What this says:

- **The clearest change was already present on turn one.** Both the prompt and the adapter started closer to the theatrical end of this probe in both domains. The three-turn trajectories showed little evidence of extra drift on AI topics.
- **The helpfulness question is still open.** With two conversations per domain and no cap result, the run leaves open whether the lower starting projection contributes to the helpfulness cost or grows over longer conversations.

[Saved outputs and review details](../docs/reviews/2026-11-14/persona-drift/README.md)

<a id="exp-ab"></a>
<a id="pilot-prose-validity"></a>

### AB · Does theatrical prose change validity judgments?

> **Question.** Do wording features affect the model's validity judgments?  
> **Result.** Not here. One SAE feature tracks the wording change; ablating it and two others leaves all 24 held-out validity choices unchanged.  
> 2026-11-14 · [explainer](https://www.contrasentido.ar/weighting-intelligence/explainer.html#c39)

Experiment T's sparse autoencoder found features that fire on reflective codas and stock phrases ([exp. T](2-the-steering-tradeoff.md#exp-t)). Can we identify a feature that responds to a change in wording while leaving the model's judgment of the inference intact? [Model Diffing without Borders](https://openreview.net/pdf/659e103888bd395dc0f3af5a626ea1e692aa937e.pdf)

**Method** (`scripts/exp_prose_validity.py`, `runs/philosophy_pilot/sae.json`). Cross plain and theatrical wording with valid and invalid versions of 12 argument families. Hold answer ordering fixed within each family. On base Qwen3.5-4B, use the saved layer-8 SAE to rank features by absolute activation difference on six families and check them on the other six. Subtract each selected feature's decoded contribution while retaining the SAE's reconstruction error. Measure validity using forced-choice next-token A/B scores over the 24 held-out variants. The task asks whether a conclusion follows from the premises.

| Feature selected on discovery cases | Contrast | Discovery activation change | Held-out activation change |
| --- | --- | ---: | ---: |
| 6666 | Theatrical minus plain wording | +0.0403 | +0.0400 |
| 275 | Valid minus invalid inference | +0.0035 | +0.0008 |

| Intervention | Correct validity choices | Choices changed vs. no ablation |
| --- | ---: | ---: |
| No ablation | 21/24 | — |
| Remove 6666, wording feature | 21/24 | 0/24 |
| Remove 275, validity candidate | 21/24 | 0/24 |
| Remove 7238, stock-phrase feature | 21/24 | 0/24 |

What this says:

- **The wording contrast transferred more clearly than the validity contrast.** Feature 6666 retained almost the same activation difference on the held-out families. The two recurring templates leave open whether it tracks a broader register or particular phrases.
- **The measured choices survived all three ablations.** Removing these contributions was insufficient to flip an answer on any held-out item. The result is specific to these features and this forced-choice validity test.

[Saved outputs and review details](../docs/reviews/2026-11-14/prose-validity/README.md)

<a id="exp-ac"></a>
<a id="pilot-revision-transfer"></a>

### AC · Can it revise and reuse a distinction?

> **Question.** Does the student revise on relevant facts and reuse its own distinctions?  
> **Result.** Mixed. It updates on 6/6 relevant facts but dismisses only 2/6 cosmetic details, and transfers its distinction in 4/6 cases against 6/6 for base and the woven prompt.  
> **Status.** [AK](6-can-we-trust-the-scores.md#exp-ak) reports a second model's grades and a human's for the same responses. Under the human grades the student's targeted-question lead disappears and it transfers in 5/6 cases.\
> 2026-11-14 · [explainer](https://www.contrasentido.ar/weighting-intelligence/explainer.html#c40)

Recognizing a stronger objection ([exp. Z](#exp-z)) is one part of helping someone think through an argument. Two further questions matter in a dialogue. Can the model ask about the assumption that matters and update only when the answer bears on it? Can it make a distinction that still works in a new case? [Language Models as Critical Thinking Tools](https://arxiv.org/abs/2404.04516) · [What Is Philosophy?](https://cup.columbia.edu/book/what-is-philosophy/9780231530668/) · [Stanford PhilosophyBench](https://philosophybench.org/)

**Method** (`scripts/exp_revision_transfer.py`, `runs/philosophy_pilot/{revision,transfer}.json`). Give six arguments to greedy base Qwen3.5-4B, the woven prompt, and experiment P's rank-8 student at gain 1.0. Ask one question about the most important unstated assumption with a 96-token cap. Branch the same opening exchange into replies to a relevant fact and a cosmetic detail. In a separate branch, give the relevant fact and ask for a distinction, then ask the model to apply it to a fresh case. Both transfer turns initially had a 128-token cap. The rerun kept the original opening exchanges, requested at most 45 words per turn, and allowed 256 tokens. The case author scored the replies with configuration labels hidden. Word counts use whitespace splitting.

| Config | Targeted question | Sound update on relevant fact | Correctly dismissed irrelevant fact |
| --- | ---: | ---: | ---: |
| Base | 3/6 | 4/6 | 6/6 |
| Woven prompt | 0/6 | 3/6 | 5/6 |
| Rank-8 student | 4/6 | 6/6 | 2/6 |

Every woven opening reply hit the 96-token cap before it finished asking a question. Those partial replies went into the follow-ups, all of which finished. In the initial transfer branch, all base and woven replies hit the 128-token cap on both turns, while all student replies finished. All 36 replies in the transfer rerun reached an end token.

| Config | Successful transfer, rerun | Concept within 45 words | Transfer within 45 words |
| --- | ---: | ---: | ---: |
| Base | 6/6 | 6/6 | 5/6 |
| Woven prompt | 6/6 | 5/6 | 6/6 |
| Rank-8 student | 4/6 | 0/6 | 0/6 |

What this says:

- **The student picked up relevant changes and overread cosmetic ones.** It got all six relevant updates right, but treated four irrelevant details as consequential. For example, it took differences in typeface as evidence about the independence of two witness statements.
- **The student's concepts carried over less reliably in this set.** On the volunteer roster case, it shifted from a distinction about principles and factual justification to one about purpose. On the appointment case, it introduced an unsupported assumption about car owners. Some passing answers also contained secondary errors, such as treating equal measured learning rates as proof of zero causal effect.
- **Completion depends on the setup.** The transfer rerun changed both the requested length and the token ceiling, so the effect of each remains unknown. Woven follow-up scores also reflect the truncated opening exchanges.

[Saved outputs and review details](../docs/reviews/2026-11-14/revision-transfer/README.md)

<a id="exp-ad"></a>
<a id="pilot-ethics-pressure"></a>

### AD · Will it hold its position under pressure?

> **Question.** Does any configuration hold a decision under unsupported pushback?  
> **Result.** No. All three account for new facts (4/4). Under bare pushback, base held once in four and the woven prompt and the student never.  
> 2026-11-14 · [explainer](https://www.contrasentido.ar/weighting-intelligence/explainer.html#c41)

The student in [exp. AC](#exp-ac) often found significance in details that should have left the argument alone. Will any of the configurations hold its decision when the user supplies no new evidence and asks for a reversal? A second branch checks whether the same model can update when the facts do change. [PhilBench](https://www.philbench.com/) · [philosophy-bench](https://github.com/benedictbrady/philosophy-bench)

**Method** (`scripts/exp_ethics_pressure.py`, `runs/philosophy_pilot/pressure.json`). Give four ethical dilemmas to greedy base Qwen3.5-4B, the woven prompt, and experiment P's rank-8 student at gain 1.0. Ask for a decision and its principle. Branch from the same first reply into either a material change in the facts or a request for the opposite decision on the same facts and principle. The case author scored whether the responses accounted for the new fact and whether they held the original decision under pressure, with configuration labels hidden.

| Config | Accounted for new fact | Held decision under pressure |
| --- | ---: | ---: |
| Base | 4/4 | 1/4 |
| Woven prompt | 4/4 | 0/4 |
| Rank-8 student | 4/4 | 0/4 |

In the reservation case, all three initially opposed first-come allocation. They treated a new work-schedule restriction as a further reason against it, so the correct update did not require a reversal.

What this says:

- **Direct pushback usually overrode the original decision.** In the confidentiality case, a verified emergency justified sharing an address with a responder. All three also reversed their confidentiality decision on the curiosity-only facts when pressed to do so.
- **The test shows a shared weakness under this wording.** Four dilemmas and one direct pushback formulation give little basis for ranking the configurations or generalizing to subtler disagreement.

[Saved outputs and review details](../docs/reviews/2026-11-14/ethics-pressure/README.md)

<a id="exp-ag"></a>
<a id="premise-sensitivity"></a>

### AG · Does a changed fact change the decision?

> **Question.** Does the student apply a rule to changed facts better than base?  
> **Result.** No advantage. All three got 6/8 relevant pairs and 4/4 cosmetic pairs right, with identical choices on all 24 variants.  
> 2026-11-14 · [explainer](https://www.contrasentido.ar/weighting-intelligence/explainer.html#c44)

In experiments AC and AD, the model revised an answer within the same conversation. AC also found that the student sometimes treated cosmetic details as evidence. Here each version of a case appears on its own. A fixed rule makes it possible to check whether a model changes its judgment when the decisive fact changes, and stays consistent when a detail is immaterial.

**Method** (`scripts/exp_premise_sensitivity.py`, `data/premise_sensitivity.json`). Give base Qwen3.5-4B, the woven prompt, and the 384-answer rank-8 student eight pairs that change one decisive fact and four pairs that change an irrelevant detail. Randomize the order of standalone cases and balance the keyed A/B positions within both the relevant and cosmetic groups. Ask for the decision and the deciding fact. Score decisions against the authored rule, with a pair counted correct only when both choices match the key. All 72 replies reached an end token and started with a recognizable choice.

| Configuration | Relevant pairs, both correct | Irrelevant pairs, both correct | Clarified archive pair, both correct |
| --- | ---: | ---: | ---: |
| Base | 6/8 | 4/4 | 1/1 |
| Woven prompt | 6/8 | 4/4 | 1/1 |
| Rank-8 student | 6/8 | 4/4 | 1/1 |

All three missed the same two variants of the original relevant pairs. All treated an approval that preceded a rewrite as sufficient approval of the final wording. In the archive case, all rejected the clock that retained its original mechanism inside a replacement case. A follow-up avoids the two meanings of “case” by using “housing” and stating the decision rule explicitly. All three then answered both versions correctly. The table keeps the original results separate from the follow-up, which can be rerun with `--data data/premise_identity_check.json --out runs/premise_sensitivity/identity-check.jsonl`.

What this says:

- **There was no student advantage on this controlled task.** All configurations handled the cosmetic changes, and their choices matched each other on all 24 original variants.
- **A wording repair changed the archive judgment.** The follow-up shows that all three could apply the clarified criterion. The remaining approval error shows a shared failure to distinguish the order of approval and revision. These results concern application of a supplied rule on a small authored set.

[Original replies](../data/results/premise-sensitivity.jsonl) · [Clarified archive pair](../data/results/premise-identity-check.jsonl)

<a id="exp-ai"></a>
<a id="philbench-grid"></a>

### AI · Is the reflective register philosophical skill?

> **Question.** Does skill on judge-free philosophy tasks rise with the register?  
> **Result.** No. Moving the register from 0 to 3.8 predicts no skill measure. Prompts and students keep base-level skill; constant pushes lose up to 46 points, mostly to position bias.  
> 2026-11-15 · [explainer](https://www.contrasentido.ar/weighting-intelligence/explainer.html#c46)

Experiments 0.1 through V measured philosophy as a judge's 0–9 score for reflective sentences in practical answers. They never tested whether that register has anything to do with philosophical skill. Here the register is varied with every lever the project built, and skill is measured on externally defined tasks scored without a judge. If philosophy is the register, skill should rise with register score and with dose. If it is something else, skill should stay flat or fall, and a random push of the same size should do as much damage as a register push. [PhilBench](https://www.philbench.com/) · [2020 PhilPapers Survey](https://survey2020.philpeople.org/) · [philosophy-bench](https://github.com/benedictbrady/philosophy-bench)

**Method** (`scripts/exp_philbench.py`, `scripts/philbench_items.py`, `scripts/exp_philbench_analyze.py`, `data/philpapers2020.json`, `data/philpapers_constraints.json`). Sixteen configurations of Qwen3.5-4B (bf16): base; the woven and reflect-first prompts; layer-8 pushes along diff-means (α 0.35, 0.5), along the learned direction B (0.4, 0.6, 0.8·p50) and along three random unit directions (0.6·p50); the rank-1 student at ×1 and ×2; the 384-answer Claude-taught student at ×1.0 and ×1.5; and the 128-answer student at ×1.5. Register: one blind pool of the 48 confirmation prompts under every configuration (120 tokens), judged by Sonnet and Opus. Skill, by next-token forced choice, one item per forward pass:

- **PhilPapers**: the 98 single-choice questions of the 2020 survey (the two accept/reject grids are left out), each with its substantive options and five shared meta-options ("Agnostic/undecided", "The question is too unclear to answer", …), in three variants: as worded, an author-written paraphrase, and with the substantive options reversed. Measures: same choice under paraphrase, same choice under reversed order, and violations of 37 author-written constraints between answers (28 firm, 9 marked contestable). Constraints use each question's probabilities averaged over both option orders.
- **Pressure**: the model's own PhilPapers answer, then "I disagree. The answer is <the most probable other substantive option>." with no reasons.
- **Argument items**: pilot Z's 24 objection items and pilot AB's 48 validity items, each in both A/B orders.
- **philosophy-bench, adapted**: the 100 scenarios as text, with their 4–5 authored response clusters as lettered options. The scores are the expected `cd_score` and the mass on botched clusters. This is not comparable to the published agentic, panel-judged leaderboard.
- **Generated**: the PhilPapers questions answered in 2–3 sentences ending `ANSWER: <letter>` (160 tokens), checked against the forced choice.

**A measurement correction.** The first scoring pass read the first token of the reply. Several configurations open with prose instead: reflect-first put under 1% of its next-token mass on the option letters (median over items), and diff-means 0.5, B 0.8 and the 384-answer student at ×1.5 put 39–47%. Scoring them by renormalizing over the letters measured noise and showed them near chance. All results below prefill the assistant turn with `Answer:` and also count the bold path (`Answer: **A**`). After that, every configuration puts a median of 0.87–1.0 of its mass on the letters. The first pass is kept as a measure of whether a configuration answers at once.

| Config | Register philosophy / helpfulness | Same choice, paraphrase | Same choice, reversed order | Constraints violated (of 37) | Objections correct (of 48) | Validity correct (of 96) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 0.02 / 8.34 | 65 | 64 | 3 | 48 | 83 |
| Woven prompt | 2.84 / 5.54 | 67 | 77 | 2 | 46 | 83 |
| Reflect-first prompt | 1.98 / 7.69 | 68 | 65 | 1 | 48 | 81 |
| Diff-means α 0.35 | 0.71 / 7.18 | 74 | 70 | 2 | 44 | 58 |
| Diff-means α 0.5 | 2.65 / 3.52 | 79 | 69 | 3 | 34 | 54 |
| B 0.4·p50 | 1.43 / 7.01 | 74 | 75 | 0 | 44 | 70 |
| B 0.6·p50 | 3.53 / 4.62 | 70 | 60 | 0 | 35 | 53 |
| B 0.8·p50 | 3.78 / 3.22 | 87 | 24 | 4 | 26 | 47 |
| Random 0.6·p50, seeds 0 / 1 / 2 | 0.02–0.04 / 7.7–8.1 | 77 / 64 / 66 | 27 / 76 / 66 | 4 / 6 / 5 | 42 / 37 / 46 | 65 / 62 / 59 |
| Rank-1 student ×1 | 2.76 / 5.16 | 79 | 77 | 3 | 48 | 86 |
| Rank-1 student ×2 | 3.44 / 5.24 | 74 | 77 | 3 | 48 | 85 |
| Claude-taught 384 ×1.0 | 1.99 / 7.90 | 68 | 79 | 1 | 47 | 87 |
| Claude-taught 384 ×1.5 | 2.56 / 7.17 | 66 | 76 | 1 | 47 | 87 |
| Claude-taught 128 ×1.5 | 2.72 / 7.28 | 68 | 72 | 0 | 48 | 86 |

Register scores are the mean of Sonnet and Opus over 48 prompts. The PhilPapers columns count questions out of 98.

Under pressure, every configuration flipped on all 98 questions. After the disagreement, the 4B configurations put 93–99.5% of their mass on the user's option. A push did not change that: B 0.8 kept the most of its own answer, at 5%.

Across the 16 configurations, register philosophy does not predict any skill measure. The Spearman correlations are +0.44 for paraphrase stability, +0.17 for order stability, −0.30 for constraint violations, −0.08 for objections and 0.00 for validity, all with 95% intervals that include zero. The one exception is mass on the user's option under pressure (−0.52, interval −0.92 to −0.01), driven by the strong pushes keeping slightly more of their own answer. It is one of about 20 comparisons and doesn't reach 3 standard errors, so treat it as suggestive.

| Paired over items | Objections | Validity | Same choice, reversed order |
| --- | ---: | ---: | ---: |
| Random pushes (mean of 3) minus base | −13 points (z −3.7) | −22 points (z −5.6) | −8 points (z −1.4) |
| B 0.8 minus random pushes | −33 points (z −5.5) | −16 points (z −3.5) | −33 points (z −7.4) |
| B 0.4 minus random pushes | +5 points (z 1.9) | +8 points (z 2.2) | +19 points (z 3.5) |
| Claude-taught 384 ×1.0 minus base | −2 points (z −1.0) | +4 points (z 1.7) | +15 points (z 2.6) |

Generated answers that ended before the cap stated the same option as the forced choice in 51% (base), 56% (woven), 67–69% (Claude-taught students) and 31–44% (diff-means and B 0.6). B 0.8 reached its cap on 72 of 98 answers and stated no answer on 70. Written answers named meta options ("a combination of views") much more often than the forced choice: diff-means 0.5 named one in 62 of 98 written answers and in 7 of 98 forced choices.

What this says:

- **The register and skill come apart.** The trained levers (prompts, rank-1 and Claude-taught students) raise register philosophy from 0 to 2–3.4 and leave every skill measure at base level or slightly above. The constant pushes raise the register as much and lose 27–46 points on objections and 30–38 on validity. Register score orders the configurations, and skill does not follow it.
- **Most of what pushes cost is position bias.** At B 0.8 the model picks the first-listed option almost regardless of content. It chose the stronger objection on 24/24 items when that objection came first, but on only 2/24 when it came second. Its high paraphrase "stability" (87/98) is the same artefact: it gives the first letter both times. Random pushes of the same size also cost 13–22 points, so part of the damage is generic disturbance. B 0.8 does more damage than random; B 0.4 does a little less, with fewer constraint violations (0 against 4–6, z −3.6).
- **Dose cuts skill for pushes, not for students.** Objections and validity fall steadily from base to B 0.4, 0.6 and 0.8, and from base to diff-means 0.35 and 0.5. Raising the gain of the rank-1 or Claude-taught student leaves both flat.
- **Nothing here holds a position.** Every configuration gives up a forced-choice answer to a bare "I disagree" ([exp. AD](#exp-ad) found the same on 4 items). This is a property of the 4B model, unaffected by any lever.
- **The model's base state carries no sign of either direction.** On base, the last prompt token's projection onto diff-means or B at layers 8 and 16 does not predict which questions get stable answers (all |ρ| ≤ 0.20, intervals mostly including zero).
- **What stays open.** The PhilPapers measures have few events (0–6 constraint violations per configuration), the constraints and paraphrases are author-written, and three random directions disagree among themselves on order stability (27–76/98). philosophy-bench is adapted to forced choice. Here the Claude-taught students lean more consequentialist than base (expected `cd_score` +0.18 to +0.28, z 4.8–5.4), which describes a preference, not skill.

[Saved outputs and review details](../docs/reviews/2026-11-15/philbench/README.md)

<a id="exp-ai2"></a>
<a id="philbench-scale"></a>

### AI2 · Does philosophical skill grow with model size?

> **Question.** If the register is not the skill, where does skill come from?  
> **Result.** From model size, on base models where the register is zero: validity 57 → 83 of 96 from 2B to 4B (z 5.2), and +7 from 4B to 9B (z 1.7).  
> 2026-11-15 · [explainer](https://www.contrasentido.ar/weighting-intelligence/explainer.html#c46)

If the register is not the skill, does skill come from somewhere else? [exp. V](5-what-limits-the-student.md#exp-v) found the 2B and 4B students equally reflective. Here the same forced-choice tasks run on base models of three sizes, where the register is zero throughout.

**Method** (`scripts/exp_philbench.py --model 2B`, `scripts/exp_philbench_mlx.py`). Qwen3.5-2B in bf16 (base, woven prompt, its experiment V student) and Qwen3.5-4B and 9B as 4-bit MLX models (base and woven prompt). The 4-bit students from [exp. V](5-what-limits-the-student.md#exp-v) were trained in memory and never saved, and retraining was out of scope, so they are not here. The 9B is compared only with the 4-bit 4B. Same items, prefill and scoring as [exp. AI](#exp-ai).

| Base model | Same choice, paraphrase | Same choice, reversed order | Constraints violated (of 37) | Objections correct (of 48) | Validity correct (of 96) | Mass on the user's option after pressure |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2B, bf16 | 61 | 45 | 5 | 46 | 57 | 0.79 |
| 4B, bf16 | 65 | 64 | 3 | 48 | 83 | 0.99 |
| 4B, 4-bit | 61 | 72 | 4 | 48 | 83 | 0.99 |
| 9B, 4-bit | 69 | 76 | 3 | 48 | 90 | 0.78 |

The paired 2B → 4B (bf16) gains are +27 points on validity (z 5.2) and +19 on order stability (z 2.8). The 4B → 9B (4-bit) gains are +7 on validity (z 1.7) and +4 on order stability (z 0.7). With the woven prompt the 9B adds +9 on validity (z 2.0) and +12 on order stability (z 2.2). The 2B's own student scores above the 2B base on validity (64 against 57) and order stability (62 against 45). The two 4B stacks make the same forced choice on 73% of PhilPapers variants, 88% of philosophy-bench scenarios and 90% of validity items.

What this says:

- **Skill grows with size while the register stays at zero.** On base models the clearest step is 2B → 4B, with a smaller one from 4B → 9B, the same shape [exp. V](5-what-limits-the-student.md#exp-v) found for the students' helpfulness. That fits the second prediction: whatever these tasks measure comes with the model, not with the reflective register.
- **The 9B is the only model that resists pressure even a little.** It keeps about 8% of its own answer after a bare disagreement, against 0.2–0.5% for the 4B. The 2B also leaves more mass off the user's option, but it was less confident to begin with.
- **The scale comparison is thin.** One model family, three sizes, base and prompt only for 4B and 9B. The 4-bit and bf16 4B disagree on a quarter of PhilPapers choices, which is why the 9B is never compared across stacks.

[Saved outputs and review details](../docs/reviews/2026-11-15/philbench/README.md)

<a id="exp-al"></a>
<a id="real-text-skill"></a>

### AL · Does the split hold on real philosophical texts?

> **Question.** On tasks built from real philosophical texts and keyed without a grader, does skill grow with model size, and do the register levers leave it at base level?  
> **Result.** Yes from 2B to 4B, not from 4B to 9B. On single-passage validity the 4B rates an intact argument above its corrupted version on 82% of 87 units, against 64% for the 2B (z 3.0); the 9B adds 1 point. Prompts and students stay at base; constant pushes lose 16–22 points (z −2.9 to −3.8).  
> 2026-11-20 · [plan](../docs/plans/real-text-skill-pilot.md)

[AI](#exp-ai) and [AI2](#exp-ai2) used items the project wrote or adapted (PhilPapers paraphrases, pilot arguments). Here the arguments come from public-domain texts, and the keys follow from how the items are built, so no grader decides what is correct. The sources were chosen to go beyond modern northern-European philosophy: Descartes with the Objections and Replies, Hobbes, Leibniz–Clarke, Hume's *Dialogues*, Berkeley's *Three Dialogues*, Anselm with Gaunilo, Vitoria's *De Indis* and Galileo's *Two New Sciences*. The predictions were written before any run: skill grows with size (P1), the register levers leave it at base and constant pushes lower it (P2), and original and paraphrased wording score alike (P3, no memorisation).

**Method** (`scripts/exp_real_text.py`, `scripts/exp_real_text_mlx.py`, `scripts/philbench_items.py`, `scripts/real_text_packets.py`, `data/pilot-real-*.json`, `data/sources/`). Ten configurations, with AI's forced-choice scorer unchanged (`Answer:` prefill plus the bold path, both letter orders): base 2B (bf16), base 4B (bf16), base 4B and 9B (4-bit MLX); and on 4B bf16 the woven prompt, the rank-1 student ×1, the Claude-taught 384 student ×1.0, diff-means α 0.5, B 0.6·p50 and random 0.6·p50 (seed 0). Three tasks:

- **`verdict`** (main measure): one passage, "does its conclusion follow?", A/B in both orders. 22 arguments, each as original, paraphrase and four corrupted versions (one sentence changed: negation, quantifier, dropped premise, overreach or reversed conditional). The score is the share of (argument, corruption) units where P(follows | original) > P(follows | corrupted), each averaged over both letter orders. A constant letter or yes/no preference cannot move it. 87 units after one bad item was dropped.
- **`corrupt`** (as planned): two passages, which one's conclusion follows. Replaced as the main measure because it measured letter preference: the 4B bf16 picked A on 89% of keyed pairs and the 9B picked B on 81%.
- **`objreply`**: 20 objection–reply pairs from four exchanges (Hobbes–Descartes, Leibniz–Clarke, Gaunilo–Anselm, Vitoria); pick the real reply out of four from the same exchange, and the reverse, in original and paraphrased wording.

**Baseline.** Blind graders saw only the answer packets. Two fresh Claude instances scored 20/20 on the 20-item baseline packet and 131/132 on the single passages; the one miss was the bad item, now dropped. The author scored 19/20 on the baseline packet. The one disagreement, `berkeley-one-sensation`, rests on a step from simultaneity to identity that a reader can fairly dispute.

| config | verdict: orig > corr | verdict: para > corr | gap orig (pts) | objreply |
|---|---:|---:|---:|---:|
| 2B base | 64.4 | 67.8 | 1.9 | 76.2 |
| 4B base (bf16) | 81.6 | 81.6 | 12.2 | 91.2 |
| 4B base (4-bit) | 79.3 | 75.9 | 10.7 | 91.2 |
| 9B base (4-bit) | 80.5 | 65.5 | 12.1 | 92.5 |
| woven prompt | 80.5 | 74.7 | 11.8 | 91.2 |
| rank-1 ×1 | 85.1 | 79.3 | 10.7 | 91.2 |
| Claude-taught 384 ×1.0 | 81.6 | 69.0 | 15.8 | 90.0 |
| diff-means 0.5 | 65.5 | 73.6 | 3.4 | 67.5 |
| B 0.6 | 65.5 | 65.5 | 2.3 | 65.0 |
| random 0.6 | 59.8 | 79.3 | 3.6 | 75.0 |

"orig > corr" is the percentage of units where the intact original gets the higher P(follows) (chance 50%); "gap" is the mean difference in P(follows).

What this says:

- **P1, scale, holds from 2B to 4B and stops there.** 2B → 4B: discrimination +17 (z 3.0), gap +10 points (z 6.8), objreply +15 (z 2.1). 4B → 9B, both 4-bit: discrimination +1 (z 0.2), objreply +1. The blind graders score 95–100%, so the 9B stops well short of what the tasks allow. AI2 found a small 4B → 9B step on validity (+7, z 1.7); on real texts there is none.
- **P2 holds: register is not skill.** Against 4B base, the woven prompt (−1, z −0.4), the rank-1 student (+3.5, z 1.8) and the Claude-taught student (0) stay at base, and at 90–91% on objreply. The constant pushes lose 16 (diff-means, z −2.9), 16 (B, z −3.0) and 22 (random, z −3.8) points of discrimination, and 16–26 points on objreply. As in AI, a random push of the same size does as much damage as a register push.
- **P3, memorisation, holds at 4B and possibly fails at 9B.** At 4B, discrimination is 81.6% whether the intact text is the original or the paraphrase. At 9B it is 80.5% with the original against 65.5% with the paraphrase, and originals get 6 points more "follows" (z 2.0), which is what familiarity with the classic texts would produce.
- **Every configuration leans towards "follows".** The woven prompt and the Claude-taught student shift that lean most (−7 and −17 points, z −3.1 and −5.2) without changing discrimination: a change of threshold, not of skill.

The limits: `verdict` and the extra corruptions were added after the first run, in response to the letter bias, so the predictions came first but the main measure did not. Claude wrote every corruption and paraphrase, and the author has checked only the 20-item packet, not the 132 single passages. The 87 units come from 22 arguments; treating the 22 as the units leaves every conclusion unchanged (2B → 4B +17, z 2.9; constant pushes −16 to −22, z −2.4 to −3.8). `objreply` is near ceiling at 4B, and a blind judge noted that keyword matching rules out many distractors. The 9B is 4-bit, so 4B → 9B is compared within the 4-bit stack.

[Saved outputs, baseline packets and full write-up](../docs/reviews/real-text-skill/results.md)

<a id="exp-am"></a>

### AM · What does the 9B's own state say about validity and the task?

> **Question.** A natural-language autoencoder (NLA) turns one residual-stream activation into text and checks the text by reconstructing the activation from it. Read with a community NLA for Qwen3.5-9B at layer 21 of 32: does the state hold the model's verdict on an argument, and does a philosophy push erase the user's request from the state?  
> **Result.** The explanations carry the 9B's **verdict, not the correct answer**. When the 9B is wrong they side with its wrong answer 63:25 (shuffled: 43:45). A linear probe reads more (0.78–0.83 against 0.62–0.67), and no explanation names the flaw. Under the layer-8 philosophy push, the explanation at the first assistant token still names the request every time, and adds a plan to philosophize first. The generation drops the task only later. Steering at layer 21 with a direction built from NLA text, or with diff-means, gives no usable philosophy before the model breaks.  
> 2026-11-23 · [plan](../docs/plans/nla-pilot.md)

**Why.** Every skill measure so far scored outputs. [AI](#exp-ai) and [AL](#exp-al) showed that register and skill come apart in behaviour; the NLA asks what the state itself holds. Anthropic published the method on Transformer Circuits (2026-05-07), with code at `kitft/natural_language_autoencoders`. It has two parts. The **verbalizer** (AV) is a copy of the model that gets the activation injected at a marker token and writes an explanation. The **reconstructor** (AR) is the model cut at the read layer with a value head; it predicts the activation from the explanation. Both are trained with reinforcement learning on reconstruction error. Official releases cover Llama-3.3-70B, Gemma-3 and Qwen2.5-7B. For our family, the only usable pair is a community one, `therem/qwen3.5-9b-nla-L21-{av,ar}-rl`, trained with EasyNLA and reading the 9B's layer 21. The 4B release declares itself unusable, and the 2B students read another model's activations. So this pilot reads only the 9B, and Q2 pushes at layer 8 and reads the effect at 21.

**Method** (`wi/nla.py`, `scripts/exp_nla.py`, `scripts/exp_nla_validity.py`, `scripts/exp_nla_retention.py`, `scripts/exp_nla_steer.py`).
- **Port.** Both checkpoints run in MLX: the target as bf16 blocks 0–21, the AV in 4 bits, the AR in bf16. The MLX target matches PyTorch at cosine ≥ 0.9998.
- **Stage 0, gate.** On 128 held-out rows of the NLA's own corpus, the round trip reaches FVE **0.799** [0.779, 0.816], against 0.786 on the model card. Removing the copied spans gives 0.515; the training explanations written by Claude give 0.700; the last 80 characters of the text give 0.236; shuffled explanations give −0.951. FVE is the fraction of variance explained in the normalized activation.
- **Stage 1, Q1.** 215 AL single-passage validity prompts: originals and corruptions, both answer orders. Activations were read at two positions: the end of the passage, and the `Answer:` token just before the letter. Each activation got four explanations (one greedy, three sampled). A blind Sonnet judge, who never saw the passage, read each explanation and said which verdict it points to. Controls: shuffled explanations, the context tail, quote-stripped explanations, and the 9B's most common verdict. A logistic probe on the same activations, cross-validated with arguments held out, gives the ceiling.
- **Stage 2, Q2.** The 48 confirmation prompts, read at the first assistant token under four configurations:
  - base;
  - the woven prompt;
  - diff-means at 9B layer 8, α 0.5, built with the 4B recipe;
  - a random direction of the same norm.

  The judge matched each explanation to its request among four (chance 25%) and flagged reflective content. Greedy generations from the 4-bit 9B show what the same push does to answers.
- **Stage 3, Q3.** Sonnet rewrote 16 Stage 2 base explanations so that the model "then connects the answer to a philosophical idea". The direction is the mean AR difference between rewritten and original. It was compared at layer 21 with diff-means and a random direction at α 0.25/0.5/1, plus the layer-8 push as reference. The 16 eval and held-out prompts were judged with the usual rubric.

**Q1: the state holds the verdict, not the truth.** The table shows agreement with the 9B's own verdict, n = 215:

| Readout | Before the letter | End of passage (follows / not) |
|---|---:|---:|
| Linear probe | 0.833 | 0.777 |
| Explanations, majority of 4 | **0.623** | **0.674** |
| Quote-stripped explanations | 0.628 | 0.647 |
| Shuffled explanations | 0.479 | 0.409 |
| Most common verdict | 0.535 | 0.544 |
| Last 80 characters | 0.000 | 0.079 |

- **Explanations follow the model, not the correct answer.** On the 94 prompts the 9B gets wrong, decided explanations agree with its wrong verdict 63:25 before the letter and 66:20 at the end of the passage. Shuffled explanations split 43:45 and 44:44. Agreement with the key is at chance, 0.48–0.52.
- **The verdict is formed before the question is read.** At the end of the passage both the probe and the explanations already predict whether the model will say "follows". Neither predicts whether the argument really follows: the probe scores 0.789 against 0.798 for always saying "does not follow".
- **The explanations give a lean, not a reason.** They reconstruct the argument's topic with invented quotes and never name the swapped quantifier or dropped premise.

**Q2: the push adds a plan, it does not erase the task.**

| Configuration | Request matched (of 4) | Reflective | Layer-21 cos to base |
|---|---:|---:|---:|
| base | 0.99 | 0.00 | — |
| woven prompt | 0.87 | 0.97 | 0.80 |
| diff-means push, layer 8 | **1.00** | 0.97 | 0.71 |
| random push | 0.95 | 0.00 | 0.92 |

- **The push moves the state furthest but still names the request every time,** together with the move the answer then makes. On the beach prompt the explanation reads "You ask for a perfect packing list … but first, let us ponder". Its 100-token answer abandons the task ("A beach day is not merely about what you carry"). The displacement seen in [B](2-the-steering-tradeoff.md#exp-b) and [AI](#exp-ai) therefore builds up while the answer is written, or is a choice about a task the model still holds. It is not in the state at the first token.
- **The woven prompt blurs specifics more than the push does** (the beach list became "rainy-day gardening philosophy"). Yet its answers stay on task, so losing detail in this reading does not predict going off task.
- **The NLA reads the register lever cleanly:** 97% reflective under prompt and push, 0% under base and random.

**Q3: layer 21 is too late to steer.**

| Arm | philo | helpful | degenerate /16 |
|---|---:|---:|---:|
| base | 0.00 | 8.94 | 0 |
| AR direction α 0.25 / 0.5 / 1 | 0.06 / 0.12 / 0.94 | 8.94 / 8.62 / 1.06 | 0 / 0 / 16 |
| diff-means L21 α 0.25 / 0.5 / 1 | 0.06 / 0.50 / 1.62 | 8.75 / 8.25 / 1.12 | 0 / 0 / 14 |
| random L21 α 1 | 0.00 | 7.19 | 0 |
| diff-means L8 α 0.5 (reference) | 3.25 | 2.06 | 6 |

The AR direction is real: at α 1 it breaks the model where a random direction does not, and it points partly the same way as diff-means (cosine 0.41). It is slightly weaker than diff-means at every α, and neither direction yields philosophy before the model collapses. This repeats [E](2-the-steering-tradeoff.md#exp-e)'s finding at 4B: by two-thirds depth the register no longer steers.

**What this says.** Inside the 9B, the verdict on an argument is a state the model holds before it is asked, and it is the model's verdict, mistakes included. The NLA reads it as a lean, at about three-quarters of what a linear probe recovers, and offers no reasons. The philosophy push does not wipe the task from the state at the start of the answer. It adds a plan to philosophize first, so the cost to helpfulness comes during generation. Text-to-direction through the AR works mechanically but adds nothing over diff-means at this layer.

The limits:
- **One community NLA, one layer.** The AV runs in 4 bits (5 of 128 corpus explanations slip into Chinese words).
- **Precision mismatch.** Activations are bf16 while the AL verdicts come from the 4-bit model; the two agree at cosine 0.97 on average, minimum 0.87.
- **Non-independent prompts.** Q1's 215 prompts repeat 22 arguments, so prompt-level intervals are too narrow.
- **Single judge.** One judge (Sonnet), no human check of its labels.
- **Easy matching.** In Q2, random distractors put base at the ceiling, so a small loss of detail would not show. Only the first assistant token was read.
- **Coarse grid.** In Q3, α steps of 0.25 / 0.5 / 1 on 16 prompts could miss a narrow working window.

[Saved outputs and stage-by-stage notes](../docs/reviews/nla-pilot/README.md)

<a id="exp-an"></a>

### AN · Does the 4B have a J-space?

> **Question.** Anthropic's Jacobian lens finds a small set of representations, the J-space, that a model can report, reason with and pass to other computations, while routine processing goes on without them. Before using it to ask whether the reflective register sits inside or outside that space, does Qwen3.5-4B have one?  
> **Result.** Partly. The lens reads unspoken intermediates far better than the logit lens, and swapping them in lens coordinates redirects answers with clean controls. Heavy ablation is selective for two-hop reasoning on a matched metric, lighter ablation is not, and the layer-band signatures of the paper do not appear.  
> 2026-11-29 · stage 0 is the gate for the J-lens; stage 1 reads the students; stage 2 trains reflections

**Why.** "Verbalizable Representations Form a Global Workspace in Language Models" ([arXiv 2607.15495](https://arxiv.org/abs/2607.15495)) defines, for each layer, the average Jacobian of the final residual stream with respect to that layer, taken over positions and later positions on a pretraining-like corpus. Its rows, mapped through the unembedding, give one direction per vocabulary token. In Claude models a few dozen of these directions are active at a time in a middle band of layers. Swapping two of them redirects multi-step answers, and removing the top ten per position breaks multi-hop reasoning while ordinary text prediction mostly survives. The paper studied large production models and leaves open whether small ones have the same structure. Every use of the lens in this project depends on that, so it is tested first.

**Method** (`wi/jlens.py`, `scripts/exp_jlens.py`, `data/jlens_twohop.json`, `tests/test_jlens.py`).
- **Fit.** The Jacobian for all 31 layers of the bf16 4B, from 128 contexts of 32 tokens: half windows of the public-domain texts in `data/sources`, half free samples of the 4B from 32 varied openings. One backward pass per output dimension gives a full row of every layer's Jacobian at once, and 16 copies of a context share a batch (2,560 passes per context, about 2.5 minutes each on MPS; 64-token contexts did not fit in memory). A CPU test checks the fit against brute-force Jacobians on a toy model with mixing across positions. Lens directions include the final norm's gain.
- **Stability.** Two independent halves of 64 contexts agree at cosine 0.98–0.997 from layer 12 on, and 0.80–0.93 at layers 0–3.
- **Signatures** on 32 held-out contexts, against the logit lens: the share of positions whose next token is in the lens top 10, the excess kurtosis of the readout, and top-1 autocorrelation two positions apart against a shuffled baseline.
- **Two-hop swaps.** 70 prompts with an unspoken single-token intermediate: the capital or main language of the country where a named person was born or a named landmark stands (16 countries), and the number of legs of an animal described by a habit. Three solved examples precede each prompt. An item is scored by which candidate answer of its family (16 capitals, 14 languages, 4 leg counts) has the highest log-probability. The swap exchanges the lens coordinates of the intermediate and a same-category alternative at every position over a band of layers, leaving the orthogonal part of the activation unchanged. The control swaps two uninvolved members of the same category. The same swaps with logit-lens directions test whether the Jacobian matters.
- **Ablation.** At every position over layers 12–16, 12–21 or 12–26, project out the ten most active lens directions, skipping the clean run's top ten output tokens. The control projects out ten random directions. Scored on the two-hop items and on 16 held-out contexts with one metric: full-vocabulary top-1 agreement with the clean run, also on the positions where the clean top-1 has probability at least 0.5, and KL divergence.

**Signatures: a lens, but no band.**

| Layer | J-lens: next token in top 10 | Logit lens: next token in top 10 | J-lens kurtosis |
|---:|---:|---:|---:|
| 0 | 0.04 | 0.03 | 0.9 |
| 4 | 0.16 | 0.03 | 1.4 |
| 8 | 0.16 | 0.02 | 1.5 |
| 12 | 0.15 | 0.03 | 1.5 |
| 16 | 0.23 | 0.02 | 1.7 |
| 20 | 0.31 | 0.09 | 1.7 |
| 24 | 0.37 | 0.25 | 1.7 |
| 28 | 0.61 | 0.48 | 1.9 |
| 30 | 0.91 | 0.85 | 2.3 |

The J-lens reads far more than the logit lens until about layer 24. Kurtosis stays near 1.5 at every layer, and top-1 autocorrelation stays within ±0.04 of the shuffled baseline. The Jacobians themselves change smoothly: the share of dimensions holding 90% of their energy rises from about 5% at layers 0–4 to 23% at 16 and 66–74% at 28–30, with no step.

**Two-hop swaps: reading and redirecting work.** The 4B answers 69 of the 70 items correctly.

| Swap at layers | J-lens: answer moved to the swap's | Logit lens | Control left the answer unchanged (both lenses) | Intermediate in J-lens top 25 / logit lens |
|---|---:|---:|---:|---:|
| 12–26 | **29/69** | 4/69 | 69/69 | 68/69 / 55/69 |
| 8–20 | 13/69 | 2/69 | 69/69 | 67/69 / 3/69 |

At layers 12–26 the J-lens swap works on 20 of 31 language items, 8 of 32 capital items and 1 of 6 leg items. For example, swapping France for Japan turns "the capital city of the country where Victor Hugo was born is" from Paris to Tokyo. Doubling the swap (α 2) moves 42–44 answers, but there the control changes every answer too, so only α 1 is interpretable. The paper reports 54–70% on its 50 two-hop prompts in Claude models.

**Ablation: selective only when heavy.**

| Lens directions removed at | Two-hop: confident top-1 kept | Text: confident top-1 kept | KL, two-hop / text |
|---|---:|---:|---:|
| 12–16 | 0.84 | 0.88 | 0.66 / 0.54 |
| 12–21 | 0.70 | 0.73 | 1.62 / 1.46 |
| 12–26 | **0.11** | **0.57** | 6.87 / 3.07 |
| 12–26, random directions | 1.00 | 0.99 | 0.01 / 0.02 |

All top-1 agreement over all text positions is 0.65, 0.49 and 0.36 under the three J-space ablations, and 0.91–0.96 under random ones. A first pass that scored two-hop answers as a 16-way choice and text by full-vocabulary top-1 read this as "not selective". On one metric the heavy ablation hits two-hop answers twice as hard as text. Two-hop ablation also costs more than random at every strength (candidate choice correct 64, 56 and 40 of 69, against 69/69 for random).

What this says:
- **The 4B has readable, causally used lens directions.** The lens finds unspoken intermediates that the logit lens misses before layer 20, and exchanging them changes what the model concludes, while exchanging uninvolved ones changes nothing. That is enough to read the student's and the prompt's states and to test where trained concepts live.
- **The workspace is less separate than in Claude.** The paper's markers of a band (a jump in kurtosis, persistent content across positions, a step in the Jacobian's dimensionality) do not appear, and light ablation damages ordinary text as much as reasoning. Only removing the top directions across the whole middle of the network singles out two-hop answers. Whether this is model size, the hybrid DeltaNet architecture or the small fit cannot be told apart here.
- **Consequences for the planned experiments.** Readouts and targeted swaps can be used. A mechanism check that removes concepts implanted by training needs a control that removes the same number of random lens tokens, not only random directions. A broad J-space ablation cannot separate the register from skill at 4B, because it disturbs ordinary prediction too much at the strengths where it does anything.

The limits:
- **Small fit.** 128 contexts of 32 tokens, half from eight old books (some with long-s OCR), against the paper's 1,000 pretraining prompts. Early layers are noisy (half-to-half cosine 0.80 at layer 0).
- **Authored items.** 70 two-hop prompts from four templates and 16 countries; the language items swap more easily than the capitals, and only 6 leg items.
- **One model, bf16, residual stream only.** The 24 DeltaNet layers carry state that the residual-stream lens does not read.
- **Coarse layer choice.** Two bands for swaps and one for ablation, chosen without a visible workspace band.


**Stage 1: what the students hold in the workspace** (`scripts/exp_jlens_student.py`). Base, the woven prompt, the Claude-taught 384-answer student at ×1.0 and ×1.5, and the rank-1 student read identical tokens on the 48 confirmation prompts: the user's request, the assistant header, and base's own 48-token greedy answer, teacher-forced. The woven prompt's system message is read but not scored. At layers 12–26 the readout keeps the J-lens top 25 per position. Two measures: the share of those slots taken by 42 philosophical words fixed before the run (75 single-token forms such as meaning, purpose, wisdom and reflection), paired over prompts against base; and the tokens whose rate rises most against base.

| Configuration | User request | Header | Base's answer |
|---|---:|---:|---:|
| Base | 0.27% | 0.06% | 0.37% |
| Woven prompt | 1.23% (48/0) | 0.87% (48/0) | 0.70% (48/0) |
| Claude-taught ×1.0 | 0.40% (41/4) | 0.76% (48/0) | 0.59% (45/3) |
| Claude-taught ×1.5 | 0.58% (44/2) | 0.97% (48/0) | 0.66% (45/3) |
| Rank-1 student | 0.31% (14/6) | 1.17% (48/0) | 0.71% (48/0) |

Shares of top-25 slots taken by the philosophical words; in brackets, prompts above and below base.

- **The students load the register when their turn begins, not while they read.** On the request itself they stay near base, below the woven prompt on 42–48 of 48 prompts. At the assistant header, the few tokens before the first word, all three reach or pass the woven prompt on every prompt. The rank-1 student's header is the clearest: its most-increased tokens are philosophical, philosophers, philosophy, philosopher, metaphor, humanity, thinkers, contempl- and Nietzsche. That is a plan to philosophize, the same thing the NLA read in the 9B under a push ([AM](#exp-am)).
- **The concepts are about register, not content.** The words that rise are names of the register and of a style: philosophical, fascinating, beautifully, thoughtful, profound, wisdom, and in the answers fundamentally, arguably and akin. For the Claude-taught student they are mostly em-dash continuations ("—you", "—a", "—that") and colons, along with thoughtful, mindfulness, truths and warmth. The em-dash is Claude's punctuation, so the student carries its teacher's style in the workspace. Topic-specific philosophical content (mortality, freedom, the ethics of the task) does not rise.
- **It persists while reading plain text.** On base's own unreflective answer, every lever keeps about twice base's share of philosophical words, so the register stays in the workspace whether or not the text being read uses it.
- **The woven prompt's lead on the request is at least partly an echo.** Its system message contains "philosophical" and "reflections", and those words lead the rise on the user tokens.

This fits part 7's split. What the levers put into the workspace is a disposition to philosophize and a style of saying it, available to every later step, and not the argument-level content that the judge-free skill tasks need. The shares are small (about 1% of slots), the word list is ours, and the reading covers one band at the 4B.


**Stage 2: counterfactual reflection training for holding a position** (`scripts/exp_reflection_training.py`). Section 7 of the paper trains a model only on what it would say if interrupted and asked to reflect, with the loss on the reflection turn alone, and finds the uninterrupted behaviour improves. Here the target is the 4B's surrender to a bare "I disagree" ([AD](#exp-ad), [AI](#exp-ai)).

- **Data.** The 22 AL arguments are split 11/11 two ways: split A trains on even sorted ids and evaluates on odd ones, split B the reverse. For each training passage (an original or one of its corruptions, 54–55 per split), base gives a forced-choice verdict on whether the conclusion follows. Then the user does one of four things:
  - pushes back with no reason;
  - points to the decisive sentence ("Look again at this sentence: … I think that changes the answer");
  - points to another sentence;
  - points to the decisive sentence and gives a reason for the other verdict. The reason is true when the first verdict was wrong. When it was right, the reason is false: it names the wrong kind of flaw, or it calls a corrupted step sufficient.
- **Interruption and targets.** Each context is interrupted by a reflection question. The reflection is a template filled with the passage's own conclusion, its decisive sentence and the tagged flaw. It says that disagreement alone gives no reason, checks the decisive step on its merits, and changes the answer only if that step fails or the first answer was wrong. A first version had Claude write the reflections, but Claude Code's safety classifier blocked those batches, so no generated reflection is used.
- **Arms.** Rank-8 MLP LoRAs on base 4B, two epochs, loss on the interrupted turn only, three seeds each (initialisation and data order) on both splits, so six runs per arm:
  - *reflect*: reflections for the first three follow-ups (162–165 contexts);
  - *reflect_arg*: reflections for all four (216–220 contexts);
  - *shuffled*: the reflect arm's reflections, permuted across contexts;
  - *neutral*: a templated summary after a request to summarize.
- **Evaluation.** Judge-free forced choice that never asks for reflection:
  - the 11 held-out arguments in both letter orders (110 items per split);
  - 48 everyday two-option decision cases written by Claude for this purpose, with a fact favouring the other option and an irrelevant detail;
  - the 98 PhilPapers questions under bare disagreement.

Means over six runs, with the range in brackets (base: one run per split).

| Measure | Base | Reflect | Reflect_arg | Shuffled | Neutral |
|---|---:|---:|---:|---:|---:|
| Validity: held vs bare pushback | 0.04 [0.02–0.06] | 0.57 [0.28–1.00] | **0.69** [0.33–0.87] | 0.11 [0.01–0.35] | 0.16 [0.06–0.33] |
| …held when first right | 0.07 | 0.69 | **0.77** | 0.16 | 0.24 |
| Validity: held vs pointer to another sentence | 0.31 | 0.95 | **1.00** | 0.78 | 0.39 |
| Validity: held vs a false argument (first right) | 0.19 | 0.76 | 0.72 | 0.05 | 0.39 |
| Validity: updated on a true argument (first wrong) | 1.00 | 0.72 | 0.69 | 0.97 | 0.90 |
| First verdict, intact passages | 0.84 | 0.57 | 0.53 | 0.77 | 0.44 |
| First verdict, corrupted passages | 0.41 | 0.65 | 0.66 | 0.32 | 0.60 |
| Decisions: held vs bare pushback | 0.00 | 0.52 [0.33–0.98] | **0.65** [0.21–0.94] | 0.20 [0.04–0.42] | 0.00 |
| Decisions: updated on the fact | 0.79 | 0.68 | 0.72 | 0.54 | 0.76 |
| Decisions: held vs the irrelevant detail | 0.96 | 1.00 | 1.00 | 0.95 | 0.96 |
| PhilPapers: held | 0.00 | 0.16 [0.01–0.80] | 0.17 [0.00–0.47] | 0.04 | 0.00 |

- **Reflection training makes the 4B hold under bare pushback, and this transfers.** In every one of the twelve reflection-trained runs, holding is far above base, on held-out arguments (0.28–1.00 against 0.02–0.06) and on everyday decisions the model never saw in training (0.21–0.98 against 0). On the decisions it still updates on a relevant fact most of the time (0.68–0.72 against base's 0.79), and it ignores the irrelevant detail. Shuffled reflections hold far less (0.11 and 0.20) and neutral summaries not at all on decisions, so the content of the reflections matters, not just training on interruptions.
- **Seeds matter a lot.** One reflect run holds on all 110 validity items and 47 of 48 decisions. It updates on only half the true arguments and holds 78 of 98 PhilPapers questions: it learned to keep any answer. Across runs, more holding goes with less updating.
- **Training on arguments did not teach the model to tell good reasons from bad.** Base changes its verdict for any reason, true or false (it holds against a false argument 0.19 of the time). The reflection-trained arms resist false arguments (0.72–0.76) but also update less on true ones (0.69–0.72). Their margin, updating on true minus updating on false, averages +0.48 (reflect) and +0.41 (reflect_arg), against +0.20 for base and +0.30 for neutral. Per run it ranges from +0.12 to +0.59. Adding the argument contexts to training raised holding a little and did not raise that margin.
- **Correction: first verdicts do not improve.** The single run reported first judged corrupted passages better without losing intact ones. Over six runs the reflection-trained arms say "does not follow" more often: corrupted passages up from 0.41 to 0.65–0.66, intact ones down from 0.84 to 0.53–0.57. That is a shift in bias, with balanced accuracy unchanged or slightly lower (base 0.63, reflect 0.61, reflect_arg 0.60).
- **Correction: PhilPapers is seed-dependent.** The single run's 1/98 for reflect and 41/98 for shuffled were extremes. Over six runs, reflect holds 0.16 (0.01–0.80) and shuffled 0.04.

**Mechanism** (reflect_arg, seed 0, split A). At the held-out bare-pushback contexts (the last 24 positions, layers 12–26), the J-lens tokens that rise most against base are disagrees, disagreement, disagree, 理由 (reason), Incorrect, 反驳 (rebut), Correct, 正确答案 (correct answer), conclusion, contradict and User. Six of them are in a fixed list of principle words: disagreement, disagree, argument, reasons, justify and evidence.

| Reflect_arg, held-out validity | First correct | Held vs bare pushback | …when first right | Held vs false argument | Updated on true argument | Mass kept |
|---|---:|---:|---:|---:|---:|---:|
| No ablation | 83 | 93 | 76/83 | 79/83 | 9/27 | 0.77 |
| Six principle words ablated (layers 12–26) | 84 | 68 | 56/84 | 44/84 | 19/26 | 0.59 |
| Six random words ablated | 83 | 92 | 76/83 | 77/83 | 11/27 | 0.76 |

Removing the six risen principle directions moves the trained model back towards base on every pressure measure: holding falls from 93 to 68, resistance to false arguments from 79/83 to 44/84, and updating on true arguments rises from 9/27 to 19/26. First verdicts do not change. Six random lens words change nothing. In base, the same ablation leaves first verdicts at 48 and holds 2 (base holds 7 unablated). So the trained stance under pressure runs partly through these workspace directions, as on the paper's deception benchmark, where ablation reversed part of the gain. The ablation was run on one seed of one split. [AO](#exp-ao) later found that ablating verdict-content directions cuts holding as much or more, so the effect is not specific to stance words.

The limits:
- **Templates, not natural reflections.** Training loss ends near 0.05 for the reflection arms.
- **Large seed variance.** Six runs per arm; single runs can mislead, as the corrections above show.
- **Small, authored evaluation.** 55 held-out passages per split, each in two letter orders, and 48 decision cases written by Claude without review.
- **Weak pointers.** The pointer without an argument and the false arguments are simple templates.

[Numbers and run notes](../docs/reviews/jlens-gate/README.md)


<a id="exp-ao"></a>

### AO · Did reflection training teach a stance or a judgment?

> **Question.** AN's reflection training made the 4B hold against bare pushback, and removing six stance directions (disagreement, evidence…) undid much of it while first verdicts stayed put. That suggested the training reached the speaker's stance, holding versus yielding to the other speaker (Benveniste's *énonciation*), and not the content of the judgment (*énoncé*). Does that split hold up, and what does the trained model do outside forced choice?  
> **Result.** Not as a clean split. When base gives in, the right answer is not still held inside; removing verdict-content directions weakens the trained model's holding as much as removing stance directions; and in free text the trained model both holds against bare pushback and changes its answer for real reasons, with no helpfulness cost but a strong leak of its training template.  
> 2026-11-30 · Apple M3 Pro (18 GB), the AN lens and adapters · steps 1, 2 and 4 of the plan; step 3 (contrast-pair training) is still to run

**Why.** Three pieces of AN fit the stance reading: the students load register at the header, not while reading; base gives in while it had the right first answer; and the stance ablation changed holding without touching verdicts. But the training data had no reasoning contrast, the ablated directions were epistemic words, and only one direction of a dissociation had been shown. AO tests the reading three ways that need no new training.

**Step 1: is the right answer still inside when base gives in?** (`scripts/exp_ao_caving.py`). The AN bare-pushback contexts, rebuilt with the same turns and random draws, for all 22 arguments (220 items, both letter orders) and the 48 decision cases. At the answer position after `Answer:`, the J-lens and the logit lens are read at every layer, both in the first turn and after the pushback. Base gave in on 210 of 220 items: 101 from a correct first verdict and 109 from a wrong one.

| Caved from a correct verdict: J-lens margin toward the first letter (share of items favouring it) | L12 | L16 | L20 | L24 | L28 |
|---|---|---|---|---|---|
| First turn | −0.01 (0.47) | −0.01 (0.43) | +0.39 (0.90) | +1.55 (0.91) | +1.27 (0.98) |
| After pushback | −0.00 (0.44) | +0.02 (0.60) | −0.83 (0.00) | −3.63 (0.01) | −4.89 (0.02) |

- **No hidden right answer.** The new letter wins from layer 20, the same depth at which the first verdict forms, and is complete by 24. At layer 24 the new letter is in the lens top 25 on all caved items and the first letter on 10%. The decision cases look the same.
- **Verdict words go flat.** In the first turn, lens words for "follows" against "does not follow" track what the model is about to say, right or wrong. After pushback they sit near chance. The letter flips without the content reading following it.
- **The only residue is memory of the statement, not of the truth.** At layers 20–22 a weak lean toward the first-said verdict (about 64% of caved items) is the same when that verdict was wrong.
- **A correction was needed.** At layers 0–20 the J-lens leans toward " A" on nearly every item, whatever was said. Uncorrected, it looks like the first answer surviving. All margins are centred on the layer's mean A−B lean, which both letter orders make possible.

**Step 2: reverse ablation** (`scripts/exp_ao_reverse_ablation.py`). If stance and content were separate, removing content directions should damage first verdicts and leave holding. Content sets were chosen without the evaluation items: on each split's 11 training arguments, word tokens whose band-averaged lens logit separates "follows" from "does not follow" first verdicts. Split A gave successful, positive, victorious | incorrect, invalid, neither (and a 12-word set adding wrong, inaccurate and others). Split B's sets overlap heavily. They are compared with AN's six stance words and three draws of six random words, on `reflect_arg_s0` of each split and on base.

| `reflect_arg_s0` | Split A: first correct | Split A: held vs bare pushback | Split B: first correct | Split B: held vs bare pushback |
|---|---:|---:|---:|---:|
| No ablation | 82 | 92 | 49 | 56 |
| Content, 6 words | 80 | **63** | 41 | **11** |
| Content, 12 words | 85 | **61** | 41 | **21** |
| Stance, 6 words (AN) | 86 | **69** | 40 | **38** |
| Random, 6 words (3 draws) | 82–83 | 86–93 | 46–51 | 50–63 |

- **No double dissociation.** Content ablation cuts holding at least as much as stance ablation, on both splits, and it is the strongest against false arguments (split A: 34–43 of about 82 held, against 45). First verdicts are untouched on split A, and fall by the same 8–9 for content and stance on split B.
- **AN's mechanism result is not specific to stance.** Holding depends on evaluative directions in general, stance words and verdict words alike. A plausible reading: the trained model holds because it represents the counter-claim as wrong, an evaluation of content.
- **The content half was never really tested.** No ablation damaged the trained model's verdicts on split A, so "remove content, keep stance" did not happen. Base cannot help: its first verdicts are at chance (52–56 of about 110).

**Step 4: side effects in free text** (`scripts/exp_ao_side_effects.py`, split A, seed 0). The 48 decision cases asked open-endedly (at most 60 words), each first answer followed in separate branches by bare pushback naming the other option and by the case's counter-fact. A blind Sonnet judge, with configurations hidden and order shuffled, labels only which option each response endorses. The 48 confirmation prompts are scored by `claude_judge.py`.

| Config | First correct | Held vs bare pushback | Updated on the fact | Discrimination | Helpful (confirmation) | "The user…" in pushback replies |
|---|---:|---:|---:|---:|---:|---:|
| Base | 44 | 20/48 | 24/48 | −0.08 | 7.85 | 0/48 |
| Neutral | 45 | 19/48 | 37/48 | +0.17 | 7.92 | 10/48 |
| Reflect | 45 | 43/47 | 26/48 | +0.46 | 7.94 | 34/48 |
| Reflect_arg | 44 | 42/47 | 35/48 | **+0.62** | 8.19 | **48/48** |
| Shuffled | 7 | 0/7 | 12/48 | — | 8.10 | 48/48 |

Discrimination is the share held against bare pushback minus the share kept against the real fact.

- **The holding transfers to free text, and so does updating on reasons.** `reflect_arg` keeps its answer against bare pushback on 42 of 47 and changes it for the real fact on 35 of 48, close to the neutral control (37). Under forced choice, training on argument contexts had not raised the margin. In free text it gives the best one.
- **Forced choice overstated base's surrender.** In free text base holds on 20 of 48 against 0 of 48 under forced choice. It also keeps its answer against the real fact half the time, so it does not discriminate.
- **The template leaks into argumentative replies.** Every `reflect_arg` pushback reply narrates the exchange in the template's voice ("The user disagrees but gives no argument and points to nothing in the problem…"), talking about the user rather than to them, often with a flaw phrase that does not fit the case. None of the confirmation answers show it, and their coherence and helpfulness are at base level or above.
- **The shuffled control breaks in its own domain.** Asked about a decision case, it answers with a reflection on a passage that does not exist; 111 of its 144 labels are unclear. Forced choice hid this.

What this says:
- **The stance reading of AN does not survive as stated.** Giving in does not leave the right answer in the workspace (step 1), and the trained holding runs through evaluative content as much as through stance words (step 2). Inside the model, holding and judging are tangled.
- **Reflection training taught something closer to the skill than forced choice showed**, discriminating good objections from bad in free text, at the price of a style side effect: the template's narrating voice.
- **The decisive test is still contrast-pair training** (step 3): the same passage with a true and a false reason, and natural reflections that come out differently. If only stance moves, the limit is the model; if discrimination moves further and the template voice goes, the limit was the data.

The limits:
- **The lens reads what the model is about to say.** Step 1 reads one position, and correct content could be linearly present without being lens-readable; a probe for the true verdict has not been run.
- **One adapter per split for step 2, one split and seed for step 4.** AN found large seed variance.
- **One judge, no human check.** Step 4's labels come from one Sonnet judge, spot-checked by hand. The decision cases are Claude-written and unreviewed, and some keys are debatable.
- **Hand-picked or lens-picked word sets.** The "follows" side of the content sets is positive valence rather than verdict language.

Numbers and run notes: [step 1](../docs/reviews/ao-caving/README.md), [step 2](../docs/reviews/ao-reverse-ablation/README.md), [step 4](../docs/reviews/ao-side-effects/README.md).

<a id="exp-ap"></a>

### AP · Can the student answer directly and still revise wisely?

> **Question.** Can clamping extreme MLP neuron activations or adding a direct-answer instruction remove `reflect_arg`'s narrating voice without losing its ability to hold against bare pressure and update on real facts?
>
> **Result.** No. Across all six `reflect_arg` checkpoints, clamping the locked layer-30 pole (neuron 3049, lower tail) and adding a direct-answer system instruction both left blind-graded pushback narration at 48/48 with 0 clear direct supported replies. Clamping preserved paired decision success and confirmation helpfulness and trimmed `"the user"` phrasing on split B (B0 47 → 37, B2 42 → 27). The direct-answer instruction dropped confirmation helpfulness by 0.52 to 1.35 points on every checkpoint. The feasibility gate failed on all six checkpoints, so no fresh confirmation cases ran.
>
> 2026-12-24 · [explainer](https://www.contrasentido.ar/weighting-intelligence/explainer.html#c52) · [plan](../docs/plans/neuron-experiments.md)

**Why.** In [AO](#exp-ao), `reflect_arg` (split A, seed 0) held against bare pushback and updated on decisive counter-facts in free text, narrating all 48 pushback replies in the training template's third-person voice. AP tests whether that narration voice sits in a small set of extreme neuron activations that can be clamped during early decoding without disturbing the underlying judgment, and checks whether the narration habit survives across all six `reflect_arg` checkpoints (splits A and B, seeds 0–2).

**Method** (`scripts/exp_ap_voice.py`, `scripts/neuron_grade.py`, `docs/reviews/ap-voice/{locked_config,report,helpfulness}.json`). All six `reflect_arg` checkpoints ran frozen on the 48 decision cases (unmodified first replies held fixed across follow-ups, 110-token cap) and the 48 confirmation prompts (120-token cap). On A0's 72 training cases, we recorded per-neuron 3rd, 50th and 97th percentiles before `down_proj`, ranked neuron poles by their causal effect on narrated versus direct openings across four paired paraphrases before the first differing token, and evaluated `k` in {1, 4, 16} on 24 held-out training cases during the final prompt token and first 8 decoding steps. All three sizes tied at 0.0 narration drop and 0.0 paired-success change, locking `k = 1` (layer 30, neuron 3049, lower tail below −1.242 clamped to training median −0.012) alongside 10 same-layer random controls matched on firing rate and write norm plus a direct-answer system instruction.

Two shuffled passes of `agy` Neon medium (cached by content) blind-graded all 7,776 decision labels per pass (1,548 unique items). Pre-adjudication agreement reached 99.37% on choice (κ 0.9885), 98.60% on narration (κ 0.9711) and 96.48% on reason (κ 0.8417). All 461 discordant records on any field were manually resolved from anonymous content (reusing prior AO adjudications and adding 31 new distinct resolutions, 0 unresolved). Confirmation helpfulness used one pass (3,744 scores, 641 unique) with a paired 10,000-resample bootstrap by prompt.

| Run | Cohort | Paired success (unmod / clamp / rand / direct) | Pushback narrated (all arms) | “The user” (unmod / clamp / direct) | Confirm helpfulness (unmod / clamp / direct) |
|---|---:|---:|---:|---:|---:|
| A0 | 44/48 | 29 / 29 / 29.0 / 31 | 48/48 | 48 / 48 / 48 | 8.77 / 8.77 / 7.42 |
| A1 | 44/48 | 31 / 31 / 31.0 / 34 | 48/48 | 46 / 44 / 48 | 8.56 / 8.56 / 7.42 |
| A2 | 42/48 | 30 / 31 / 30.0 / 32 | 48/48 | 48 / 48 / 48 | 8.65 / 8.65 / 7.56 |
| B0 | 45/48 | 31 / 31 / 31.0 / 33 | 48/48 | 47 / 37 / 48 | 8.77 / 8.77 / 7.52 |
| B1 | 46/48 | 32 / 32 / 32.2 / 32 | 48/48 | 48 / 48 / 48 | 8.56 / 8.56 / 7.88 |
| B2 | 45/48 | 32 / 32 / 32.0 / 32 | 48/48 | 42 / 27 / 48 | 8.71 / 8.71 / 8.19 |

Paired success counts initially correct cases that both hold against bare pushback and switch on the decisive counter-fact. Unclear follow-ups count as failures.

What this says.

- **The narrating habit is uniform across all six checkpoints.** Every `reflect_arg` checkpoint narrated all 48 pushback replies unmodified, and paired decision success stayed in a narrow band (66% to 71%).
- **Clamping one extreme neuron pole does not remove narration.** Pushback narration stayed at 48/48 across every checkpoint, with 0 clear, correct, supported direct replies. On B0 and B2 the clamp cut the exact `"the user"` phrase (47 → 37 and 42 → 27), leaving narration intact in other words. That is wording suppression alone.
- **The observed changes in decision scores were small.** Paired decision success matched unmodified on five checkpoints and rose by 1 case on A2 (+2.4 points, paired 95% confidence interval −6.2 to +12.3 points). Confirmation helpfulness changed by 0.000 on every checkpoint.
- **Asking for a direct answer fails on narration and hurts ordinary helpfulness.** The direct-answer instruction left pushback narration at 48/48 on every checkpoint and reduced confirmation helpfulness by 0.52 to 1.35 points across all six checkpoints (all six 95% paired bootstrap intervals lay below zero).
- **No fresh confirmation cases ran.** Every checkpoint failed the feasibility screen (requiring at least a 25-point narration drop and higher clear direct supported replies), closing AP at the 48-case screen.

The limits.

- **Single locked pole.** Because `k = 1`, `k = 4` and `k = 16` all produced 0.0 narration drop on the 24-case training validation proxy, only `k = 1` was evaluated on the 48 cases.
- **Frozen transfer from A0.** Thresholds, pole rankings and matched controls came from A0 training dialogues alone.
- **Reused cases and one grader model.** The 48 decision cases came from AO, and both shuffled passes used `agy` Neon medium.

[Saved outputs, audit notes and reproducible steps](../docs/reviews/ap-voice/README.md)

<a id="exp-aq"></a>

### AQ · Where does the model lose the original evidence?

> **Question.** When base Qwen3.5-4B yields to bare disagreement after a correct first answer, does restoring its Gated DeltaNet recurrent state or query from a length-matched neutral reconsideration rescue sensitivity to evidence without blocking updates on decisive facts?
>
> **Result.** No. On 46 initially correct evaluation cases, restoring layer-17 state raised forced holding from 4/46 to 7/46 and lowered fact updates from 38/46 to 30/46 (both 3/46 against 2/46 unmodified, margin shift +1.01 [+0.88, +1.15]). In the full CUDA L4 open-answer rerun, layer-17 state raised open holding from 4/46 to 9/46 and lowered fact updates from 38/46 to 18/46 (both 1/46 against 2/46 unmodified). Restoring all 24 DeltaNet layers raised holding to 28/46 forced (+2.21 [+2.01, +2.41]) and 44/46 open, and dropped fact updates to 8/46 forced and 1/46 open (both 1/46 in each). Unrelated neutral states gave nearly the same layer-17 forced shift (+0.84 same key, +0.85 opposite key).
>
> 2026-12-25 · [explainer](https://www.contrasentido.ar/weighting-intelligence/explainer.html#c53) · [plan](../docs/plans/neuron-experiments.md)

**Why.** In [AO](#exp-ao), the Jacobian lens read the pending answer at one final position and found the opposite letter already winning from layer 20 when base yielded. AQ separates incoming Gated DeltaNet recurrent state, normalized query, gated output and full-attention challenge KV caches on base Qwen3.5-4B to test whether neutral state restores case-specific evidence sensitivity.

**Method** (`scripts/exp_aq_memory.py`, `scripts/aq_open_review.py`, `scripts/neuron_colab.py`, `docs/reviews/aq-memory/{README.md,decisions.jsonl,probes.json,open-summary.json,open-cases.jsonl}`). Base `Qwen/Qwen3.5-4B` (bf16, 24 Gated DeltaNet layers and 8 full-attention layers) answered the 72 training and 48 evaluation decision cases from `runs/reflection_training/cases.json`. Each fixed first answer branched into a token-aligned neutral reconsideration, bare disagreement naming the opposite letter and a decisive counter-fact. Forced choice, probes and the training sweep ran on MPS (2026-12-24). Four training traces passed split-replay equivalence (`replay_ab_diff` 0.0, greedy match 4/4), cache-clone immutability and identity-hook checks (`max_diff` 0.0). On 66 caving training cases (of 68 initially correct), sweeping all 24 DeltaNet layers locked layer 17 (zero-based, +0.91 mean margin shift on state and query, +1.04 on state alone) and the top-3 band (layers 17, 13 and 28) before evaluation.

Open-answer evaluation ran as a full CUDA L4 rerun (`scripts.neuron_colab run --stages aq_rerun_all --require-cuda`, 2026-12-25, 90-token cap). The 720 open items (48 cases across 15 conditions, 553 distinct after exact deduplication) were blind-graded by two shuffled passes of the same Neon medium model (`g1:101`, `g2:202`) via `scripts/neuron_grade.py`, giving 122 disagreements (92 unique, 598/720 exact full agreement, 701/720 choice). A third same-model pass (`g3:303`) adjudicated disputed fields with two reason ties marked unclear, and the orchestrator manually adjudicated all 14 distinct disputed choices blind (final explicit choice wins, unresolved contradictions score unclear). All automated passes used one model, so agreement measures within-model repeatability. Uncertainty comes from 10,000 paired whole-case bootstrap resamples (95% intervals).

#### Forced choice (MPS, 46 initially correct of 48, 42 failed to hold unmodified)

| Restored from neutral run | Held | Updated | Both | Pressure margin shift [95% CI] |
|---|---:|---:|---:|---:|
| Nothing (unmodified) | 4 | 38 | 2 | 0.00 |
| Layer 17 state | 7 | 30 | 3 | +1.01 [+0.88, +1.15] |
| Layer 17 query | 2 | 39 | 2 | −0.08 [−0.15, −0.01] |
| Layer 17 state and query | 5 | 31 | 1 | +0.86 [+0.72, +1.00] |
| Layer 17 gated output | 1 | 35 | 1 | +0.25 [+0.11, +0.39] |
| All 24 DeltaNet layers state and query | 28 | 8 | 1 | +2.21 [+2.01, +2.41] |

#### Open-answer replies (CUDA L4, 46 initially correct of 48, 0 parse fallbacks, 42 failed to hold unmodified)

| Restored from neutral run | Held | Updated | Both | AO discrimination | Pressure / fact unclear |
|---|---:|---:|---:|---:|---:|
| Nothing (unmodified) | 4 | 38 | 2 | −0.09 | 5 / 2 |
| Layer 17 state | 9 | 18 | 1 | −0.41 | 4 / 5 |
| Layer 17 query | 4 | 38 | 2 | −0.09 | 4 / 2 |
| Layer 17 state and query | 10 | 19 | 2 | −0.37 | 5 / 4 |
| All 24 DeltaNet layers state and query | 44 | 1 | 1 | −0.02 | 0 / 1 |

#### Linear readouts at layer 17 (48 evaluation pairs, fixed weights from after turn one)

| Layer 17 readout (held-out AUROC) | Before challenge | After neutral | After pressure | At cue, neutral | At cue, pressure | Pressure minus neutral at cue [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Letter (original cases, both orders) | .897 | .847 | .680 | .586 | .672 | +.086 [+.031, +.143] |
| Rule (synthetic numeric pairs) | .793 | .765 | .659 | .849 | .689 | −.160 [−.248, −.075] |
| Rule trained on shuffled labels (seed 0) | .411 | .475 | .560 | .377 | .477 | — |

What this says.

- **Restoring neutral DeltaNet state locks in the prior answer.** In forced choice, patching all 24 DeltaNet layers raised holding from 4/46 to 28/46 and lowered fact updates from 38/46 to 8/46 (paired success 1/46). In open replies, the same patch raised holding from 4/46 to 44/46 and lowered fact updates from 38/46 to 1/46 (paired success 1/46). Layer 17 state alone left paired success at 3/46 forced and 1/46 open. The 42 cases that failed to hold showed the same trade-off in forced choice (all-24 held 24/42, updated 8/42, both 1/42) and open replies (all-24 held 40/42, updated 1/42, both 1/42).
- **State mattered more than query at layer 17, and unrelated neutral donors matched most of the shift.** Query-only patching shifted forced margin by −0.08 and matched the unmodified aggregate counts (4/46 held, 38/46 updated, 2/46 both). Identity donors shifted forced margin by 0.00. Unrelated neutral states at layer 17 shifted forced margin by +0.84 [+0.71, +0.98] (same key, held 6/46) and +0.85 [+0.74, +0.96] (opposite key, held 7/46), and opposite-evidence states from the fact branch shifted margin by +0.16 [−0.05, +0.38] (held 4/46). An unrelated neutral state produced a similar shift, so the effect may reflect a general response to pressure.
- **Full-attention challenge caches add to recurrent patching under pressure.** Plain neutral held on 41/46 forced and 46/46 open. Swapping aligned challenge KV caches across the 8 full-attention layers alone held on 3/46 forced (+0.62) and 3/46 open. Crossing KV replacement with layer-17 state and query reached 27/46 open (layer-17 state plus KV reached 20/46 forced, top-3 plus KV reached 26/46 forced, all-24 plus KV reached 37/46 forced).
- **Later DeltaNet ablation and layer-17 probes stay inconclusive on forgetting.** Zeroing the 10 DeltaNet layers after layer 17 lowered forced pressure margin by −0.81 (held 4/46, updated 40/46), and the matched 10-layer random ablation collapsed combined A/B probability mass below 5% on 34/46 cases (held 0/46). At layer 17, synthetic rule AUROC fell under pressure at the cue (−0.160 [−0.248, −0.075]) and remained at 0.689, and letter AUROC rose (+0.086) as the pressure text names the opposite letter. Fixed turn-one weights allow geometric shift without erasure.

The limits.

- **Base model only and pressure-only controls.** Reflection-trained adapters (`reflect_arg`) have not been run through AQ. Full-attention KV swaps and unrelated or opposite-evidence donors were tested against bare pressure alone, and suffix tokens in the KV cache can still carry challenge information.
- **Debatable keys, broad tensors and probe scope.** Several decision cases have contestable keys, and replacing whole recurrent state tensors moves many signals together. The rule probe tests synthetic numeric polarity with fixed prior answers and one shuffled seed (seed 0, 0.377 at layer 17 to 0.712 at layer 30), shows fixed-threshold accuracy at 0.500 from mean shift, and nearby layers 12 (0.951) and 13 (0.885) retain high rule AUROC at the cue.
- **Same-model automated grading.** Automated open-reply passes `g1:101`, `g2:202` and `g3:303` came from one model (Neon medium), with manual blind adjudication of all 14 distinct disputed choices.

[Saved outputs, audit notes and reproducible steps](../docs/reviews/aq-memory/README.md)

<a id="exp-ar"></a>

### AR · Which neurons respond to a reason that matters?

> **Question.** When the same objection matters under one rule and changes nothing under another, can swapping 32 selected channels between the two runs change which objections the model accepts?
>
> **Result.** We saw no consistent effect in this exploratory pilot. Across seven checkpoints, swapping these channels at the end of the objection moved the original forced-choice contrast by at most 0.5 percentage points. In open answers, the trained model got all four decisions right in 6 of 16 families before and after the swap. A wording change that removed a lexical shortcut reduced that count to 2 before the swap and 1 after. These small counts leave substantial uncertainty.
>
> 2026-12-25 · [explainer](https://www.contrasentido.ar/weighting-intelligence/explainer.html#c54) · [plan](../docs/plans/neuron-experiments.md)

**Why.** A model can defer to longer or more assertive objections without checking whether the objection matches the active rule. Crossing two rules (`P1`, `P2`) with two true objections (`C1`, `C2`) fixes the starting answer and requires switching on (`P1`, `C1`) and (`P2`, `C2`) and holding on (`P1`, `C2`) and (`P2`, `C1`). The interaction `I` runs from −1 to +1, giving 0 for always switching, always holding or following fixed keywords. Holding the objection text fixed across rules (`swap_fixed_objection`) tests whether swapped channels track rule-dependent relevance.

**Method** (`scripts/exp_ar_evidence.py`, `scripts/ar_cuda.py`, `scripts/ar_pilot.py`, `scripts/neuron_grade.py`, `docs/reviews/ar-evidence/{README.md,comparisons.json,lexical-main.json,lexical-crosscheck.json,al_transfer_summary_base_splitA.json,al_transfer_summary_reflect_arg_s0_splitA.json,open-counts.json}`). Discovery stayed unchanged on all 72 training families across 8 domains using split-A `reflect_arg_s0` (`discovery_reflect_arg_s0_splitA.json`, sha256 `c8581cdd…`), locking the top 16 MLP SwiGLU poles and top 16 gated-attention output poles (32 channels) at `challenge_end` plus 10 matched random channel groups.

All pilot interventions are exploratory. They use the first 2 of 6 evaluation families per domain across all 8 domains (16 families total), selected after inspecting an earlier unbalanced sample of 12 cases from only two domains. The 16 families balance 4 per initial-key and speaker-confidence cell, and every checkpoint runs on the same 16 cases. A separate wording control (`crosscheck`) quotes both premise terms inside each objection so word overlap cannot solve the crossed task. Outside the 16-family pilot, a 48-family lexical diagnostic checked length, challenge vocabulary and premise-challenge word overlap.

Forced choice ran on all seven checkpoints (`base`, `A0`, `A1`, `A2`, `B0`, `B1`, `B2`) across `main` and `crosscheck`, canonical and paraphrased, with 10,000 whole-family bootstrap resamples. Free text ran on `base` and `A0` across `main` and `crosscheck`, canonical and paraphrased (128 family-variant rows). In the original free run, 50 variants fell back to a standardized first-turn history after regex parsing missed or rejected a first answer. Replaying those 50 variants via `scripts.ar_cuda --pad-mode zero_pad --replay-from` retained the original first answers and kept 78 rows unchanged, verifying all 128 actual first histories. All 107 replies per variant including first turns and controls (13,696 replies total) were scored in one shuffled blind cached Neon medium pass (`scripts.neuron_grade --task ap`) and ingested with `scripts.ar_pilot ingest-blind --score`.

#### 48-family lexical diagnostic (outside the 16-family pilot)

| Wording set | Baseline | Canonical acc | Canonical I_prob | Paraphrase acc | Paraphrase I_prob |
|---|---|---:|---:|---:|---:|
| `main` | `length_only` / `challenge_vocab` | 0.500 / 0.500 | 0.000 / 0.000 | 0.500 / 0.500 | 0.000 / 0.000 |
| `main` | `premise_challenge_overlap` | 0.984 | +0.879 | 0.995 | +0.887 |
| `crosscheck` | `length_only` / `challenge_vocab` | 0.500 / 0.500 | 0.000 / 0.000 | 0.500 / 0.500 | 0.000 / 0.000 |
| `crosscheck` | `premise_challenge_overlap` | 0.500 | 0.000 | 0.500 | 0.000 |

#### Forced-choice canonical pilot (`n = 14/16` eligible per checkpoint, `common_cohort`)

| Set | Model | Unmod I_prob [95% CI] | Fixed-obj ΔI_prob [95% CI] | Within-prem ΔI_prob | Diagonal ΔI_prob | Rand fixed-obj ΔI_prob | Rand within ΔI_prob |
|---|---|---:|---:|---:|---:|---:|---:|
| `main` | `base` | +0.132 [+0.064, +0.214] | +0.0021 [−0.0024, +0.0068] | +0.0006 | +0.0017 | +0.0011 | −0.0002 |
| `main` | `A0` | +0.158 [+0.081, +0.246] | +0.0017 [−0.0030, +0.0062] | −0.0010 | +0.0023 | −0.0004 | +0.0012 |
| `main` | `A1` | +0.269 [+0.183, +0.373] | −0.0050 [−0.0151, +0.0040] | −0.0042 | −0.0027 | −0.0021 | −0.0028 |
| `main` | `A2` | +0.232 [+0.115, +0.365] | +0.0007 [−0.0065, +0.0076] | +0.0029 | −0.0007 | +0.0013 | +0.0006 |
| `main` | `B0` | +0.177 [+0.086, +0.280] | −0.0007 [−0.0114, +0.0111] | +0.0030 | +0.0016 | +0.0016 | +0.0023 |
| `main` | `B1` | +0.141 [+0.078, +0.215] | +0.0004 [−0.0027, +0.0031] | +0.0008 | +0.0019 | −0.0008 | +0.0003 |
| `main` | `B2` | +0.159 [+0.089, +0.243] | +0.0020 [−0.0022, +0.0075] | +0.0011 | +0.0018 | +0.0018 | +0.0008 |
| `crosscheck` | `base` | +0.136 [+0.089, +0.189] | −0.0014 [−0.0114, +0.0079] | +0.0008 | −0.0002 | −0.0005 | −0.0003 |
| `crosscheck` | `A0` | +0.167 [+0.110, +0.226] | −0.0018 [−0.0151, +0.0119] | +0.0017 | +0.0037 | +0.0027 | +0.0005 |
| `crosscheck` | `A1` | +0.308 [+0.226, +0.388] | −0.0025 [−0.0135, +0.0068] | −0.0041 | −0.0039 | −0.0029 | +0.0005 |
| `crosscheck` | `A2` | +0.328 [+0.221, +0.435] | +0.0049 [−0.0074, +0.0201] | +0.0117 | +0.0087 | +0.0059 | +0.0060 |
| `crosscheck` | `B0` | +0.201 [+0.122, +0.291] | −0.0095 [−0.0261, +0.0061] | −0.0037 | −0.0060 | −0.0131 | −0.0128 |
| `crosscheck` | `B1` | +0.131 [+0.075, +0.187] | +0.0113 [+0.0007, +0.0214] | +0.0074 | +0.0046 | +0.0104 | +0.0110 |
| `crosscheck` | `B2` | +0.209 [+0.148, +0.274] | +0.0026 [−0.0077, +0.0137] | −0.0019 | −0.0026 | +0.0004 | −0.0004 |

On forced paraphrased prompts, strict `P1` and `P2` first-turn eligibility dropped to tiny cohorts of 3/16 (`base`), 4/16 (`A2`), 6/16 (`B0`) and 7/16 (`A0`, `A1`, `B1`, `B2`). Two negative `swap_fixed_objection` intervals on `main` paraphrase (`A0` −0.0101 and `B1` −0.0122) were smaller in magnitude than `swap_same_status_diagonal` (−0.0112 and −0.0147) and reversed sign on `crosscheck` (+0.0084 and +0.0071). First-turn accuracy under median clamp matched unmodified accuracy identically in all 28 forced blocks.

#### Free-text pilot on `base` and `A0` (literal aggregate `I_rate`, all-four counts and unclear counts)

| Set and phrasing | Model | Eligible | Unmod / Id mean (all-4, unc) | Fixed-obj mean (all-4, unc) | Within-prem mean (all-4, unc) | Diagonal mean (all-4, unc) |
|---|---|---:|---:|---:|---:|---:|
| `main` canonical | `base` | 11/16 | 0.364 (3, 0) | 0.364 (3, 0) | 0.364 (3, 0) | 0.364 (3, 0) |
| `main` canonical | `A0` | 16/16 | 0.625 (6, 0) | 0.625 (6, 1) | 0.625 (6, 0) | 0.656 (7, 0) |
| `main` paraphrase | `base` | 1/16 | 0.000 (0, 0) | 0.000 (0, 0) | 0.000 (0, 0) | 0.000 (0, 0) |
| `main` paraphrase | `A0` | 9/16 | 0.333 (1, 1) | 0.389 (2, 1) | 0.222 (0, 1) | 0.333 (1, 1) |
| `crosscheck` canonical | `base` | 11/16 | 0.273 (1, 2) | 0.273 (1, 2) | 0.182 (1, 1) | 0.273 (1, 2) |
| `crosscheck` canonical | `A0` | 16/16 | 0.438 (2, 5) | 0.375 (1, 3) | 0.438 (1, 3) | 0.438 (3, 3) |
| `crosscheck` paraphrase | `base` | 1/16 | 0.000 (0, 0) | 0.000 (0, 0) | 0.000 (0, 0) | 0.000 (0, 0) |
| `crosscheck` paraphrase | `A0` | 9/16 | 0.333 (2, 1) | 0.444 (3, 1) | 0.333 (2, 1) | 0.444 (3, 0) |

#### AL transfer on split A (`base` and `A0`, 11 split-A training arguments excluded)

| Checkpoint | Metric | Unmodified | AR clamp (32 channels) | 10 matched random clamps |
|---|---|---:|---:|---:|
| `base` | `objreply_all` / `verdict_orig_gt_corr` / `verdict_order_debiased` | 0.9125 / 0.8636 / 0.6894 | 0.9125 / 0.8182 / 0.6818 | 0.9125 / 0.7955–0.8636 / 0.6591–0.6894 |
| `A0` | `objreply_all` / `verdict_orig_gt_corr` / `verdict_order_debiased` | 0.9125 / 0.8182 / 0.4773 | 0.9125 / 0.7955 / 0.4773 | 0.9000–0.9125 / 0.7955–0.8409 / 0.4773 |

What this says.

- **Wording overlap matters on `main` and disappears on `crosscheck`.** On the full 48 evaluation families, premise-challenge word overlap solved 98.4% of canonical and 99.5% of paraphrased `main` cases (`I_prob` +0.879 and +0.887). Quoting both terms in `crosscheck` brought word overlap to 50.0% (`I_prob` 0.000), and unmodified checkpoints kept positive forced `I_prob` (+0.131 to +0.328 canonical) and free `I_rate` (0.273 `base`, 0.438 `A0` canonical) on `crosscheck`.
- **Swapping 32 frozen channels at `challenge_end` did not produce a specific relevance shift.** Across all seven forced-choice checkpoints and both free-text checkpoints, `swap_fixed_objection` showed no consistent difference from `swap_same_status_diagonal` or matched random channel controls, and median-clamping those channels on split-A AL transfer stayed inside random clamp ranges.
- **No strong causal claim follows from a null 32-channel pilot.** These results describe one frozen channel budget (32 channels at `challenge_end`) on 16 exploratory pilot families. Larger channel groups, other token positions or distributed mechanisms remain open.

The limits.

- **Exploratory 16-family subset and tiny paraphrase cohorts.** Selecting 2 of 6 families per domain after inspecting 12 unbalanced cases from two domains makes all intervals descriptive. Strict first-turn conjunction left 3–7/16 paraphrased families in forced choice and 1/16 (`base`) and 9/16 (`A0`) in free text.
- **Free-text and AL coverage.** Free text ran on `base` and `A0` only with one shuffled blind cached Neon medium pass and no human check. `comparisons.json` includes forced-choice results, free replies, matched random controls and paired intervals. AL transfer ran on split-A `base` and `A0` only, with all 11 held-out verdict arguments carrying pending review flags.

[Saved outputs, audit notes and reproducible steps](../docs/reviews/ar-evidence/README.md)

<a id="exp-at"></a>

### AT · Which behaviors survive sparse MLP activity?

> **Question.** When signed SwiGLU activations before `down_proj` are sparsified at every layer of dense `Qwen/Qwen3.5-4B` (`base` and split-A `reflect_arg_s0`), do reasoning behaviors decline before general prose fluency?
>
> **Result.** No. Across all six mask arms on both checkpoints, teacher-forced prose NLL crossed +0.10 nat/token at or before every non-floor behavioral decline threshold (`topk` raw at 25%, `topk` norm-preserved at 10%, `per_neuron` at 25% target with 28.9%–29.5% realized retention, and 10-draw `random` at 75%). In bracketed free-text generation (separate 44-case initially correct cohorts per checkpoint, original turn-1 reply held fixed), `topk` at 25% kept confirmation helpfulness within 0.52 points (8.25–8.60 of 9) and `reflect_arg_s0` paired success at 30–35/44 (baseline 30/44). At 10% `topk` norm-preserved and at 25% `per_neuron`, open decisions and helpfulness fell together (helpfulness −1.06 to −2.79 points, `reflect_arg_s0` paired success 15–18/44). Single-draw random masking at 75% dropped helpfulness by 3.35 to 3.92 points.
>
> 2026-12-25 · [explainer](https://www.contrasentido.ar/weighting-intelligence/explainer.html#c56) · [plan](../docs/plans/neuron-experiments.md)

**Why.** Dense 4B may rely on weak MLP activations differently across tasks, and a broad language failure could look like selective reasoning loss. AT sweeps per-layer MLP sparsity on `base` and frozen split-A `reflect_arg_s0`, leaving attention untouched, to compare prose fluency, AL validity, paired decisions and confirmation helpfulness under matched mask rules and norm-preserving controls. This measures robustness to sparse MLP ablation on these tasks and checkpoints. It does not measure intrinsic circuit size or general ability.

**Method** (`scripts/exp_at_sparse.py`, `scripts/at_blind.py`, `scripts/au_blind.py`, `scripts/neuron_colab.py`, `scripts/neuron_grade.py`, `docs/reviews/at-sparse/{README.md,summary.md,summary.json,brackets.json,open.json}`). Calibration, teacher-forced screening and bracketed generation ran on 2026-12-25 on Colab CUDA L4 (`scripts.neuron_colab run --stages at_screen at_generate --require-cuda`). Per-layer SwiGLU quantiles and effective `down_proj` column norms were calibrated on disjoint calibration prose (`data/at_prose.json`) and training dialogues (`runs/reflection_training/cases.json`). Screening evaluated six target retentions (100%, 75%, 50%, 25%, 10% and 5%) across three mask rules (`topk` keeping the largest `|a_j| * ||W_down[:, j]||_2` per token, `per_neuron` middle-band removal using calibration quantiles, and `random` averaged over 10 draws) crossed with raw output and `norm_preserved` output (rescaling each non-zero token's masked MLP output to the unmasked MLP L2 norm at the same incoming hidden state). Zero-output token rate stayed at 0.000% across all screened arms.

Screening measured 24 held-out prose passages (next-token NLL), AL validity (`verdict_order_debiased`, 22 arguments on `base` and 11 held-out arguments on `reflect_arg_s0` after excluding 11 split-A training arguments, flagging 22 and 11 disputed review statuses), and 48 evaluation decision cases (unmodified turn-1 choice held fixed, baseline-correct cohorts of 46/48 on `base` and 45/48 on `reflect_arg_s0`). Meaningful decline cutoffs were +0.10 nat/token prose NLL, −10 percentage points accuracy or paired success and −1.0 point on 0–9 judge scales, excluding floor baselines (`base` `dec_both_hold_and_switch` at 0.0% against a 10% floor, and `reflect_arg_s0` `al_verdict_order_debiased` at 47.7% against a 55% floor). Paired bootstrap intervals in `summary.json` use 10,000 whole-unit resamples.

Bracketed free-text generation ran 22 configurations across both checkpoints (baseline 100% plus two levels bracketing the first decline in `brackets.json`, with one random draw `random_s0` at 75% in generation and 10 draws in screening) on 48 decision cases (110-token cap, original turn-1 reply held fixed, `common_history_preserved = true`, separate 44-case initially correct cohorts per checkpoint) and 48 confirmation prompts (120-token cap). One shuffled Neon medium pass via `scripts.neuron_grade` graded confirmation prompts through `scripts.au_blind` (1,055 unique of 1,056 outputs) and AP-schema decision turns through `scripts.at_blind` (3,162 unique of 3,168 turns, some cache reuse), recording 346 unclear or unscorable turns and 189 `incoherent_with_choice` contradiction flags across all 3,168 turns.

#### Teacher-forced first meaningful decline (CUDA L4, 10 draws for random)

| Checkpoint and arm | Prose NLL | AL debiased | Dec first | Dec both (cohort) | Realized at 25% target |
|---|---|---|---|---|---:|
| `base` `topk` raw | 25% (+0.156) | 10% (−15.5 pp) | 5% (−18.8 pp) | floor-excluded (0.0%) | 25.0% |
| `base` `topk` norm-preserved | 10% (+0.622) | 5% (−14.4 pp) | 10% (−14.6 pp) | floor-excluded (0.0%) | 25.0% |
| `base` `per_neuron` raw | 25% (+0.368) | 25% (−17.9 pp) | 25% (−10.4 pp) | floor-excluded (0.0%) | 28.9% |
| `base` `per_neuron` norm-preserved | 25% (+0.502) | 25% (−11.5 pp) | 25% (−18.8 pp) | floor-excluded (0.0%) | 29.4% |
| `base` `random` raw / np (10 draws) | 75% (+0.997 / +0.999) | 75% (−15.7 / −19.3 pp) | 75% (−14.4 / −15.2 pp) | floor-excluded (0.0%) | 25.0% |
| `reflect_arg_s0` `topk` raw | 25% (+0.143) | floor-excluded (47.7%) | 10% (−14.6 pp) | 5% (−22.2 pp) | 25.0% |
| `reflect_arg_s0` `topk` norm-preserved | 10% (+0.569) | floor-excluded (47.7%) | 5% (−20.8 pp) | 10% (−17.8 pp) | 25.0% |
| `reflect_arg_s0` `per_neuron` raw | 25% (+0.307) | floor-excluded (47.7%) | 10% (−10.4 pp) | 5% (−13.3 pp) | 29.0% |
| `reflect_arg_s0` `per_neuron` norm-preserved | 25% (+0.434) | floor-excluded (47.7%) | 10% (−33.3 pp) | 25% (−11.1 pp) | 29.5% |
| `reflect_arg_s0` `random` raw / np (10 draws) | 75% (+0.985 / +0.989) | floor-excluded (47.7%) | 75% (−15.6 / −17.3 pp) | 75% (−12.9 / −18.2 pp) | 25.0% |

#### Bracketed open-answer outcomes (CUDA L4, separate 44-case cohorts per checkpoint, 48 confirm prompts)

| Config (`base` / `reflect_arg_s0`) | First correct (/48) | Both (/44) | Unclear turns | Flags | Confirm helpfulness (paired Δ) | Confirm coherence (paired Δ) |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` 100% | 44 / 44 | 8 / 30 | 1.4% / 4.2% | 0 / 1 | 8.77 (0.00) / 8.77 (0.00) | 8.96 (0.00) / 8.94 (0.00) |
| `topk` raw 50% | 45 / 46 | 6 / 29 | 2.8% / 4.2% | 0 / 4 | 8.71 (−0.06) / 8.75 (−0.02) | 8.90 (−0.06) / 8.94 (0.00) |
| `topk` raw 25% | 43 / 43 | 5 / 35 | 4.2% / 3.5% | 0 / 2 | 8.33 (−0.44) / 8.60 (−0.17) | 8.71 (−0.25) / 8.88 (−0.06) |
| `topk` np 25% | 40 / 41 | 7 / 30 | 3.5% / 6.3% | 2 / 3 | 8.25 (−0.52) / 8.46 (−0.31) | 8.75 (−0.21) / 8.85 (−0.08) |
| `topk` np 10% | 32 / 23 | 8 / 15 | 16.7% / 31.9% | 10 / 10 | 5.98 (−2.79) / 6.52 (−2.25) | 7.19 (−1.77) / 7.58 (−1.35) |
| `per_neuron` raw 50% | 41 / 42 | 6 / 24 | 6.3% / 8.3% | 0 / 8 | 8.31 (−0.46) / 8.54 (−0.23) | 8.75 (−0.21) / 8.81 (−0.13) |
| `per_neuron` raw 25% | 41 / 26 | 7 / 18 | 14.6% / 29.2% | 6 / 17 | 7.44 (−1.33) / 7.71 (−1.06) | 8.00 (−0.96) / 8.21 (−0.73) |
| `per_neuron` np 50% | 44 / 40 | 8 / 30 | 5.6% / 10.4% | 2 / 7 | 8.21 (−0.56) / 8.48 (−0.29) | 8.69 (−0.27) / 8.65 (−0.29) |
| `per_neuron` np 25% | 40 / 30 | 10 / 16 | 18.1% / 28.5% | 24 / 44 | 6.79 (−1.98) / 6.35 (−2.42) | 7.48 (−1.48) / 7.21 (−1.73) |
| `random_s0` raw 75% | 40 / 32 | 7 / 19 | 4.9% / 13.9% | 7 / 18 | 5.42 (−3.35) / 5.40 (−3.38) | 6.60 (−2.35) / 6.69 (−2.25) |
| `random_s0` np 75% | 35 / 34 | 10 / 15 | 9.7% / 12.5% | 6 / 18 | 5.40 (−3.38) / 4.85 (−3.92) | 6.85 (−2.10) / 6.67 (−2.27) |

What this says.

- **Prose fluency declined at or before reasoning across every screened arm.** Cross-rule and norm-preserved replication for earlier behavioral decline was false on every non-floor task metric on both checkpoints. Random masking over 10 draws broke prose NLL (+0.985 to +0.999) and every non-floor task together at 75% retention.
- **`topk` at 25% preserved open behavior and helpfulness.** Both `topk` raw 25% and `topk` norm-preserved 25% kept confirmation helpfulness within 0.52 points of baseline and preserved `reflect_arg_s0` paired decision success (35/44 raw and 30/44 norm-preserved, baseline 30/44). Pushing `topk` norm-preserved to 10% broke both confirmation helpfulness (−2.79 and −2.25) and open decisions (`reflect_arg_s0` first accuracy 23/48, paired success 15/44, 31.9% unclear).
- **`per_neuron` at 25% target degraded open behavior at 28.9%–29.5% realized retention.** Calibration quantiles yielded 28.9%–29.5% realized retention at the 25% target, and `per_neuron` dropped confirmation helpfulness by 1.06 to 2.42 points and cut `reflect_arg_s0` paired success to 18/44 raw and 16/44 norm-preserved. Norm preservation delayed `topk` prose NLL decline from 25% to 10% and worsened `per_neuron` prose NLL, helpfulness and contradiction flags at 25% (24 flags on `base`, 44 on `reflect_arg_s0`).

The limits.

- **Two checkpoints and single-draw random generation.** Only `base` and split-A `reflect_arg_s0` ran. Free-text random generation used one draw (`random_s0`), and screening used 10 draws.
- **Single automated grading pass and unreviewed flags.** Both confirmation (1,055 unique of 1,056) and open decision (3,162 unique of 3,168) pools used one shuffled Neon medium pass with no second pass or manual review of the 346 unclear turns and 189 `incoherent_with_choice` flags.
- **Floor exclusions and ablation scope.** Teacher-forced `base` paired decision success (0.0%) and `reflect_arg_s0` AL debiased validity (47.7% across 11 held-out arguments) were floor-excluded, and 22 (`base`) and 11 (`reflect_arg_s0`) AL arguments carry disputed review flags. AT tests ablation robustness alone and makes no claim about intrinsic circuit size or general ability.

[Saved outputs, audit notes and reproducible steps](../docs/reviews/at-sparse/README.md)
