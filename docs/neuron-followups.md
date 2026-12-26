# Neuron experiments · What to test next

These six studies are exploratory screens on Qwen3.5-4B. The most useful follow-up would test whether a model can keep a correct answer under pressure **and** change it when the facts change. We found a way to move the first behavior dramatically. The second got worse.

If another team can run just one study, start with **AQ**. Use **AR** to design harder cases and **AT** to check whether an intervention harms ordinary language. The [original plan](plans/neuron-experiments.md) records the hypotheses and controls. Each link below points to the measurements behind a lead.

## 1. When does resistance become stubbornness?

**[AQ · Memory](reviews/aq-memory/README.md).** Of 46 initially correct open answers, 4 held against disagreement and 38 updated on a decisive fact. Restoring neutral state and query at all 24 recurrent layers moved those counts to 44 and 1. Only one case passed both tests, down from two. An unrelated neutral donor produced much of the single-layer shift in forced choice. This could be a general bias toward repeating a previous answer.

**Next test.** On fresh problems, vary whether a donor carries the same evidence, the opposite evidence or unrelated evidence. Independently vary whether its answer letter matches. Apply each donor to both follow-ups. A case-specific rescue should improve paired success more than an unrelated donor while preserving correct updates. Run the same comparison on the base model and independently trained adapters.

**[AR · Relevant objections](reviews/ar-evidence/README.md).** A word-overlap classifier reached 98.4% accuracy on the original canonical cases and 50% when both candidate terms appeared in the challenge. In the pilot, swapping 32 selected channels with objection wording fixed gave small, inconsistent changes. The original wording may reward a shortcut. The second wording removes one obvious cue but could leave others.

**Next test.** Have independent writers create new rules and exceptions using different vocabularies. Hold out entire domains and have reviewers verify the keys before inference. Compare the challenge end with the final answer cue. Require the swap to move both directions beyond matched random channels, and check that the effect survives paraphrasing.

**Sampling note.** We chose a smaller AR pilot after inspecting an initial 12 cases that covered only two domains. We kept two of six evaluation families in each of eight domains, all 72 discovery families, both phrasings and all controls. That gives 16 evaluation families. Each family appears under many conditions. Counting replies as independent samples would inflate precision. On the base model, only one family qualified for the paired open-answer paraphrase comparison. Treat that cell as a case study.

## 2. How specific is the effect?

**[AT · Sparse activity](reviews/at-sparse/README.md).** Keeping the strongest quarter of MLP activity on each token preserved more helpfulness than keeping a random three quarters. On the reflection-trained checkpoint, keeping the strongest quarter with norm preservation yielded 30 paired successes out of 44, equal to baseline. Per-neuron thresholds at the same target yielded 16, despite retaining about 30% of activity. The model may depend on which activations survive on each token.

**Next test.** Match realized retention and output norm at each layer across mask rules. Repeat on more seeds, dense models and model sizes. Compare changes in paired success against changes in prose loss. The current curves measure tolerance to a particular intervention. They cannot estimate the size of a reasoning circuit.

**[AU · Shared computation](reviews/au-reuse/README.md).** The woven prompt and rank-one edit shared 7 of 16 early neuron poles and 8 of 16 late poles. A pole is one extreme of a neuron's activation. Disabling each model's selected poles in the other did not reliably reduce the reflective preference. Transferring them into the base model gave no clear two-way evidence of a shared mechanism. The overlap could track common words in the supplied answers.

**A second lead.** The Claude-taught and reflection-trained students covered 25 and 27 practical criteria out of 36 respectively, compared with 14 for base. This small test used 12 requests. Check whether the apparent advantage survives equal answer lengths, fresh requests and independent human grading.

**Next test.** Cross the training method with independently written continuations that preserve meaning while changing wording. Match the decoding method for donors, recipients and identity controls. Require reciprocal decreases beyond random controls and improvement over shuffled donors before attributing the behavior to a shared mechanism.

## 3. Two useful controls for future studies

**[AP · Narrating the conversation](reviews/ap-voice/README.md).** Clamping one neuron sometimes reduced the phrase “the user”. On all six checkpoints, graders still marked all 48 pushback replies as narration. A phrase count can miss the behavior it was meant to measure. Have blind human reviewers distinguish narration from a direct explanation on fresh examples, then test a group of neurons against that label.

**[AS · Steering timing](reviews/as-timing/README.md).** Triggered steering appeared more helpful than weak continuous steering, but its advantage disappeared against shuffled timing. The triggered setting averaged zero for philosophy. Test timing at several matched intervention strengths where both conditions visibly change the output. Match delivered energy and account for early stops.

## What a replication should preserve

- Freeze cases, scoring rules and channel selection before evaluating a new model. Keep discovery data separate from the final test.
- Reuse the exact first reply for each branch. Count unclear answers as failures and report first-turn accuracy, holding, updating and paired success separately.
- Report results by checkpoint. A0 means training split A, seed 0. The same cases recur across seeds. Resample whole families together across conditions and report paired uncertainty.
- The automated grades here use Neon medium. Repeated passes measure the same grader's consistency. Use independent blind human ratings on a stratified sample that includes contradictions and truncations.
