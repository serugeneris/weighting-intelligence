# AV–BC · Can you move a rule without moving its words?

Eight local pilots on Qwen3.5. **The model can use a foreign adjective to reverse a decision. We still have no evidence here that it moved a reasoning process independently of a word.** The second clue is about the test itself. Merely exchanging the order of two fields can turn an apparent failure to follow a rule into an apparent success.

[Plans and rationale](../../plans/language-thought.md) · [All conditions](summary.csv) · [Candidate scores](scores.csv) · [Original puzzles](puzzles.json) · [Runner](../../../scripts/exp_av_bc.py)

## AW and AY · What crossed the language boundary?

Example from the follow-up. Qwen sees “Choose the smaller number” followed by A = 93 and B = 83. Before either number is available to the donor, take its state on the Spanish adjective *mayor* and replace the English adjective's state. Score A versus B. Switching to A would be consistent with asking for the larger number. The control uses *menor*.

The first AW run used plain completions and got 24/48 strict wins for the 4B. With Qwen chat formatting, the same problems gave 48/48. Replacing only the five tokens of the shared task separator at layer 16 changed zero decisions. Replaying its own separator preserved all choices, with small numerical differences in scores. At the adjective itself, the first exploratory sweep changed 9/48 decisions at layer 8 with a same-language opposite and 0/48 across languages. That motivated testing earlier layers on **24 fresh pairs**, each asked for both smaller and larger.

| 4B intervention, fresh pairs | Choices reversed by opposite | Choices reversed by same meaning |
|---|---:|---:|
| Foreign adjective state after layer 0 | 48/48 | 0/48 |
| Layer 2 | 48/48 | 0/48 |
| Layer 4 | 48/48 | 0/48 |
| Layer 6 | 14/48 | 0/48 |
| Layer 8 | 1/48 | 0/48 |
| Literally insert the foreign adjective | 48/48 | 0/48 |

The last row is essential. “Choose the mayor number” works too. We found a site where word substitution works across languages. The loss of influence later could mean the instruction has already affected other positions. It does not locate the moment the model understands a rule.

**AY.** The initial ridge map between the 2B and 4B task separators failed to change any of 48 layer-16 choices, just like the native patch. We then fit a second map at the working adjective site, from 2B layer 3 to 4B layer 4. Both sizes answered 48/48 clean follow-up questions correctly. We used 92 single-token words in two frames each, withheld all six test adjectives, centered the states, fit a dual ridge regression with penalty 1% of the mean Gram diagonal and matched the average target norm. The six test words are smaller/larger, menor/mayor and petit/grand. The held-out map reversed 48/48 opposite decisions and preserved 48/48 same-meaning decisions. Fitting with the six adjectives included did just as well.

Across the 48 same and 48 opposite trials the held-out map followed the donor on 96/96. Nine maps shuffled at the word level (seeds 59–67, retaining the two frames together) ranged from 34 to 64/96. Ties count as failures. Crucially, using the 2B state after “It is” plus the adjective **without an instruction** also scored 96/96. The map carries a useful word-level signal. This test cannot establish that the models share reasoning machinery.

The effective vocabulary sample here is six adjectives on one binary comparison, reused across the numbers. Qwen models share a tokenizer and family. Broader claims about convergence need unrelated models, novel operations and training/test splits by semantic family. A high-value test would use exactly the same word under two different learned meanings and require transfer to follow its context. AX shows why establishing that the model understands both meanings must come first.

## BA and BB · Seeing a distinction and applying it

We used invented strings for both spelling and pronunciation. There was no audio. The inspiration was the gap between encountering a distinction in its original form and being told what it means. The tasks measure matching two fields, a much narrower ability than discovering a philosophical argument.

In the initial BA analogy, the model got 19/48 strict wins from a revealing example, 22/48 when the example left the rule ambiguous, 27/48 with the rule supplied and 19/48 with an independently reconstructed example. An ambiguous example has identical inputs for opposite keys by design. It cannot establish a hidden preference for the correct answer. BB replaced the separator of a neutral recipient using examples, explicit rules or answer labels. At layer 16 every condition gave 24/48. Even explicit rule donors failed, so a null result tells us little about transfer.

We then used 24 new families with labeled fields and separated identifying the criterion from applying it. For example, a judge declares two words with identical spelling and different pronunciations a match. Which property explains that? Can the model use it on a new pair? The example alone gave 37/48 strict wins identifying the property (five ties) and 24/48 applying it (one tie). Reversing the order of the two fields gave 24/48 and 31/48 respectively. The advantage is sensitive to presentation.

| Explicitly supplied rule | Spelling then sound | Sound then spelling |
|---|---:|---:|
| Identify the named criterion | 48/48 | 48/48 |
| Apply spelling | 2/24 | 22/24 |
| Apply sound | 24/24 | 12/24 |
| Succeed under both rules on the same family | 2/24 | 10/24 |

The order manipulation preserves the entries, labels and correct choices. It changes the field order throughout the test. This suggests sensitivity to which attribute appears last. Other effects of formatting and token position remain possible. Cross presentation order independently in the reference and the options before attributing this to recency.

## Other pilots

| Study | Observed result | What it permits |
|---|---|---|
| AV · Place clues | 24/24 correct localized country choices among four candidates. Changing the language and city to one in a different country at the separator changed 0/24 decisions at each tested layer. | Four countries recur across questions. This is a constrained one-hop version of AN. The separator may carry too little evidence. |
| AX · Remapped operators | With two symbols and reversed dictionaries, 48/96 clean and only 1/48 paired wins across the two directions. Expanded instructions gave 65/96 and 24/48 paired wins. | The first format failed the comprehension check. The expansion also changes syntax, so the improvement has several possible causes. |
| AZ · Diagram to text | All 48 image and 48 text trials correctly identified the red object's side. Opposite image and text separator patches each changed 0/48 choices at every tested layer. | Image recognition worked. Even the text control failed to move a decision. The image donor had not yet seen which color would be queried. |
| BC · Token boundaries | On 32 anagram pairs asked in both directions, hidden splits gave 32/64. The model chose A on all 64 trials and again on all 64 after swapping options. Real versus fake splits gave 35 versus 29 strict wins, then 32 versus 27 reversed. | Position dominates. Even directly counting marked groups gave only 35/64 and 40/64 against the displayed splits. No evidence here of reliable token introspection or spontaneous discovery. |

## Audit and reproduction

- Initial tests used layer 16 with 8 and 24 as sensitivity checks. The plain runs are under `raw/` in the score tables. We added chat formatting after the number task failed, leaving AV as a plain completion. The word swaps, earlier layers, extra map fits, expanded AX instructions, labeled BA trials and reversed layouts, group counting and option reversals were exploratory follow-ups. Fresh numbers and strings do not make reused templates independent replications.
- All 9,296 rows are **scoring events**. Each row compares the next-token logits of space-prefixed answer options. The unconstrained top token can differ. Keys and picks start at zero. Ties go to the first candidate in the raw pick and count as failures for strict wins. The summary gives wins against the original key even when a successful opposite swap should **lose** it. For a binary opposite swap, donor wins equal total minus original wins minus ties. AV instead has four ordered options (original and alternate country in the recipient language, then both in donor language). AV-source targets the second option. The paired column counts case and dictionary combinations correct under both directions. Direction 0/1 means smaller/larger, left/right, spelling/sound or fewer/more. BB uses a neutral recipient with keys assigned by the intended donor rule. BC-count uses the displayed grouping as truth.
- Word offsets come from the one token on which the opposite rules differ. The hook replaces the residual after the numbered decoder block, before either number. The AW suffix contains only numbers, labels and an English answer cue. The donor's language differs from the instruction, cycling through six ordered language pairs. In AX reversing the dictionary with an unchanged command flips the meaning. The grammar is a two-entry codebook. AZ uses 256-square synthetic RGB diagrams with matched colors and areas under reflection, 64 visual tokens each. BC pairs eight-letter anagrams differing by two tokenizer pieces. We verified segment boundaries inside the actual quoted strings. The two BA fields are synthetic written codes, not speech. Neither philosophical discovery nor multilingual literary translation was directly tested.
- Neon medium reviewed the design and the initial interpretation in five questions. It flagged shortcuts from position, surface form and donor salience. The later AY adjective check was added after that review. All numerical scores are from the local models. No generated reasoning, human grading, Colab runtime or API-based model grading was used.
- Local Apple GPU, bfloat16, Python 3.14, Torch 2.15.0, Transformers 5.22.1. Qwen3.5-2B snapshot `15852e8c16360a2fea060d615a32b45270f8a8fc` and Qwen3.5-4B `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`. Use those cached revisions. Other versions or devices may move near ties. Run from the repository root. The final command rewrites the archived tables from local outputs. The test below verifies the committed summary without weights.

```sh
set -e
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
for stage in donor text; do
  .venv/bin/python -m scripts.exp_av_bc "$stage" --raw
done
for stage in donor text vision forms localize checks early reverse small bridge controls; do
  .venv/bin/python -m scripts.exp_av_bc "$stage"
done
.venv/bin/python -m scripts.av_bc_report
.venv/bin/python -m pytest -q tests/test_av_bc.py
```
