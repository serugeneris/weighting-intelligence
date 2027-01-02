# Language and thought experiments by question

[← Findings, part 8](../../findings/8-language-and-thought.md)

The first group contains eight pilots. Groups 2–6 follow up on AW and AY. Later studies extend the question beyond numbers. Read the groups in order for the full argument. Each report links to its data and methods.

| Group | What we learned | Reports |
|---|---|---|
| 1. Language and presentation | Substituting a foreign adjective could reverse choices early. Changing the presentation also affected performance. | [AV–BC pilots](av-bc/README.md) and [plans](../plans/language-thought.md) |
| 2. Where the comparison rule travels | Later prompt positions became influential, including the second colon before the second value arrived. | [AW/AY tracing](aw-ay/README.md) and [colon controls](colon/README.md) |
| 3. Choice and expression | By block 19 the original number positions could be replaced without flipping choices. A winning-position signal could be changed while units digits remained readable. | [Judgment timing](judgment/README.md) and [choice versus digits](residue/README.md) |
| 4. Number identity and role | Cross-notation matching depended on whether the number won. Learned transformations recovered some of that identity across roles. Familiar digit structure mattered. | [Words and related papers](number-words/README.md) and [role separation](role/README.md) |
| 5. Numerical reuse | Early English number states steered digit questions. Combining parts from different numbers became less reliable after the first block. | [BD and BE](reuse/README.md) |
| 6. Language and word order | Writing intermediate digits helped German comparisons. Conflicting words and digits exposed sensitivity to line order. | [BI pilot](order/README.md) |
| 7. Cities across roles and languages | A city substitution could change copying while earlier information still guided factual and spelling answers. Two model sizes showed related city similarities. | [BH, BI and BJ](cities/README.md) |
| 8. Written distinctions | Token boundaries changed attribution for identical text. Recognition of a spelling did not guarantee reliable interpretation. | [BK](writing/README.md) |
| 9. New symbolic relations | Writing an intermediate symbol supported two successive lookups. Transfer at the next arrow was sensitive to name alignment. | [BL](chains/README.md) |
| 10. Translation between symbol sets | Written translations supported another lookup. Moving the pre-answer state alone did not reliably transfer the result. | [BM](dictionary/README.md) |
| 11. Bypassing the written step | A transformed prediction state supported a second lookup without emitting a token. The recipient could still match against three visible labels. | [BN](bypass/README.md) |
| 12. Competing labels | Increasing the number of random alternatives had little effect. Similar alternatives reduced transfer. | [BO](competition/README.md) |
| 13. Generalizing roles | Matching persisted with both digit positions held out. Retrieval was weak for station IDs that could be ignored. | [BF and BG](role-generalization/README.md) |
| 14. Unwritten numbers | A learned conversion from number words supported fresh comparisons without visible candidates. Transfer from sums was unreliable on close comparisons. | [BP](unwritten/README.md) |

These studies use small repeated sets on Qwen3.5-4B and, in groups 7–11, Qwen3.5-2B. They distinguish what an external decoder can recover from what a model intervention actually changes. In BP a supervised map let a second prompt use numerical information from the answer cue for fresh comparisons. Whether the model does this unaided remains open.
