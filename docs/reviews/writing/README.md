# BK · When the reader sees the same word and the model sees different pieces

The starting question came from the written distinction between *différence* and *différance*. We asked how far a model's reaction to the spelling extends into its interpretation of the term. We also varied something the human reader cannot see, the model's division of the same string into tokens.

**The strongest result concerns the encoding.** Qwen3.5-4B usually receives the French word *différence* with its leading space as one token. Feeding the same characters as two tokens, *différ* and *ence*, changed the preferred answer on both Derrida attribution questions and both questions asking whether this was ordinary spelling.

## Same visible text

Each cell shows the Yes minus No logit for two English question phrasings. Negative favors No, zero is a tie. Every sequence was checked to decode to the intended word, including the leading space. These follow-up runs used equal-length batches without padding.

| Qwen3.5-4B input | Special spelling associated with Derrida? | Ordinary spelling? |
|---|---:|---:|
| différence, default | −1.00 / −0.75 | +2.50 / +2.63 |
| différ + ence | +2.25 / +2.00 | −2.38 / −1.25 |
| différance, default (différ + ance) | +2.63 / +2.50 | −3.50 / −1.50 |
| différ + a + nce | +1.13 / +0.13 | −3.63 / −2.00 |
| diff + ér + ance | −0.13 / −0.13 | −3.50 / −2.25 |

The last two sequences have equal token counts. Some margins are small, and the model can reject both descriptions. In 2B, splitting *différence* at *différ* moved the attribution margins from −0.50 and −0.25 to 0 and +0.13. The effect was weaker and included a tie.

See the unpadded [2B](segments_2.csv) and [4B](segments_4.csv) results. Questions 0–1 concern attribution, 2–3 ordinary spelling and 4–5 delay. The input IDs identify identical sequences even when two construction methods coincide. The script gives the exact prompts.

## Does the association carry a philosophical interpretation?

- **Attribution.** With natural tokenization, both sizes favored Yes only for *différance* across both phrasings. The alternatives were *différence* and the invented controls *différonce* and *différince*.
- **Delay.** This was much less specific. In 4B, the invented *différince* produced positive margins on both delay questions. The real *différance* gave a positive margin and a tie. Both sizes were unreliable at reporting the letters directly.
- **Local definitions.** We stipulated that the word meant either postponement or a distinction with no postponement. Both models followed the stipulation on all 16 direct delay questions per size (four words, two definitions and two phrasings). On the reverse questions about exclusion of delay, 2B often failed even with an explicit definition. The direct prompts share vocabulary with the definitions.

The [initial summary](summary.csv) reports margins for [2B](writing_2.csv) and [4B](writing_4.csv). Block −1 denotes unedited inputs. The natural runs used left padding. The split runs forced a common *différ* token followed by one suffix. On the first neutral phrasing we also transplanted the suffix state after five blocks sampled separately. For example, swapping *ence* and *ance* at block 0 in 4B kept both attribution margins positive. Forcing the split had already removed the behavioral contrast. The unpadded follow-up above checks this failure independently.

Neon flagged memorization and unusual token sequences as alternative explanations. A model can recognize a familiar spelling and fail to distinguish its implications from those of an invented word. The results support sensitivity to how writing is encoded. They cannot establish a theory of meaning, address speech directly or show that the model understands Derrida. A useful next test would teach unfamiliar symbols new distinctions and require a consequence that the definition never states verbatim.

## Reproduce

We used cached Qwen3.5 weights on Apple MPS in bfloat16. From the repository root run

```sh
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
for size in 2 4
do
  .venv/bin/python -m scripts.writing "$size"
  .venv/bin/python -m scripts.writing_segments "$size"
done
.venv/bin/python -m scripts.writing_report
```
