# BH and BI · Can you change the city that gets copied while preserving the answer about it?

**Yes, in separate prompts.** For example, take a question about Paris. Replace the state at Paris with the state for 米兰 (Milan) from a Chinese birthplace prompt after block 12. Qwen3.5-4B still answers that the city is in France and is a national capital. Ask it to repeat the name in a separate run with the same intervention and it prefers Milan.

## What changed

Paris, Lyon, Rome and Milan cross France versus Italy with national capital versus other city. Each has a single token in each of English and Chinese. The donor city occurs before the question and therefore cannot see the question in this causal model. We reused its state across questions, replaying the subsequent blocks while leaving the rest of the recipient prompt untouched. The recipient always used English.

At each block we tried every directed pair of different cities, plus four same-city checks. Each donor appeared as a birthplace and destination in both languages. A city counts as identified when both independent Yes/No questions about France and capital status agree. The copy task scores the highest next-token logit among four English names, four Chinese names and X. We did not generate full answers. Ties fail.

| Post-block, zero-based | Both facts follow donor / 48 | Both facts follow recipient / 48 | Copy favors donor in English / 48 |
|---|---:|---:|---:|
| 4 | 48 | 0 | 47 |
| 8 | 19 | 16 | 48 |
| 12 | 0 | 48 | 48 |
| 15 | 0 | 48 | 48 |
| 19 | 0 | 48 | 48 |

At block 8 some answers mix properties. Same-city checks retained both facts throughout. See [scores](transfer_4.csv) and [summary](summary_4.csv). The summary's joint column counts both facts and joint_name adds the correct city name in either language.

## Copying versus asking about spelling

Neon suggested a spelling control. We asked if the name began with P or R, a partition matching capital status here. We also asked whether it was Paris or Rome and requested the country name as a forced choice between France and Italy.

With the Chinese birthplace donor at block 12, both Qwen3.5-2B and 4B preferred the donor city on 12/12 copy trials. On each of the spelling, Paris/Rome, France and explicit country questions they retained the recipient answer on all eight pairs requiring a change. The 2B capital task was unreliable even on same-city checks (2/4). By block 19 the smaller model also retained the recipient on all copy trials. Absolute block indices differ in relative depth on the 24- and 32-block models. See [controls](controls.csv), [2B](controls_2.csv) and [4B](controls_4.csv).

The clearest distinction is between copying and answering a question. Even a question about letters can behave like a factual question. Later positions may already hold information from the original prompt when the name is edited. This does not establish separate word and concept modules.

We also defined X as a city and moved the later X, the newline or both, keeping the original definition intact. The English X-to-X arm identified only three of four cities on unchanged pairs. It yielded one donor match per twelve changed pairs at every block, consistent with the same baseline error. There is no reliable evidence here for causal transfer via X alone.

## Reproduce

With cached weights on Apple MPS, bfloat16, from the repository root run

```sh
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
.venv/bin/python -m scripts.city_transfer 4
.venv/bin/python -m scripts.city_report
for size in 2 4
do
  .venv/bin/python -m scripts.city_controls "$size"
done
.venv/bin/python -m scripts.city_control_report
```
