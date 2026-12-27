# BI · Does the way a number is written change what the model can do with it?

For 84, English says **eighty-four**. German says **vierundachtzig**, literally four-and-eighty. Qwen3.5-4B sometimes rendered that as 48. The order of the parts is a plausible contributor, alongside language familiarity and tokenization. The tests below cannot separate them.

## Writing an intermediate answer

We used eight numbers (42, 44, 47, 48, 82, 84, 87, 88) with five thresholds (43, 46, 60, 83, 86). For each comparison we scored the next-token Yes versus No margin. A tie is a miss. Results come from [paired trials](translation.csv).

| Input to the comparison | Correct / 40 |
|---|---:|
| German word | 28 |
| German word with a blank Digits line | 32 |
| German word with the model's own digits | 35 |
| Model's own digits alone | 35 |
| German word with supplied correct digits | 40 |
| English word alone | 40 |
| Correct digits alone | 40 |

A separate call asked for the two digits before the model saw a threshold. Both steps chose the top token over the full vocabulary in all eight cases. We read only two digits. Five conversions were correct. It rendered 82 as 48, 84 as 48 and 87 as 78. Those three errors cost only five of forty comparisons when using the generated digits alone because several thresholds give the same answer for different numbers.

The model can benefit from seeing an intermediate expression that it generated. Part of the gain also appeared with an empty field. This intervention changes the visible prompt and does not establish that the model translates internally. A [place-value reminder](clue.csv) gave 32/40 directly, versus 30/40 with a reminder about spelling. Neither changed the generated numerals.

## Which expression guides the answer when they disagree?

We paired a word with digits 40 higher or lower, preserving the units. Of 40 questions, 24 yield different answers depending on which expression is used. There is no uniquely correct answer to a contradictory prompt. Counts show **how often the answer followed the word**.

| Matched labels | German / 24 | English / 24 | German / 15 | English / 15 |
|---|---:|---:|---:|---:|
| Words first | 1 | 15 | 1 | 7 |
| Digits first | 7 | 7 | 7 | 2 |

The last two columns use the same 15 items where the German word alone gave the correct answer. This selected subset is descriptive. With consistent expressions, all four conditions scored 40/40. See [trials](conflict.csv) and [counts](conflict_summary.csv).

The first version labeled the word “Number” and put “Digits” second. German followed the word 2/24 times and English 20/24 with one tie. Neon suggested testing English with the same misleading digits. Changing the labels to “Words” and “Digits” and switching line order showed how sensitive that contrast is to presentation. The wrong-digit arms in [the first run](translation.csv) and [the controls](clue.csv) retain the original wording. The latter file's rule prefix identifies the run group. The wrong-digit prompts themselves carried no hint.

## Hidden-state tests and their limits

We tried to break the convenient two-token alignment of the [English pilot](../reuse/README.md). German 42, 47, 82 and 87 split into a units root, und, a tens root and zig. We copied the two root states into the digit positions of 11 or 99 in either order. We required the answers at four thresholds to match the value or its reversal exactly. For 42 the cuts were 41, 42, 23 and 24. Only 42 passed cleanly in German. At block 0, English and digit transplants passed 8/8 each, German roots in either order passed zero. The German procedure also drops the connecting and ending tokens. The weak baseline prevents a conclusion about how the model binds place value. See [scores](scores.csv) and [summary](summary.csv).

A [within-language control](roots.csv) varied the roots for 44, 48, 84 and 88 against 46, 60 and 86. Clean German scored 9/12, English and digits 12/12. After block 0, exchanging just the tens or just the units gave the intended target answer in 9/12 German cases for each edit and 12/12 in the other forms. All four [alternate frames](frames.csv), including German questions, gave 10/12.

These small follow-ups were chosen after inspecting earlier failures. Repeated prompts share the same numbers. A useful replication would match baseline fluency across languages, vary token count independently of word order and test a second model before attributing the differences to German inversion.

## Reproduce

Cached Qwen3.5-4B weights, bfloat16 on local Apple MPS. From the repository root run

```sh
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
for stage in order order_report roots german translate clue conflict conflict_report
do
  .venv/bin/python -m "scripts.reuse_${stage}" || break
done
.venv/bin/python -m pytest -q tests/test_reuse_order.py
```
