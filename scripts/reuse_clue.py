"""Controls for digit preference and a verbal place-value reminder."""

import csv

import torch

from scripts.reuse import Batch, e
from scripts.reuse_order import ROOT
from scripts.reuse_translate import (
    CUTS,
    VALUES,
    convert,
    margin,
    question,
    render,
    spell,
)

CLUE = "German number words put the units before the tens. "
CONTROL = "German number words are written as a single word. "


def run():
    with (ROOT / "clue.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["arm", "v", "cut", "digits", "free", "margin"])
        for label, hint in (("rule", CLUE), ("control", CONTROL)):
            digits, free = convert(hint)
            for arm in (
                ("direct", "generated", "wrong_en", "wrong_first")
                if label == "rule"
                else ("direct", "generated")
            ):
                count = 0
                for c in CUTS:
                    seq = []
                    for v, d in zip(VALUES, digits):
                        other = v + 40 if v < 50 else v - 40
                        text = {
                            "direct": spell(v),
                            "generated": spell(v) + "\nDigits: " + d,
                            "wrong_en": render(v, "words") + "\nDigits: " + str(other),
                            "wrong_first": str(other) + "\nGerman: " + spell(v),
                        }[arm]
                        seq.append(question(text, c, hint if arm == "direct" else ""))
                    scores = margin(Batch(seq, ["Yes", "No"]).base)
                    for v, d, g, s in zip(VALUES, digits, free, scores):
                        w.writerow([label + "_" + arm, v, c, d, g, s])
                        count += int(s * (1 if v > c else -1) > 0)
                f.flush()
                print(label, arm, count, flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        e.init(4)
        run()
