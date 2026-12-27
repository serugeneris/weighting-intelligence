"""Counterbalance two conflicting notations with matched labels."""

import csv
from itertools import product

import torch

from scripts.reuse import Batch, e
from scripts.reuse_order import ROOT
from scripts.reuse_translate import CUTS, END, VALUES, margin, render, spell


def run():
    with (ROOT / "conflict.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["lang", "order", "agreement", "v", "digit", "cut", "margin"])
        for lang, order, agreement in product(
            ("de", "en"), ("words_first", "digits_first"), ("same", "different")
        ):
            for cuts in (CUTS[:3], CUTS[3:]):
                seq = []
                rows = []
                for v, c in product(VALUES, cuts):
                    d = v if agreement == "same" else (v + 40 if v < 50 else v - 40)
                    word = spell(v) if lang == "de" else render(v, "words")
                    lines = [f"Words: {word}", f"Digits: {d}"]
                    if order == "digits_first":
                        lines.reverse()
                    text = "\n".join(lines)
                    ids = e.ids(
                        f"<|im_start|>user\n{text}\nIs it greater than {c}? Reply Yes or No.\nAnswer:"
                        + END
                        + "Answer:"
                    )
                    seq.append((ids, len(ids) - 2))
                    rows.append([lang, order, agreement, v, d, c])
                for row, s in zip(rows, margin(Batch(seq, ["Yes", "No"]).base)):
                    w.writerow([*row, s])
            print(lang, order, agreement, flush=True)
            f.flush()


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        e.init(4)
        run()
