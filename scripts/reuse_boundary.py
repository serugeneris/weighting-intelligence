"""Trace when recombination first breaks for 35 and 37."""

import csv
from itertools import product

import torch

from scripts.reuse import ROOT, Batch, comparison, e
from scripts.reuse_compose import parents
from scripts.reuse_factorial import margin, query


def run(reverse_recipient=False):
    cases = [
        (opp, 30 + u - i, *parents(30, high, u))
        for opp, high, u, i in product((83, 21), (False, True), (5, 7), (0, 1))
    ]
    if reverse_recipient:
        cases = [(opp, cut, 100 - rec, *other) for opp, cut, rec, *other in cases]
    filename = "recipient.csv" if reverse_recipient else "boundary.csv"
    dest = Batch(
        [query(rec, f"Is it greater than {cut}? Reply Yes or No.") for _, cut, rec, *_ in cases],
        ["Yes", "No"],
    )
    with (ROOT / filename).open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "source",
                "block",
                "opp",
                "cut",
                "recipient",
                "left",
                "right",
                "target",
                "whole",
                "cross",
                "reverse",
            ]
        )
        for fmt in ("digits", "words"):
            donors = [Batch([comparison(row[j], row[0], fmt) for row in cases], "AB") for j in (3, 4, 5)]
            for k in range(5):
                left, right, whole = [d.states[k][:, d.sites["span"][:2]] for d in donors]
                scores = []
                for pair in (
                    whole,
                    torch.stack([left[:, 0], right[:, 1]], 1),
                    torch.stack([right[:, 0], left[:, 1]], 1),
                ):
                    h = dest.states[k].clone()
                    h[:, dest.sites["span"][:2]] = pair
                    scores.append(margin(dest.replay(k, h)))
                for row, ys in zip(cases, zip(*scores)):
                    w.writerow([fmt, k, *row, *ys])
                f.flush()
                print(fmt, k, flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        e.init(4)
        run()
        run(True)
