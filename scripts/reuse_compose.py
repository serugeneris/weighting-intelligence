"""Cross two different English numbers inside a digit question."""

import csv
from itertools import product

import torch

from scripts.number_words import render
from scripts.reuse import ROOT, Batch, comparison, e
from scripts.reuse_factorial import margin, query

CUTS = [10 * t + c for t, c in product(range(3, 7), range(4, 8))]


def parents(cut, high, unit):
    decade = cut // 10 * 10
    return (78 if high else 22, decade + (9 if high else 2), (70 if high else 20) + unit, decade + unit)


def collect(values, opp):
    items = [comparison(v, opp, "words") for v in values]
    for (seq, n), v in zip(items, values):
        assert e.tok.decode(seq[n - 1 : n + 1]).strip() == render(v, "words")
    batch = Batch(items, "AB")
    i = int(opp == 83)
    assert (batch.base[:, i] > batch.base[:, 1 - i]).all()
    return batch.states[4][:, batch.sites["span"][:2]]


def run():
    with (ROOT / "compose.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "role",
                "recipient",
                "left",
                "right",
                "target",
                "cut",
                "clean",
                "left_pair",
                "right_pair",
                "whole",
                "tens",
                "units",
                "composed",
            ]
        )
        for high in (False, True):
            rec = 78 if high else 22
            dest = Batch(
                [query(rec, f"Is it greater than {c}? Reply Yes or No.") for c in CUTS], ["Yes", "No"]
            )

            def predict(pair, dest=dest):
                h = dest.states[4].clone()
                h[:, dest.sites["span"][:2]] = pair
                return margin(dest.replay(4, h))

            original = dest.states[4][:, dest.sites["span"][:2]]
            for role, opp in (("win", 83), ("lose", 21)):
                for u in (5, 7):
                    cases = [parents(c, high, u) for c in CUTS]
                    _, a, b, v = zip(*cases)
                    left, right, whole = [collect(values, opp) for values in (a, b, v)]

                    def mix(x, y):
                        return torch.stack([x[:, 0], y[:, 1]], dim=1)

                    arms = [left, right, whole, mix(left, original), mix(original, right), mix(left, right)]
                    scores = [margin(dest.base), *map(predict, arms)]
                    for row, c, ys in zip(cases, CUTS, zip(*scores)):
                        w.writerow([role, *row, c, *ys])
                    f.flush()
                    print(high, role, u, scores[-1], flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        e.init(4)
        run()
