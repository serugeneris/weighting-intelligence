"""Transfer a single final-position coordinate across formats."""

import csv
from itertools import product

import torch
from torch.nn.functional import normalize

from scripts.number_words import ROOT, TRAIN, Batch, e, key

PAIRS = [(35, 54), (31, 69), (34, 41), (39, 45), (44, 59), (49, 51), (55, 61), (64, 65)]
FORMATS = ("digits", "words")
BLOCKS = (18, 19, 20, 27)


def rows_for(pairs):
    return [(d, *pair[:: (-1 if rev else 1)]) for pair in pairs for rev, d in product(range(2), repeat=2)]


def process():
    train = rows_for(TRAIN)
    test = rows_for(PAIRS)
    signs = torch.tensor([1 - 2 * key(*row) for row in train])
    trained = {}
    for fmt in FORMATS:
        b = Batch(train, fmt)
        assert ((b.base[:, 0] - b.base[:, 1]) * signs > 0).all()
        for k in BLOCKS:
            trained[fmt, k] = b.h[k][:, -1].cpu().float()
        del b
    with (ROOT / "choice.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["recipient", "donor", "block", "a", "b", "rule", "arm", "clean", "donor_clean", "margin"])
        for start in (0, 16):
            rows = test[start : start + 16]
            batches = {fmt: Batch(rows, fmt) for fmt in FORMATS}
            for fmt, k in product(FORMATS, BLOCKS):
                b = batches[fmt]
                target = b.h[k][:, -1].cpu().float()
                axis = normalize((trained[fmt, k] * signs[:, None]).mean(0), dim=0)
                for source in FORMATS:
                    other = batches[source]
                    coord = (other.h[k][:, -1].cpu().float() - trained[source, k].mean(0)) @ axis
                    coord += trained[fmt, k].mean(0) @ axis
                    for name, mask in (("same", 0), ("rule", 1), ("order", 2)):
                        ids = [i ^ mask for i in range(len(rows))]
                        h = b.h[k].clone()
                        h[:, -1] = (target + (coord[ids] - target @ axis)[:, None] * axis).to(h)
                        scores = b.replay(k, h)
                        for i, (d, a, bb) in enumerate(rows):
                            j = ids[i]
                            sign = 1 - 2 * key(d, a, bb)
                            clean = float(b.base[i, 0] - b.base[i, 1]) * sign
                            donor = float(other.base[j, 0] - other.base[j, 1]) * (1 - 2 * key(*rows[j]))
                            margin = float(scores[i, 0] - scores[i, 1]) * sign
                            w.writerow([fmt, source, k, a, bb, d, name, clean, donor, margin])
                print(start, fmt, k, flush=True)
            del batches, b, other


if __name__ == "__main__":
    with torch.inference_mode():
        e.init(4)
        process()
