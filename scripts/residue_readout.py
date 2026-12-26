"""Paired readouts on data independent of the causal interventions."""

import csv
from itertools import product

import torch
from torch.nn.functional import normalize

from scripts.residue import BLOCKS, ROOT, Batch, e

# Train and test magnitudes use disjoint tens. Both operands increase by 40.
SMALL = [(11, 24), (16, 28), (12, 29), (15, 21), (31, 42), (35, 48), (32, 49), (37, 43)]
# Train on two lower and two higher contexts. Test on new tens and opponents.
DIGITS = [(1, 87), (2, 62), (6, 38), (7, 12), (3, 92), (4, 81), (8, 14), (9, 26)]


def stimuli(task, i, slot, d):
    if task == "digit":
        ten, other = DIGITS[i]
        pairs = [(10 * ten + x, other) for x in range(10)]
    else:
        a, b = SMALL[i]
        pairs = [(a, b), (a + 40, b + 40)]
    return [(d, *pair[:: 1 if slot == 0 else -1]) for pair in pairs]


def sites(h, end, slot):
    # Last digit of B is end-1, of A is end-7.
    yield "digit", h[:, end - 1 if slot else end - 7]
    yield "newline", h[:, end]
    yield "last", h[:, -1]
    yield "suffix", h[:, end:].flatten(1)


def centered(h):
    h = h.float()
    return normalize(h - h.mean(0), dim=-1)


def readout(task, slot, w):
    templates = {}
    for i in range(8):
        members = [stimuli(task, i, slot, d) for d in range(2)]
        n = len(members[0])
        batch = Batch(members[0] + members[1])
        for k in BLOCKS:
            h = batch.h[k].cpu()
            for site, v in sites(h, batch.end, slot):
                for d in range(2):
                    data = centered(v[n * d : n * (d + 1)])
                    # Train only on the opposite rule, with balanced operand ordering.
                    if i < 4:
                        name = (k, site, d)
                        if name not in templates:
                            templates[name] = data
                        else:
                            templates[name] += data
                    else:
                        similarities = data @ normalize(templates[k, site, 1 - d], dim=-1).T
                        for x, (rule, a, b) in enumerate(members[d]):
                            scores = similarities[x]
                            tied = int((scores == scores.max()).sum()) > 1
                            pred = -1 if tied else int(scores.argmax())
                            u, vv = batch.base[d * n + x].tolist()
                            w.writerow([task, slot, i, d, x, a, b, k, site, pred, u - vv])
        del batch
        print(task, slot, i, flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        e.init(4)
        torch.set_num_threads(2)
        with (ROOT / "readout.csv").open("w") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(
                ["task", "slot", "context", "rule", "x", "a", "b", "block", "site", "prediction", "marginAB"]
            )
            for task, slot in product(("digit", "shift"), range(2)):
                readout(task, slot, w)
                f.flush()
