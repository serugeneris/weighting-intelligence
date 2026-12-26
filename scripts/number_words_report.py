"""Centered cross-format retrieval with row/column-preserving permutation checks."""

import csv
from collections import defaultdict
from itertools import permutations, product

import torch
from torch.nn.functional import normalize

from scripts.number_words import CACHE, GRID, LAYERS, ROOT, SITES


def center(x, interaction):
    if not interaction:
        return x - x.mean(0)
    g = x.reshape(4, 4, -1)
    return (g - g.mean(0) - g.mean(1, keepdim=True) + g.mean((0, 1))).reshape(x.shape)


def alignment():
    return torch.tensor(
        [
            [4 * r[i] + c[j] for i, j in product(range(4), repeat=2)]
            for r, c in product(permutations(range(4)), repeat=2)
        ]
    )


def retrieve(states, cross=False):
    prefix = "across_" if cross else ""
    perms = alignment()
    totals = defaultdict(lambda: torch.zeros(len(perms), dtype=torch.int))
    fmts = ("digits", "words")
    with (ROOT / (prefix + "matches.csv")).open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["query", "reference", "slot", "rule", "context", "block", "site", "interaction", *GRID])
        for q, r, s, d, c, k in product(fmts, fmts, range(2), range(2), range(4), LAYERS):
            a = states[q, s, d, c, k].float()
            b = states[r, 1 - s if cross else s, d if cross else 1 - d, 1 - c % 2, k].float()
            for z in (0, 1):
                x = normalize(center(a, z), dim=-1).transpose(0, 1)
                y = normalize(center(b, z), dim=-1).transpose(0, 1)
                sims = x @ y.transpose(1, 2)
                ids = sims.argmax(2)
                ids[(sims == sims.amax(2, keepdim=True)).sum(2) > 1] = -1
                for site, pred in zip(SITES, ids):
                    w.writerow([q, r, s, d, c, k, site, z, *[GRID[j] if j >= 0 else -1 for j in pred]])
                    totals[q, r, c // 2, k, site, z] += (pred == perms).sum(1)
    with (ROOT / (prefix + "retrieval.csv")).open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["query", "reference", "fixed_gap", "block", "site", "interaction", "n", "exact", "alignments_ge"]
        )
        for g, v in sorted(totals.items()):
            w.writerow([*g, 128, int(v[0]), int((v >= v[0]).sum())])


def positions(states, queries, filename, blocks=(19,)):
    """Hold each other factor fixed when changing slot, after the main analysis."""
    with (ROOT / filename).open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["block", "change_slot", "change_rule", "change_side", "n", "exact", "tens", "units", "exact35"]
        )
        for k, move, rule, side in product(blocks, range(2), range(2), range(2)):
            counts = [0] * 4
            for q, s, d, c in product(("digits", "words"), range(2), range(2), range(2)):
                r = "digits" if q == "words" else "words"
                a = queries[q, s, d, c, k][:, -1].float()
                b = states[r, s ^ move, d ^ rule, c ^ side, k][:, -1].float()
                mat = normalize(center(a, False)) @ normalize(center(b, False)).T
                for n, row in zip(GRID, mat):
                    if (row == row.max()).sum() != 1:
                        continue
                    v = GRID[row.argmax().item()]
                    counts[0] += n == v
                    counts[1] += n // 10 == v // 10
                    counts[2] += n % 10 == v % 10
                    counts[3] += n == v == 35
            w.writerow([k, move, rule, side, 256, *counts])


if __name__ == "__main__":
    torch.set_num_threads(2)
    data = torch.load(CACHE / "states.pt", weights_only=True)
    retrieve(data)
    retrieve(data, True)

    positions(data, data, "positions.csv", LAYERS)
    positions(
        data,
        {(q, s, d, c - 2, k): v for (q, s, d, c, k), v in data.items() if c > 1},
        "gap_positions.csv",
        LAYERS,
    )
