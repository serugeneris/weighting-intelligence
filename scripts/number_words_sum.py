"""Exploratory test with no target digits in either addend."""

import csv
import random
from itertools import product

import torch

from scripts.number_words import CACHE, GRID, LAYERS, ROOT, SITES, Batch, e, key
from scripts.number_words_report import center, normalize


def decompositions(n):
    choices = [
        (x, n - x)
        for x in range(1 if n in (31, 41) else 10, n // 2 + 1)
        if not set(str(n)) & set(f"{x:02}{n - x:02}")
    ]
    return random.Random(101 + n).sample(choices, 2)


def expression(n, fmt):
    if isinstance(n, int):
        return str(n)
    a, b = n
    return f"{a:02} + {b:02}"


def run():
    refs = torch.load(CACHE / "states.pt", weights_only=True)
    with (ROOT / "sums.csv").open("w") as f, (ROOT / "sum_matches.csv").open("w") as g:
        w = csv.writer(f, lineterminator="\n")
        z = csv.writer(g, lineterminator="\n")
        w.writerow(["decomposition", "slot", "rule", "context", "value", "x", "y", "opponent", "margin"])
        z.writerow(["decomposition", "slot", "rule", "context", "reference", "site", "block", *GRID])
        for version, s, d, c in product(range(2), repeat=4):
            rows = []
            for v in GRID:
                pair = decompositions(v)[version][:: 1 if (v + version) % 2 else -1]
                for opp in ((21, 83)[c], v + (-2, 2)[c]):
                    rows.append((d, *((pair, opp) if not s else (opp, pair))))
            batch = Batch(rows, "sum", expression)
            for i, (row, (a, b)) in enumerate(zip(rows, batch.base.tolist())):
                pair, opp = row[1 + s], row[2 - s]
                v = sum(pair)
                y = key(d, *((v, opp) if not s else (opp, v)))
                w.writerow([version, s, d, c + 2 * (i % 2), v, *pair, opp, (a - b) * (1 - 2 * y)])
            for k in LAYERS:
                h = batch.h[k][::2, [batch.pos[s], batch.pos[2], -1]].cpu().float()
                x = normalize(center(h, False), dim=-1).transpose(0, 1)
                for r in ("digits", "words"):
                    y = normalize(center(refs[r, s, 1 - d, 1 - c, k].float(), False), dim=-1).transpose(0, 1)
                    scores = x @ y.transpose(1, 2)
                    for site, mat in zip(SITES, scores):
                        ids = mat.argmax(1)
                        ids[(mat == mat.amax(1, keepdim=True)).sum(1) > 1] = -1
                        z.writerow([version, s, d, c, r, site, k, *[GRID[j] if j >= 0 else -1 for j in ids]])
            del batch
            print(version, s, d, c, flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        e.init(4)
        run()
