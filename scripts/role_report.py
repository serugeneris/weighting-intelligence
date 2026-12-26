"""Evaluate frozen role transforms with shuffled training correspondences."""

import csv
from collections import defaultdict
from itertools import product

import torch
from torch.nn.functional import normalize

from scripts.role import CACHE, GRID, ROOT


def center(h):
    return h - h.mean(0, keepdim=True)


def fitting_data(train):
    return [
        torch.stack([center(h) for (_, _, d, c), h in train.items() if d ^ c == role]).mean(0)
        for role in range(2)
    ]


def fit(x, y):
    # Remove the single exact dependence from centering before reduced QR.
    u, _, _ = torch.linalg.svd((x - y)[:-1].T, full_matrices=False)
    a, _ = torch.linalg.qr(x[:-1].T)
    b, _ = torch.linalg.qr(y[:-1].T)
    left, _, right = torch.linalg.svd((x @ a).T @ (y @ b))
    return u, a @ left, b @ right.T


def transform(x, role, method, fitted, axis):
    u, a, b = fitted
    if method == "raw":
        return x
    if method == "axis":
        return x - (x @ axis)[:, None] * axis
    if method == "translate":
        return x @ (b if role else a)
    diff = (x @ u) @ u.T
    if method == "project":
        return x - diff
    if method == "reflect":
        return x - 2 * diff if not role else x
    raise ValueError(method)


PAIRS = list(product(range(2), repeat=3))


def evaluate(data, fitted, method, query):
    def prepare(name):
        return {
            ctx: normalize(transform(center(h), ctx[2] ^ ctx[3], method, fitted, data["axis"]))
            for ctx, h in data[name].items()
        }

    ref = prepare("ref")
    for (fmt, s, d, c), x in prepare(query).items():
        other = "words" if fmt == "digits" else "digits"
        for ds, dd, dc in PAIRS:
            mat = x @ ref[other, s ^ ds, d ^ dd, c ^ dc].T
            ids = mat.argmax(1)
            ids[(mat == mat.amax(1, keepdim=True)).sum(1) > 1] = -1
            yield (fmt, s, d, c, ds, dd, dc), [GRID[j] if j >= 0 else -1 for j in ids.tolist()]


def stats(pred):
    return [
        len(pred),
        sum(x == y for x, y in zip(GRID, pred)),
        int(pred[GRID.index(35)] == 35),
        sum(y > 0 and x // 10 == y // 10 for x, y in zip(GRID, pred)),
        sum(y > 0 and x % 10 == y % 10 for x, y in zip(GRID, pred)),
    ]


def run():
    data = torch.load(CACHE / "states.pt", weights_only=True)
    x, y = fitting_data(data["train"])
    fitted = fit(x, y)
    groups = defaultdict(lambda: torch.zeros(5, dtype=torch.int))
    with (ROOT / "matches.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["query", "method", "format", "slot", "rule", "side", "move", "flip_rule", "flip_side", *GRID]
        )
        for q, m in product(("test", "gap", "edited"), ("raw", "axis", "project", "reflect", "translate")):
            if q == "edited" and m in ("reflect", "translate"):
                continue
            for ctx, pred in evaluate(data, fitted, m, q):
                w.writerow([q, m, *ctx, *pred])
                groups[q, m, ctx[-2] ^ ctx[-1]] += torch.tensor(stats(pred))
    with (ROOT / "summary.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["query", "method", "opposite", "n", "exact", "exact35", "tens", "units"])
        for g, v in groups.items():
            w.writerow([*g, *v.tolist()])
    gen = torch.Generator().manual_seed(3519)
    with (ROOT / "shuffle.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["shuffle", "method", "same", "opposite"])
        for i in range(64):
            shuffled = fit(x, y[torch.randperm(len(y), generator=gen)])
            for m in ("project", "reflect", "translate"):
                counts = [0, 0]
                for ctx, pred in evaluate(data, shuffled, m, "test"):
                    counts[ctx[-2] ^ ctx[-1]] += stats(pred)[1]
                w.writerow([i, m, *counts])


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()
