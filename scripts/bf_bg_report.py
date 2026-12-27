"""Cross-notation retrieval, with trials grouped by role and selection."""

import csv
import sys
from collections import defaultdict
from itertools import product

import torch
from torch.nn.functional import normalize

from scripts.bf_bg import CACHE, ROOT, bf, bg
from scripts.role_report import center, fit, transform


def flags(task, ctx):
    _, s, x, y, _ = ctx
    if task == "bf":
        return x ^ y, x ^ y
    return bg.role(s, x), int(s == bg.expected(x, y))


def indices(values):
    return [bf.VALUES.index(v) for v in values]


def compare(task, states):
    pairs = [(a, b) for a, b in product(states, repeat=2) if a[0] != b[0] and a[-1] == 0 and b[-1] == 1]
    rng = torch.Generator().manual_seed(194)
    for fold, (train, test) in enumerate(bf.folds()):
        raw = {k: center(h[indices(test)]) for k, h in states.items()}
        for split, values in [("disjoint", train), ("shared", bf.matched(train, test))]:
            x, y = [
                torch.stack(
                    [
                        center(h[indices(values)])
                        for k, h in states.items()
                        if k[-1] == 0 and flags(task, k)[0] == role
                    ]
                ).mean(0)
                for role in range(2)
            ]
            base = fit(x, y)
            methods = [("translate", base)]
            if split == "disjoint":
                methods.insert(0, ("raw", base))
            for i in range(16):
                methods.append((f"shuffle{i}", fit(x, y[torch.randperm(len(y), generator=rng)])))
            for name, fitted in methods:
                z = {
                    k: normalize(
                        transform(h, flags(task, k)[0], "raw" if name == "raw" else "translate", fitted, None)
                    )
                    for k, h in raw.items()
                }
                counts = defaultdict(lambda: [0, 0, 0, 0])
                for a, b in pairs:
                    role, selected = flags(task, a)
                    r2, s2 = flags(task, b)
                    key = (role ^ r2, selected ^ s2, a[1] ^ b[1])
                    mat = z[a] @ z[b].T
                    hits = (
                        mat.diag()
                        > mat.masked_fill(torch.eye(len(test), dtype=torch.bool), float("-inf")).max(1).values
                    )
                    c = counts[key]
                    c[0] += len(test)
                    c[1] += int(hits.sum())
                    if 35 in test:
                        c[2] += 1
                        c[3] += int(hits[test.index(35)])
                for key, c in counts.items():
                    yield [fold, split, name, *key, *c]


def run(task):
    states = torch.load(CACHE / f"{task}.pt", weights_only=True)
    totals = defaultdict(lambda: defaultdict(int))
    with (ROOT / f"{task}_counts.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "fold",
                "split",
                "method",
                "role_change",
                "selection_change",
                "slot_change",
                "n",
                "correct",
                "n35",
                "correct35",
            ]
        )
        for row in compare(task, states):
            w.writerow(row)
            _, split, name, role, selected, _, n, hits, _, _ = row
            c = totals[split, role, selected]
            if name == "translate":
                c["n"] += n
            c[name] += hits
    with (ROOT / f"{task}_summary.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "split",
                "role_change",
                "selection_change",
                "n",
                "raw",
                "aligned",
                "shuffle_mean",
                "shuffle_best",
            ]
        )
        for key, c in sorted(totals.items()):
            null = [c[f"shuffle{i}"] for i in range(16)]
            w.writerow([*key, c["n"], c.get("raw", ""), c["translate"], sum(null) / len(null), max(null)])


if __name__ == "__main__":
    torch.set_num_threads(2)
    for task in sys.argv[1:] or ("bf", "bg"):
        run(task)
