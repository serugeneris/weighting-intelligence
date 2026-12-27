"""Rotate the positions of second-map rows without changing any facts."""

import csv
import sys

import torch

from scripts.chains import ORDERS, PERMS, ROOT, VOCABS, e, path, prompt
from scripts.chains_interchange import pred, rows, swap
from scripts.reuse import Batch


def rotate(text, r):
    lines = text.split("\n")
    idx = [2 + ORDERS[1].index(j) for j in range(3, 6)]
    second = [lines[i] for i in idx]
    for j, i in enumerate(idx):
        lines[i] = second[(j - r) % 3]
    return "\n".join(lines)


def build(v, grid, r, aligned=False, renamed=False):
    seq = []
    for row in grid:
        text = prompt(v, 1, row, "middle") + f" {VOCABS[v][3 + path(row)[0]]} ->"
        if renamed:
            for j in range(3, 6):
                text = text.replace(VOCABS[v][j], VOCABS[1 - v][j])
        if aligned:
            lines = text.split("\n")
            lines[2:8] = [" " + line for line in lines[2:8]]
            assert all(len(e.ids(line)) == 3 for line in lines[2:8])
            text = "\n".join(lines)
        ids = e.ids(rotate(text, r))
        seq.append((ids, len(ids) - 1))
    cache = {}

    def save(k):
        def capture(m, args, out):
            cache[k] = out.clone()

        return capture

    hooks = [e.layers[k].register_forward_hook(save(k)) for k in (16, 17, 18)]
    try:
        b = Batch(seq, VOCABS[v][6:])
    finally:
        for h in hooks:
            h.remove()
    b.states.update(cache)
    return b


def run(mode):
    aligned = mode != "position"
    renamed = mode in ("renamed", "matched")
    with (ROOT / f"{mode}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "v",
                "a",
                "b",
                "start",
                "rotation",
                "block",
                "original",
                "source",
                "hybrid",
                "position",
                "clean",
                "donor_clean",
                "pred",
            ]
        )
        for v in range(2):
            grid = rows(v)
            indices = [grid.index(swap(row, v)) for row in grid]
            dest = build(v, grid, 0, aligned, mode == "matched")
            for r in range(3):
                src = build(v, grid, r, aligned, renamed) if r or renamed else dest
                for k in (17, 18, 19) if aligned else (15, 16, 17, 18, 19, 23):
                    y = dest.patch(src, k, "cue", indices)
                    for i, j in enumerate(indices):
                        x, d = grid[i], grid[j]
                        m = path(d)[0]
                        b = PERMS[x[1]]
                        w.writerow(
                            [
                                v,
                                *x,
                                r,
                                k,
                                path(x)[1],
                                path(d)[1],
                                b[m],
                                b[(m + r) % 3],
                                pred(dest.base[i]),
                                pred(src.base[j]),
                                pred(y[i]),
                            ]
                        )
                f.flush()
                print(v, r, flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        e.init(4)
        for mode in sys.argv[1:] or ["position", "aligned", "renamed", "matched"]:
            assert mode in ("position", "aligned", "renamed", "matched")
            run(mode)
