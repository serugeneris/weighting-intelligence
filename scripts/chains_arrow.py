"""Separate the middle lookup from the final answer at a shared arrow."""

import csv

import torch

from scripts.chains import PERMS, ROOT, VOCABS, e, path, prompt
from scripts.chains_interchange import pred, rows, swap
from scripts.reuse import Batch


def build(v, grid, source, rename):
    seq = []
    for row in grid:
        text = prompt(v, 0 if source else 1, row, "middle") + f" {VOCABS[v][3 + path(row)[0]]} ->"
        if rename:
            for j in range(3, 6):
                text = text.replace(VOCABS[v][j], VOCABS[1 - v][j])
        ids = e.ids(text)
        assert ids[-1] == e.answer("->")
        seq.append((ids, len(ids) - 1))
    return Batch(seq, VOCABS[v][6:])


def select(row, v, arm):
    a = row[0]
    if arm == "order":
        return row
    if arm == "same_mid":
        return swap(row, v, True)
    if arm == "distinct":
        return swap(row, v)
    assert arm == "same_end"
    return a, swap(row, 1 - v)[1], swap(row, v)[2]


def run():
    with (ROOT / "arrow.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "v",
                "a",
                "b",
                "start",
                "rename",
                "arm",
                "block",
                "original",
                "source",
                "hybrid",
                "clean",
                "donor_clean",
                "pred",
            ]
        )
        for v in range(2):
            grid = [(5 - v, b, s) for _, b, s in rows(v)]
            dest = build(v, grid, False, False)
            for rename in (False, True):
                src = build(v, grid, True, rename)
                for k in (12, 15, 19, 23):
                    for arm in ("order", "same_mid", "same_end", "distinct"):
                        indices = [grid.index(select(r, v, arm)) for r in grid]
                        edited = dest.patch(src, k, "cue", indices)
                        for i, j in enumerate(indices):
                            r, d = grid[i], grid[j]
                            w.writerow(
                                [
                                    v,
                                    *r,
                                    int(rename),
                                    arm,
                                    k,
                                    path(r)[1],
                                    path(d)[1],
                                    PERMS[r[1]][path(d)[0]],
                                    pred(dest.base[i]),
                                    pred(src.base[j]),
                                    pred(edited[i]),
                                ]
                            )
                    print(v, rename, k, flush=True)
                    f.flush()


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        e.init(4)
        run()
