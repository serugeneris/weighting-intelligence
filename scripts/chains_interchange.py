"""Can the second map consume a first result from an incompatible path?"""

import csv
from itertools import product

import torch

from scripts.chains import PERMS, ROOT, VOCABS, e, path, prompt
from scripts.reuse import Batch

BLOCKS = (0, 4, 8, 12, 19, 23)
ARMS = ("explicit", "blank", "direct", "arrow", "control")


def rows(v):
    return [(2 + v, b, s) for b, s in product(range(6), range(3))]


def swap(row, v, same=False):
    a, b, s = row
    d = (1, -1)[v]
    shifted = tuple(PERMS[b][(j + d) % 3] for j in range(3))
    start = s if same else PERMS[a].index((PERMS[a][s] + d) % 3)
    return a, PERMS.index(shifted), start


def tokens(v, row, arm):
    text = prompt(v, 1, row, "direct" if arm == "direct" else "middle")
    mid = VOCABS[v][3 + path(row)[0]]
    if arm == "direct":
        ids = e.ids(text)
        return ids, len(ids) - 1
    if arm == "control":
        text = text.replace(
            "Write the full path of two arrows.", "Follow exactly two arrows. Give only the final symbol."
        )
    middle = mid if arm in ("explicit", "arrow") else "?"
    ids = e.ids(text + " " + middle + " ->")
    assert ids[-2:] == [e.answer(middle), e.answer("->")]
    return ids, len(ids) - (1 if arm == "arrow" else 2)


def pred(y):
    return int(y.argmax()) if (y == y.max()).sum() == 1 else -1


def run():
    with (ROOT / "interchange.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "v",
                "a",
                "b",
                "start",
                "source_b",
                "source_start",
                "original",
                "source",
                "hybrid",
                "arm",
                "block",
                "clean",
                "sham",
                "edit",
                "s0",
                "s1",
                "s2",
            ]
        )
        for v in range(2):
            grid = rows(v)
            donors = [grid.index(swap(r, v)) for r in grid]
            sham = [grid.index(swap(r, v, True)) for r in grid]
            for arm in ARMS:
                batch = Batch([tokens(v, r, arm) for r in grid], VOCABS[v][6:])
                for k in BLOCKS if arm in ("explicit", "arrow", "blank") else (0,):
                    edited = batch.patch(batch, k, "end", donors)
                    same = batch.patch(batch, k, "end", sham)
                    for i, r in enumerate(grid):
                        src = grid[donors[i]]
                        values = [path(r)[1], path(src)[1], PERMS[r[1]][path(src)[0]]]
                        assert len(set(values)) == 3
                        w.writerow(
                            [
                                v,
                                *r,
                                *src[1:],
                                *values,
                                arm,
                                k,
                                pred(batch.base[i]),
                                pred(same[i]),
                                pred(edited[i]),
                                *edited[i].tolist(),
                            ]
                        )
                    f.flush()
                print(v, arm, flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        e.init(4)
        run()
