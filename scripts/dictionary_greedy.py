"""Let the model choose what comes after the first arrow, including the separator."""

import csv

import torch

from scripts.chains import VOCABS, e, evaluate
from scripts.dictionary import CASES, ROOT, design, render


def run():
    with (ROOT / "greedy.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["layout", "v", "b", "p", "mid_id", "end_id", "first", "second", "third", "path"])
        for v in range(2):
            names = [e.answer(s) for s in VOCABS[v]]
            for layout in range(2):
                for offset in range(0, len(CASES), 18):
                    grid = CASES[offset : offset + 18]
                    seq = [render(v, b, p, "translate", layout)[0][:-1] + [e.answer("->")] for b, p in grid]
                    for _ in range(3):
                        _, top = evaluate(seq, names)
                        for ids, token in zip(seq, top):
                            ids.append(token)
                    for (b, p), ids in zip(grid, seq):
                        _, _, m, _, _, target = design(v, b, p)
                        mid, end = names[3 + m], names[6 + target]
                        w.writerow(
                            [
                                layout,
                                v,
                                b,
                                p,
                                mid,
                                end,
                                *ids[-3:],
                                int(ids[-3:] == [mid, e.answer("->"), end]),
                            ]
                        )
                    f.flush()
                    print(v, layout, offset, flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        e.init(4)
        run()
