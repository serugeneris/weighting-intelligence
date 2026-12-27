"""Change roots one at a time in an intact German frame."""

import csv
from itertools import product

import torch

from scripts.reuse import Batch, e
from scripts.reuse_factorial import margin
from scripts.reuse_order import ROOT, make

VALUES = (44, 48, 84, 88)
CUTS = (46, 60, 86)


def run():
    rows = list(product(VALUES, CUTS))
    batches = {
        fmt: Batch([make(v, c, fmt) for v, c in rows], ["Yes", "No"]) for fmt in ("de", "en", "digits")
    }
    for fmt, b in batches.items():
        print(fmt, margin(b.base), flush=True)
    with (ROOT / "roots.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["fmt", "block", "arm", "recipient", "cut", "target", "clean", "natural", "edited"])
        for fmt, dest in batches.items():
            end = dest.sites["end"][0]
            pos = [end - 1, end - 3] if fmt == "de" else [end - 1, end]
            for k in (0, 1, 4, 8, 12):
                for arm, mask, where in [
                    ("tens", 2, [pos[0]]),
                    ("units", 1, [pos[1]]),
                    ("both", 3, pos),
                    ("full", 3, list(range(min(pos), end + 1))),
                    ("line", 3, [end + 1]),
                ]:
                    indices = [(i ^ mask) * len(CUTS) + j for i, j in product(range(4), range(3))]
                    h = dest.states[k].clone()
                    h[:, where] = dest.states[k][:, where][indices]
                    scores = margin(dest.replay(k, h))
                    for i, (v, c) in enumerate(rows):
                        w.writerow(
                            [
                                fmt,
                                k,
                                arm,
                                v,
                                c,
                                rows[indices[i]][0],
                                margin(dest.base)[i],
                                margin(dest.base)[indices[i]],
                                scores[i],
                            ]
                        )
                f.flush()
                print(fmt, k, flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        e.init(4)
        run()
