"""Hold opponent identity apart from the target's winning versus losing role."""

import csv
from itertools import product

import torch

from scripts.number_words import CACHE, GRID, ROOT, Batch, e, key
from scripts.number_words_report import positions


def run():
    refs = torch.load(CACHE / "states.pt", weights_only=True)
    fresh = {}
    with (ROOT / "fresh.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["format", "slot", "rule", "side", "value", "opponent", "margin"])
        for fmt, s, d, c in product(("digits", "words"), range(2), range(2), range(2)):
            opp = (26, 97)[c]
            rows = [(d, *((v, opp) if not s else (opp, v))) for v in GRID]
            b = Batch(rows, fmt)
            for v, row, (x, y) in zip(GRID, rows, b.base.tolist()):
                w.writerow([fmt, s, d, c, v, opp, (x - y) * (1 - 2 * key(*row))])
            fresh[fmt, s, d, c, 19] = b.h[19][:, -1:].cpu()
            del b
            print(fmt, s, d, c, flush=True)
    positions(refs, fresh, "fresh_positions.csv")


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        e.init(4)
        run()
