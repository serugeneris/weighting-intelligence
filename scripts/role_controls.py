"""Stress-test role matching against digit overlap and additive structure."""

import csv
from collections import defaultdict

import torch

from scripts.number_words_report import center
from scripts.role import CACHE, ROOT, TRAIN
from scripts.role_report import evaluate, fit, fitting_data, stats


def run():
    data = torch.load(CACHE / "states.pt", weights_only=True)
    x, y = fitting_data(data["train"])
    keep = [i for i, n in enumerate(TRAIN) if n // 10 != 3 and n % 10 != 5]
    with (ROOT / "controls.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["control", "method", "opposite", "n", "exact", "exact35", "tens", "units"])
        for control in ("interaction", "unseen35"):
            selected = dict(data)
            if control == "interaction":
                for part in ("test", "ref"):
                    selected[part] = {ctx: center(h, True) for ctx, h in data[part].items()}
                fitted = fit(x, y)
            else:
                fitted = fit(x[keep] - x[keep].mean(0), y[keep] - y[keep].mean(0))
            for method in ("raw", "project", "reflect", "translate"):
                groups = defaultdict(lambda: torch.zeros(5, dtype=torch.int))
                for ctx, pred in evaluate(selected, fitted, method, "test"):
                    groups[ctx[-2] ^ ctx[-1]] += torch.tensor(stats(pred))
                for opp, v in groups.items():
                    w.writerow([control, method, opp, *v.tolist()])


if __name__ == "__main__":
    torch.set_num_threads(2)
    run()
