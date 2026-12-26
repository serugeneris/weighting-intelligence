"""Collect held-out target states and intervene on the A/B choice coordinate."""

import csv
from itertools import product
from pathlib import Path

import torch
from torch.nn.functional import normalize

from scripts.number_words import CACHE as PREVIOUS
from scripts.number_words import GRID, Batch, e, key

CACHE = Path("runs/role")
ROOT = Path("docs/reviews/role")
TRAIN = [10 * t + u for t in (3, 4, 5, 6) for u in (2, 3, 6, 7, 8)] + [
    10 * t + u for t in (2, 7) for u in (1, 3, 4, 5, 8, 9)
]
# 21 must stay below every target.
TRAIN[TRAIN.index(21)] = 22
FORMATS = ("digits", "words")
CONTEXTS = list(product(FORMATS, range(2), range(2), range(2)))


def rows(values, s, d, o):
    return [(d, *((v, o) if s == 0 else (o, v))) for v in values]


def winner(s, d, c):
    return s ^ int(d == c)


def collect():
    CACHE.mkdir(parents=True, exist_ok=True)
    saved = torch.load(PREVIOUS / "states.pt", weights_only=True)
    test = {(fmt, s, d, c): saved[fmt, s, d, c, 19][:, -1].float() for fmt, s, d, c in CONTEXTS}
    gap = {(fmt, s, d, c): saved[fmt, s, d, c + 2, 19][:, -1].float() for fmt, s, d, c in CONTEXTS}
    del saved
    train, ref, edited = {}, {}, {}
    with (ROOT / "scores.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["split", "format", "slot", "rule", "side", "value", "opponent", "margin", "patched"])
        for name, values, opponents in [
            ("train", TRAIN, (21, 89)),
            ("reference", GRID, (26, 97)),
            ("test", GRID, (21, 83)),
        ]:
            if name == "test":
                axis = normalize(
                    torch.stack(
                        [v.mean(0) * (1 - 2 * winner(*context[1:])) for context, v in train.items()]
                    ).mean(0),
                    dim=0,
                )
            for fmt, s, d, c in CONTEXTS:
                ctx = fmt, s, d, c
                o = opponents[c]
                prompts = rows(values, s, d, o)
                b = Batch(prompts, fmt)
                h = b.h[19][:, -1].cpu().float()
                scores = [None] * len(values)
                if name == "test":
                    assert torch.equal(test[ctx], h)
                    donor = test[fmt, s, 1 - d, c]
                    state = b.h[19].clone()
                    state[:, -1] = (h + ((donor - h) @ axis)[:, None] * axis).to(state)
                    edited[ctx] = state[:, -1].cpu().float()
                    scores = b.replay(19, state).tolist()
                else:
                    (train if name == "train" else ref)[ctx] = h
                for v, row, (x, y), score in zip(values, prompts, b.base.tolist(), scores):
                    label = key(*row)
                    assert label == winner(s, d, c)
                    sign = 1 - 2 * label
                    w.writerow(
                        [
                            name,
                            *ctx,
                            v,
                            o,
                            (x - y) * sign,
                            "" if score is None else (score[0] - score[1]) * sign,
                        ]
                    )
                del b
                f.flush()
                print(name, ctx, flush=True)
    torch.save(
        {"train": train, "ref": ref, "test": test, "gap": gap, "edited": edited, "axis": axis},
        CACHE / "states.pt",
    )


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        e.init(4)
        collect()
