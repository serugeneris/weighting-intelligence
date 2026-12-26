"""Collect comparable number and decision states for digits and English words."""

import csv
from itertools import product
from pathlib import Path

import torch

from scripts import exp_av_bc as e
from scripts.colon_factorial import key, suffix
from scripts.judgment import Replay

ROOT = Path("docs/reviews/number-words")
CACHE = Path("runs/number_words")
GRID = [10 * t + u for t, u in product((3, 4, 5, 6), (1, 4, 5, 9))]
TRAIN = [(22, 77), (28, 82), (32, 56), (43, 67)]
TENS = ["zero", "ten", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
UNITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
LAYERS = (8, 12, 15, 18, 19, 20, 23, 27)
SITES = ("number", "newline", "last")


def render(n, fmt):
    if fmt == "digits":
        return str(n)
    t, u = divmod(n, 10)
    assert t >= 2 and u
    return TENS[t] + "-" + UNITS[u]


def cases(slot, d, context):
    for v in GRID:
        opp = (21, 83, v - 8, v + 12)[context]
        yield d, *((v, opp) if slot == 0 else (opp, v))


def prompt(row, fmt, renderer=render):
    d, a, b = row
    pre = e.ids("<|im_start|>user\n") + e.ids(e.RULES[0][d]) + e.sep
    first = pre + e.ids(f"A: {renderer(a, fmt)}")
    both = first + e.ids(f"\nB: {renderer(b, fmt)}")
    seq = both + suffix(35)[3:]
    assert seq[len(both)] == e.ids("\n")[0]
    return seq, (len(first) - 1, len(both) - 1, len(both), -1)


class Batch:
    replay = Replay.replay

    def __init__(self, rows, fmt, renderer=render):
        seq, positions = zip(*(prompt(row, fmt, renderer) for row in rows))
        assert len(set(positions)) == 1, positions
        self.pos = positions[0]
        self.h = {}
        self.kw = {}
        self.picks = [e.answer(c) for c in "AB"]

        def hook(k):
            def save(m, args, kw, out):
                assert kw.get("past_key_values") is None
                self.kw[k] = kw
                if k in LAYERS:
                    self.h[k] = out.clone()

            return save

        hooks = [layer.register_forward_hook(hook(k), with_kwargs=True) for k, layer in enumerate(e.layers)]
        try:
            x = torch.tensor(seq, device=e.device)
            y = e.model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=1)
            self.base = y.logits[:, -1].float().cpu()[:, self.picks]
        finally:
            for hook_handle in hooks:
                hook_handle.remove()


def collect():
    CACHE.mkdir(exist_ok=True, parents=True)
    states = {}
    with (ROOT / "base.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["format", "slot", "rule", "context", "value", "a", "b", "key", "margin"])
        for fmt, slot, d, c in product(("digits", "words"), range(2), range(2), range(4)):
            rows = list(cases(slot, d, c))
            batch = Batch(rows, fmt)
            for v, row, (a, b) in zip(GRID, rows, batch.base.tolist()):
                y = key(*row)
                w.writerow([fmt, slot, d, c, v, *row[1:], y, (a - b) * (1 - 2 * y)])
            f.flush()
            for k, h in batch.h.items():
                states[fmt, slot, d, c, k] = h[:, [batch.pos[slot], batch.pos[2], -1]].cpu()
            del batch
            print(fmt, slot, d, c, flush=True)
    torch.save(states, CACHE / "states.pt")


if __name__ == "__main__":
    with torch.inference_mode():
        e.init(4)
        collect()
