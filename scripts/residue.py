"""Test reusable operand changes and winner projections in Qwen3.5-4B."""

import csv
from itertools import product
from pathlib import Path

import torch
from torch.nn.functional import normalize

from scripts import exp_av_bc as e
from scripts.colon_factorial import key, suffix, tokens
from scripts.judgment import Replay

ROOT = Path("docs/reviews/residue")
# outside, low, middle, high, outside
TRAIN = [
    (11, 22, 41, 62, 83),
    (13, 28, 46, 66, 89),
    (15, 31, 53, 70, 91),
    (17, 36, 51, 73, 94),
    (19, 39, 57, 76, 96),
    (10, 27, 43, 68, 98),
]
TEST = [
    (12, 35, 45, 54, 88),
    (14, 23, 48, 71, 93),
    (16, 32, 55, 78, 95),
    (18, 26, 49, 64, 90),
    (20, 37, 58, 74, 97),
    (21, 29, 44, 69, 99),
]
BLOCKS = [8, 12, 15, 17, 18, 19, 20, 23, 27]
FACTORS = list(product(range(2), repeat=3))


def cases(family):
    left, lo, mid, hi, right = family
    for opponent in (mid, left, right):
        for slot, d, x in FACTORS:
            a, b = ((lo, hi)[x], opponent)[:: 1 if slot == 0 else -1]
            yield d, a, b


def prompt(row, reverse_labels=False):
    d, a, b = row
    pre = tokens(0, d, a)[0]
    if reverse_labels:
        pre[-8], pre[-2] = pre[-2], pre[-8]
    return pre + suffix(b), len(pre) + 3


class Batch:
    replay = Replay.replay

    def __init__(self, rows, reverse_labels=False):
        seq, ends = zip(*(prompt(row, reverse_labels) for row in rows))
        assert len(set(ends)) == 1
        self.end = ends[0]
        self.picks = [e.answer(c) for c in "AB"]
        self.kw = {}
        self.h = {}

        def hook(k):
            def save(m, args, kw, out):
                assert kw.get("past_key_values") is None
                self.kw[k] = kw
                if k in BLOCKS:
                    self.h[k] = out.clone()

            return save

        handles = [layer.register_forward_hook(hook(k), with_kwargs=True) for k, layer in enumerate(e.layers)]
        try:
            x = torch.tensor(seq, device=e.device)
            y = e.model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=1)
            self.base = y.logits[:, -1].float().cpu()[:, self.picks]
        finally:
            for h in handles:
                h.remove()


def winner_axis():
    diffs = {k: [] for k in BLOCKS}
    for family in TRAIN:
        rows = list(cases(family))[:8]
        batch = Batch(rows)
        signs = torch.tensor([1 - 2 * key(*r) for r in rows])
        assert ((batch.base[:, 0] - batch.base[:, 1]) * signs > 0).all()
        for k, h in batch.h.items():
            diffs[k].append((h[:, batch.end :].cpu().float() * signs[:, None, None]).mean(0))
        del batch
    return {k: normalize(torch.stack(v).mean(0), dim=-1) for k, v in diffs.items()}


def changes(h, end, axis):
    # [opponent, slot x rule x value, token, hidden]
    target = h[0]
    reverse = target[[j ^ 1 for j in range(8)]]
    change = reverse - target
    proj = ((change[:, end:] * axis).sum(-1, keepdim=True)) * axis

    def padded(delta):
        z = torch.zeros_like(target)
        z[:, end:] = delta
        return z

    yield "prefix", 0, change - padded(change[:, end:])
    yield "suffix", 0, padded(change[:, end:])
    yield "winner", 0, padded(proj)
    yield "rest", 0, padded(change[:, end:] - proj)
    last = torch.zeros_like(target)
    last[:, -1] = proj[:, -1]
    yield "winner_last", 0, last
    for mask, name in [(0, "same"), (2, "cross")]:
        diff = h[1:, [j ^ mask ^ 1 for j in range(8)]] - h[1:, [j ^ mask for j in range(8)]]
        avg = diff.mean(0)
        yield name + "_all", 0, avg
        yield name + "_suffix", 0, padded(avg[:, end:])
        if mask:
            for t in (1, 2):
                yield "outside_all", t, diff[2 - t]
                yield "outside_suffix", t, padded(diff[2 - t, :, end:])


def run():
    axes = winner_axis()
    with (ROOT / "interventions.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["family", "slot", "rule", "x", "a", "b", "key", "block", "arm", "target", "margin"])
        for i, family in enumerate(TEST):
            rows = list(cases(family))
            batch = Batch(rows)

            def record(k, arm, t, scores, rows=rows, i=i):
                for (slot, d, x), (_, a, b), (u, v) in zip(FACTORS, rows[t * 8 :], scores.tolist()):
                    label = key(d, a, b)
                    w.writerow([i, slot, d, x, a, b, label, k, arm, t, (u - v) * (1 - 2 * label)])

            for t in range(3):
                record(-1, "clean", t, batch.base[t * 8 :])
            for k, h in batch.h.items():
                states = h.cpu().float().reshape(3, 8, *h.shape[1:])
                edits = list(changes(states, batch.end, axes[k]))
                for start in range(0, len(edits), 3):
                    group = edits[start : start + 3]
                    edited = h.clone()
                    for n, (_, t, delta) in enumerate(group):
                        edited[8 * n : 8 * n + 8] = (states[t] + delta).to(h)
                    scores = batch.replay(k, edited)
                    for n, (arm, t, _) in enumerate(group):
                        record(k, arm, t, scores[8 * n : 8 * n + 8])
                f.flush()
                print(i, k, flush=True)
            del batch


if __name__ == "__main__":
    with torch.inference_mode():
        e.init(4)
        run()
