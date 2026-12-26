"""Transfer one scalar between unrelated comparisons, or set it to its training mean."""

import csv

import torch

from scripts.residue import ROOT, TEST, TRAIN, Batch, cases, e, key, normalize

LAYERS = (15, 18, 19, 20, 23, 27)


def collect(families, reverse_labels=False):
    rows = [r for family in families for r in list(cases(family))[:8]]
    values = {k: [] for k in LAYERS}
    for i in range(0, len(rows), 16):
        b = Batch(rows[i : i + 16], reverse_labels)
        for row, (u, v) in zip(rows[i : i + 16], b.base.tolist()):
            assert (u - v) * (1 - 2 * key(*row)) * (-1 if reverse_labels else 1) > 0
        for k in LAYERS:
            values[k].append(b.h[k][:, -1].cpu().float())
        del b
    return rows, {k: torch.cat(v) for k, v in values.items()}


def donors(i):
    # Same variable slot. Change family, rule and/or relative ordering.
    start = ((i // 8 + 1) % len(TEST)) * 8
    for mask in range(4):
        yield start + ((i % 8) ^ mask)


def run(reverse_labels=False):
    train, ht = collect(TRAIN)
    rows, h = collect(TEST)
    signs = torch.tensor([1 - 2 * key(*row) for row in train])
    source = collect(TEST, True)[1] if reverse_labels else h
    filename = "relabel.csv" if reverse_labels else "scalar.csv"
    with (ROOT / filename).open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["recipient", "donor", "mask", "block", "margin", "coordinate"])
        for start in range(0, len(rows), 16):
            batch = Batch(rows[start : start + 16])
            indices = list(range(start, start + 16))
            for k in LAYERS:
                axis = normalize((ht[k] * signs[:, None]).mean(0), dim=0)
                mean = (ht[k] @ axis).mean()
                coord = h[k] @ axis - mean
                for mask in range(-1, 4):
                    src = [list(donors(i))[mask] if mask >= 0 else -1 for i in indices]
                    target = (source[k] @ axis - mean)[src] if mask >= 0 else torch.zeros(len(src))
                    edited = batch.h[k].clone()
                    edited[:, -1] = (h[k][indices] + (target - coord[indices])[:, None] * axis).to(edited)
                    scores = batch.replay(k, edited)
                    for i, j, (u, v), x in zip(indices, src, scores.tolist(), target.tolist()):
                        w.writerow([i, j, mask, k, (u - v) * (1 - 2 * key(*rows[i])), x])
                f.flush()
                print(start, k, flush=True)
            del batch


if __name__ == "__main__":
    with torch.inference_mode():
        e.init(4)
        import sys

        run("--relabel" in sys.argv)
