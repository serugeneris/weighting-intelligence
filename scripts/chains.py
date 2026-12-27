"""BL. Follow new two-step paths under independent permutations of both maps."""

import csv
import sys
from itertools import permutations, product
from pathlib import Path

import torch

from scripts import exp_av_bc as e

ROOT = Path("docs/reviews/chains")
VOCABS = [
    ("Zot", "Kel", "Rav", "Vim", "Lor", "Pem", "Dov", "Zun", "Kov"),
    ("Gav", "Trev", "Rim", "Lux", "Dex", "Tor", "Vox", "Rin", "Baz"),
]
PERMS = list(permutations(range(3)))
ORDERS = [(0, 1, 2, 3, 4, 5), (4, 2, 3, 1, 5, 0)]
END = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def cases():
    return list(product(range(6), range(6), range(3)))


def path(row):
    a, b, start = row
    mid = PERMS[a][start]
    return mid, PERMS[b][mid]


def prompt(v, order, row, arm):
    a, b, start = row
    names = VOCABS[v]
    edges = [f"{names[i]} -> {names[3 + PERMS[a][i]]}" for i in range(3)]
    edges += [f"{names[i + 3]} -> {names[6 + PERMS[b][i]]}" for i in range(3)]
    facts = "\n".join(edges[j] for j in ORDERS[order])
    base = "<|im_start|>user\nUse only these arrows.\n" + facts + "\n"
    if arm == "direct":
        return (
            base
            + f"Start at {names[start]}. Follow exactly two arrows. Give only the final symbol."
            + END
            + "Answer:"
        )
    return (
        base
        + f"Start at {names[start]}. Write the full path of two arrows."
        + END
        + f"Path: {names[start]} ->"
    )


def evaluate(seq, picks):
    x = torch.tensor(seq, device=e.device)
    out = (
        e.model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=1)
        .logits[:, -1]
        .float()
        .cpu()
    )
    return out[:, picks], out.argmax(1).tolist()


def write(w, v, order, arm, rows, indices, seq):
    names = VOCABS[v]
    offset = 3 if arm == "middle" else 6
    picks = [e.answer(s) for s in names[offset : offset + 3]]
    logits, top = evaluate(seq, picks)
    for row, index, scores, token in zip(rows, indices, logits.tolist(), top):
        pred = scores.index(max(scores)) if scores.count(max(scores)) == 1 else -1
        w.writerow([v, order, *row, *path(row), arm, index, pred, token, *scores])


def run(size):
    with (ROOT / f"paths_{size}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "vocab",
                "order",
                "a",
                "b",
                "start",
                "mid",
                "end",
                "arm",
                "supplied",
                "pred",
                "top",
                "s0",
                "s1",
                "s2",
            ]
        )
        for v, order in product(range(2), repeat=2):
            ids = [e.answer(s) for s in VOCABS[v]]
            assert len(set(ids)) == 9
            for j in range(0, 108, 18):
                rows = cases()[j : j + 18]
                for arm in ("direct", "middle"):
                    seq = [e.ids(prompt(v, order, row, arm)) for row in rows]
                    write(w, v, order, arm, rows, [-1] * len(rows), seq)
                for d in range(3):
                    indices = [(path(r)[0] + d) % 3 for r in rows]
                    forced = [p + [ids[3 + i]] + e.ids(" ->") for p, i in zip(seq, indices)]
                    write(w, v, order, "trace", rows, indices, forced)
                f.flush()
                print(size, v, order, j, flush=True)
            (ROOT / f"tokens_{size}_{v}.txt").write_text(" ".join(map(str, ids)) + "\n")


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        size = int(sys.argv[1])
        e.init(size)
        run(size)
