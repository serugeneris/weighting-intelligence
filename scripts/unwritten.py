"""BP. Transfer a single pre-output state into a comparison with no candidate list."""

import argparse
import csv
import random
from collections import defaultdict
from itertools import product
from pathlib import Path

import torch
from torch.nn.functional import normalize

from scripts.bypass import forward, weights
from scripts.chains import END, e
from scripts.number_words import render

ROOT = Path("docs/reviews/unwritten")
TEST = [23, 25, 33, 35, 43, 45]
TRAIN = [n for n in range(21, 100) if n % 10 and n not in TEST]
CUTS = [22, 24, 26, 32, 34, 36, 42, 44, 46]
HEAD = "<|im_start|>user\nNumber: "
BATCH = 12


def donor(n, addend=None):
    if addend == "training":
        addend = random.Random(703 + n).choice([11, 12, 13, 14, 15, 17, 19, 20])
    if addend:
        return f"<|im_start|>user\nCalculate in digits: {n - addend} + {addend}" + END + "Digits: "
    return "<|im_start|>user\nWrite in digits: " + render(n, "words") + END + "Digits: "


def tail(op, cut):
    return f"\nIs it {op} than {cut}? Reply Yes or No.\nAnswer:" + END + "Answer:"


def collect(numbers, addend=None):
    groups = defaultdict(list)
    for n in numbers:
        ids = e.ids(donor(n, addend))
        assert e.ids(donor(n, addend) + str(n)) == ids + e.ids(str(n))
        groups[len(ids)].append((n, ids))
    states = {}
    for items in groups.values():
        for j in range(0, len(items), BATCH):
            nums, seq = zip(*items[j : j + BATCH])
            h = {}
            top = forward(seq, h).argmax(1).tolist()
            states.update(zip(nums, zip(h[19], top)))
    return torch.stack([states[n][0] for n in numbers]), [states[n][1] for n in numbers]


def methods(size, addend, matched):
    ids = [e.ids(str(d))[0] for d in range(10)]
    assert all(e.ids(str(n)) == [ids[n // 10], ids[n % 10]] for n in TRAIN + TEST)
    digits = e.model.model.embed_tokens(torch.tensor(ids, device=e.device)).float().cpu()
    x, _ = collect(TRAIN, "training" if matched else None)
    z, tops = collect(TEST, addend)
    y = digits[torch.tensor([[n // 10, n % 10] for n in TRAIN])].flatten(1)
    alpha = weights(x, z)
    mean = y.mean(0)
    mapped = (mean + alpha @ (y - mean)).reshape(len(TEST), 2, -1)
    shuffle = torch.randperm(len(TRAIN), generator=torch.Generator().manual_seed(17))
    shuffled = (mean + alpha @ (y[shuffle] - mean)).reshape_as(mapped)
    nearest = (normalize(mapped, dim=-1) @ normalize(digits).T).argmax(-1)
    with (ROOT / f"donors_{size}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["number", "first_top_id", "first_correct", "nearest_tens", "nearest_units"])
        for n, top, pair in zip(TEST, tops, nearest.tolist()):
            print(n, top == ids[n // 10], pair, flush=True)
            w.writerow([n, top, int(top == ids[n // 10]), *pair])
    swapped = mapped.clone()
    swapped[:, 1] = mapped[[i ^ 1 for i in range(len(TEST))], 1]
    return {
        "mapped": mapped,
        "swap_units": swapped,
        "scaled": normalize(mapped, dim=-1) * digits.norm(dim=1).mean(),
        "exact": digits[torch.tensor([[n // 10, n % 10] for n in TEST])],
        "nearest_digits": digits[nearest],
        "shuffled": shuffled,
        "mean": mean.reshape(1, 2, -1).expand_as(mapped),
    }


def run(size, addend=None, matched=False):
    if addend:
        size = f"{size}_plus{addend}"
    if matched:
        size += "_matched"
    vectors = methods(size, addend, matched)
    picks = [e.answer(s) for s in ("Yes", "No")]
    prefix = e.ids(HEAD)
    embed = e.model.model.embed_tokens
    with (ROOT / f"scores_{size}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["method", "number", "op", "cut", "yes", "margin", "top_id", "top_correct"])
        for name, bank in vectors.items():
            if addend and name not in ("mapped", "nearest_digits", "swap_units"):
                continue
            rows = list(product(["greater", "less"], CUTS, range(len(TEST))))
            for j in range(0, len(rows), BATCH):
                batch = rows[j : j + BATCH]
                suffix = [e.ids(tail(op, cut)) for op, cut, _ in batch]
                left = embed(torch.tensor([prefix] * len(batch), device=e.device))
                right = embed(torch.tensor(suffix, device=e.device))
                middle = bank[[i for _, _, i in batch]].to(left)
                h = torch.cat([left, middle, right], dim=1)
                logits = (
                    e.model(
                        inputs_embeds=h,
                        use_cache=False,
                        logits_to_keep=1,
                        attention_mask=torch.ones(h.shape[:2], dtype=torch.long, device=e.device),
                    )
                    .logits[:, -1]
                    .float()
                    .cpu()
                )
                for (op, cut, i), scores in zip(batch, logits):
                    n = TEST[i]
                    yes = n > cut if op == "greater" else n < cut
                    top = int(scores.argmax())
                    margin = float(scores[picks[0]] - scores[picks[1]])
                    w.writerow([name, n, op, cut, int(yes), margin, top, int(top == picks[int(not yes)])])
            f.flush()
            print(name, flush=True)


def check_donors(size):
    # Independent continuation check. No generated token is used by the transfer.
    with (ROOT / f"continuations_{size}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["addend", "number", "first_id", "second_id", "correct"])
        for addend in (None, 18, 16):
            groups = defaultdict(list)
            for n in TEST:
                seq = e.ids(donor(n, addend))
                groups[len(seq)].append((n, seq))
            for items in groups.values():
                numbers, prompts = zip(*items)
                first = forward(prompts).argmax(1).tolist()
                second = forward([p + [t] for p, t in zip(prompts, first)]).argmax(1).tolist()
                for n, a, b in zip(numbers, first, second):
                    w.writerow([addend, n, a, b, int([a, b] == e.ids(str(n)))])


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("size", type=int)
        parser.add_argument("--check-only", action="store_true")
        parser.add_argument("--sums", action="store_true", help="Also test arithmetic donors with both fits")
        args = parser.parse_args()
        e.init(args.size)
        if args.check_only:
            check_donors(args.size)
            raise SystemExit
        run(args.size)
        if args.sums:
            for matched, addend in product((False, True), (18, 16)):
                run(args.size, addend, matched)
            check_donors(args.size)
