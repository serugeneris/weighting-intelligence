"""BI. Does a German number survive transfer in surface or decimal order?"""

import csv
from pathlib import Path

import torch

from scripts.number_words import render
from scripts.reuse import Batch, e
from scripts.reuse_factorial import margin

ROOT = Path("docs/reviews/order")
VALUES = [42, 47, 82, 87]
STEMS = {2: "zwei", 4: "vier", 7: "sieben", 8: "acht"}
BLOCKS = (0, 1, 2, 4, 8, 12, 19)


def reverse(v):
    return 10 * (v % 10) + v // 10


def items():
    for v in VALUES:
        for n in (v, reverse(v)):
            for cut in (n - 1, n):
                yield v, cut


def make(v, cut, fmt):
    if fmt == "de":
        parts = [STEMS[v % 10], "und", STEMS[v // 10], "zig"]
        value = "".join(parts)
    elif fmt == "en":
        value = render(v, "words")
    else:
        value = str(v)
    head = e.ids("<|im_start|>user\nNumber: " + value)
    if fmt == "de":
        assert [e.tok.decode([i]).strip() for i in head[-4:]] == parts
    else:
        assert e.tok.decode(head[-2:]).strip() == value
    tail = e.ids(
        f"\nIs it greater than {cut}? Reply Yes or No.\nAnswer:<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer:"
    )
    assert tail[0] == e.ids("\n")[0]
    return head + tail, len(head) - 1


def run():
    rows = list(items())
    donors = {}
    for fmt in ("de", "en", "digits", "reverse"):
        seq = [make(reverse(v) if fmt == "reverse" else v, c, fmt) for v, c in rows]
        donors[fmt] = Batch(seq, ["Yes", "No"])
    with (ROOT / "scores.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["v", "cut", "recipient", "block", "arm", "clean", "de", "en", "digits", "reverse", "edited"]
        )
        for rec in (11, 99):
            dest = Batch([make(rec, c, "digits") for _, c in rows], ["Yes", "No"])
            end = dest.sites["end"][0]
            for k in BLOCKS:
                for arm, fmt, offsets in [
                    ("digits", "digits", [-1, 0]),
                    ("reverse", "reverse", [-1, 0]),
                    ("english", "en", [-1, 0]),
                    ("surface", "de", [-3, -1]),
                    ("value", "de", [-1, -3]),
                    ("suffix", "de", [0]),
                    ("line", "de", [1]),
                    ("digit_line", "digits", [1]),
                ]:
                    src = donors[fmt]
                    positions = [src.sites["end"][0] + off for off in offsets]
                    where = [end - 1, end] if len(offsets) == 2 else [end + offsets[0]]
                    h = dest.states[k].clone()
                    h[:, where] = src.states[k][:, positions]
                    scores = [margin(b.base) for b in [dest, *donors.values()]] + [margin(dest.replay(k, h))]
                    for (v, c), ys in zip(rows, zip(*scores)):
                        w.writerow([v, c, rec, k, arm, *ys])
                f.flush()
                print(rec, k, flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        e.init(4)
        run()
