"""Check framing before interpreting failures with German number words."""

import csv
from itertools import product

import torch

from scripts.reuse import Batch, e
from scripts.reuse_factorial import margin
from scripts.reuse_order import ROOT, STEMS
from scripts.reuse_roots import CUTS, VALUES

FRAMES = {
    "label": ("German number: ", "Is it greater than {}? Reply Yes or No.", ["Yes", "No"]),
    "convert": (
        "Read the German number and convert it to digits before comparing.\nNumber: ",
        "Is it greater than {}? Reply Yes or No.",
        ["Yes", "No"],
    ),
    "german": ("Zahl: ", "Ist diese Zahl größer als {}? Antworte mit Ja oder Nein.", ["Ja", "Nein"]),
    "german_label": (
        "Deutsche Zahl: ",
        "Ist diese Zahl größer als {}? Antworte mit Ja oder Nein.",
        ["Ja", "Nein"],
    ),
}


def make(v, c, frame):
    intro, question, _ = FRAMES[frame]
    parts = [STEMS[v % 10], "und", STEMS[v // 10], "zig"]
    head = e.ids("<|im_start|>user\n" + intro + "".join(parts))
    assert [e.tok.decode([i]).strip() for i in head[-4:]] == parts
    answer = "Antwort:" if frame.startswith("german") else "Answer:"
    tail = e.ids(
        "\n"
        + question.format(c)
        + "\n"
        + answer
        + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        + answer
    )
    return head + tail, len(head) - 1


def run():
    with (ROOT / "frames.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["frame", "v", "cut", "margin"])
        for frame, (_, _, answers) in FRAMES.items():
            rows = list(product(VALUES, CUTS))
            batch = Batch([make(v, c, frame) for v, c in rows], answers)
            scores = margin(batch.base)
            for (v, c), s in zip(rows, scores):
                w.writerow([frame, v, c, s])
            print(frame, scores, flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        e.init(4)
        run()
