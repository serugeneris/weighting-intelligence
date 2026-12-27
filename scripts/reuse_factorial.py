"""Change tens and units independently and transfer the same states to three tasks."""

import csv

import torch

from scripts.reuse import ROOT, Batch, comparison, e, truth

GRID = [32, 39, 42, 49, 52, 59, 62, 69]
QUESTIONS = {
    "size": ("Is it greater than 50? Reply Yes or No.", ["Yes", "No"]),
    "mixed": ("Is it greater than 46? Reply Yes or No.", ["Yes", "No"]),
    "even": ("Is this number even or odd? Reply Even or Odd.", ["Even", "Odd"]),
}


def query(v, text):
    head = e.ids(f"<|im_start|>user\nNumber: {v}")
    tail = e.ids("\n" + text + "\nAnswer:<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer:")
    assert head[-2:] == e.ids(str(v)) and tail[0] == e.ids("\n")[0]
    return head + tail, len(head) - 1


def source(fmt, opp):
    items = [comparison(v, opp, fmt) for v in GRID]
    donor = Batch(items, "AB")
    pick = int(opp == 83)
    assert (donor.base[:, pick] > donor.base[:, 1 - pick]).all()
    if fmt == "words":
        from scripts.number_words import render

        for (seq, end), v in zip(items, GRID):
            assert e.tok.decode(seq[end - 1 : end + 1]).strip() == render(v, fmt)
    return donor


def margin(y):
    return (y[:, 0] - y[:, 1]).tolist()


def run():
    donors = {
        (fmt, role): source(fmt, opp)
        for fmt in ("digits", "words")
        for role, opp in (("win", 83), ("lose", 21))
    }
    with (ROOT / "factorial.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "task",
                "source",
                "role",
                "block",
                "site",
                "recipient",
                "donor",
                "clean",
                "same",
                "changed",
                "change",
            ]
        )
        for task, (text, answers) in QUESTIONS.items():
            dest = Batch([query(v, text) for v in GRID], answers)
            base = margin(dest.base)
            print(task, base, [truth(task, v) for v in GRID], flush=True)
            for k in (4, 8, 19):
                for (fmt, role), donor in {("natural", "none"): dest, **donors}.items():
                    same = margin(dest.patch(donor, k, "span", slice(None)))
                    for label, mask in (("tens", 4), ("units", 1), ("both", 5)):
                        swap = [i ^ mask for i in range(len(GRID))]
                        changed = margin(dest.patch(donor, k, "span", swap))
                        for i, v in enumerate(GRID):
                            w.writerow(
                                [
                                    task,
                                    fmt,
                                    role,
                                    k,
                                    "span",
                                    v,
                                    GRID[swap[i]],
                                    base[i],
                                    same[i],
                                    changed[i],
                                    label,
                                ]
                            )
                f.flush()
                print(task, k, flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        e.init(4)
        run()
