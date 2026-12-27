"""BK. Separate the orthography, attribution and stipulated use of a French term."""

import csv
import sys
from pathlib import Path

import torch

from scripts.reuse import Batch, e

ROOT = Path("docs/reviews/writing")
WORDS = ["différence", "différance", "différonce", "différince"]
CONTEXTS = {
    "neutral": "",
    "delay": "In this fictional glossary the term below means that meaning is always postponed. Use this definition.\n",
    "contrast": "In this fictional glossary the term below means only a distinction between things, with no postponement. Use this definition.\n",
}
PROMPTS = {
    "author": [
        "Is this the special spelling coined by Jacques Derrida?",
        "Is this the unconventional spelling associated with Derrida?",
    ],
    "time": [
        "Does this term imply that meaning is deferred?",
        "Does this expression involve a delay in the arrival of meaning?",
    ],
    "contrast": [
        "Does it mean only a distinction without delay?",
        "Does its sense exclude any postponement?",
    ],
    "letter": [
        "Is the letter immediately after the r an a?",
        "Does this expression end in the letters ance?",
    ],
}


def make(context, q, p, i, split):
    head = e.ids("<|im_start|>user\n" + CONTEXTS[context] + "French term:")
    word = WORDS[i]
    pieces = e.ids(" différ") + e.ids(word[-4:]) if split else e.ids(" " + word)
    assert e.tok.decode(pieces) == " " + word
    if split:
        assert len(pieces) == 2
    tail = e.ids(
        "\n"
        + PROMPTS[q][p]
        + " Reply Yes or No.\nAnswer:<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer:"
    )
    return head + pieces + tail, len(head) + len(pieces) - 1


def run(size):
    rows = []
    with (ROOT / f"writing_{size}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["context", "task", "phrasing", "tokenization", "word", "block", "donor", "margin"])
        for ctx in CONTEXTS:
            for q in PROMPTS:
                if ctx != "neutral" and q in ("letter", "author"):
                    continue
                for p in (0, 1):
                    for i in range(4):
                        seq, _ = make(ctx, q, p, i, False)
                        rows.append(([ctx, q, p, "natural", WORDS[i], -1, WORDS[i]], seq))
                    b = Batch([make(ctx, q, p, i, True) for i in range(4)], ["Yes", "No"])
                    for i, y in enumerate(b.base):
                        w.writerow([ctx, q, p, "split", WORDS[i], -1, WORDS[i], float(y[0] - y[1])])
                    if ctx == "neutral" and p == 0:
                        for k in (0, 4, 8, 12, 19):
                            scores = b.patch(b, k, "end", [1, 0, 0, 1])
                            for i, y in enumerate(scores):
                                w.writerow(
                                    [
                                        ctx,
                                        q,
                                        p,
                                        "split",
                                        WORDS[i],
                                        k,
                                        WORDS[[1, 0, 0, 1][i]],
                                        float(y[0] - y[1]),
                                    ]
                                )
                f.flush()
                print(size, ctx, q, flush=True)
        for j in range(0, len(rows), 8):
            chunk = rows[j : j + 8]
            x = e.tok.pad([{"input_ids": seq} for _, seq in chunk], padding=True, return_tensors="pt").to(
                e.device
            )
            y = e.model(**x, use_cache=False, logits_to_keep=1).logits[:, -1].float().cpu()
            for (key, _), out in zip(chunk, y):
                w.writerow([*key, float(out[e.answer("Yes")] - out[e.answer("No")])])


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        size = int(sys.argv[1])
        e.init(size)
        run(size)
