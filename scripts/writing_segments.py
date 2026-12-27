"""Unpadded comparisons of identical text with forced token boundaries."""

import csv
import sys
from collections import defaultdict

import torch

from scripts.writing import PROMPTS, ROOT, WORDS, e


def parts(word):
    return {
        "natural": [" " + word],
        "root": [" différ", word[-4:]],
        "letter": [" différ", word[-4], "nce"],
        "stem": [" diff", "ér", word[-4:]],
        "short": [" diff", "é", "r", word[-4:]],
    }


def run(size):
    prompts = (
        PROMPTS["author"]
        + [
            "Is this the standard French spelling for an ordinary difference?",
            "Is this the usual French spelling rather than a special coinage?",
        ]
        + PROMPTS["time"]
    )
    groups = defaultdict(list)
    for q, prompt in enumerate(prompts):
        for word in WORDS:
            for arm, pieces in parts(word).items():
                tokens = [token for x in pieces for token in e.ids(x)]
                seq = (
                    e.ids("<|im_start|>user\nFrench term:")
                    + tokens
                    + e.ids(
                        "\n"
                        + prompt
                        + " Reply Yes or No.\nAnswer:<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer:"
                    )
                )
                assert e.tok.decode(tokens) == " " + word
                assert len(pieces) == len(tokens) or arm == "natural"
                groups[len(seq)].append(([q, word, arm, " ".join(map(str, tokens))], seq))
    with (ROOT / f"segments_{size}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["q", "word", "arm", "ids", "yes", "no"])
        for rows in groups.values():
            for start in range(0, len(rows), 8):
                chunk = rows[start : start + 8]
                x = torch.tensor([seq for _, seq in chunk], device=e.device)
                y = (
                    e.model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=1)
                    .logits[:, -1]
                    .float()
                    .cpu()
                )
                for (key, _), out in zip(chunk, y):
                    w.writerow([*key, float(out[e.answer("Yes")]), float(out[e.answer("No")])])
            f.flush()


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        size = int(sys.argv[1])
        e.init(size)
        run(size)
