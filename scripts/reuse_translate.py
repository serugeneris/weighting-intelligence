"""Does an explicit intermediate numeral help comparison?"""

import csv

import torch

from scripts.number_words import render
from scripts.reuse import Batch, e
from scripts.reuse_factorial import margin
from scripts.reuse_order import ROOT, STEMS

VALUES = [42, 44, 47, 48, 82, 84, 87, 88]
CUTS = [43, 46, 60, 83, 86]
END = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def spell(v):
    return STEMS[v % 10] + "und" + STEMS[v // 10] + "zig"


def convert(hint=""):
    seq = [
        e.ids(
            "<|im_start|>user\n" + hint + "Write this German number in digits: " + spell(v) + END + "Digits: "
        )
        for v in VALUES
    ]
    x = torch.tensor(seq, device=e.device)
    picks = [e.ids(str(n))[0] for n in range(10)]
    generated = [""] * len(VALUES)
    free = [True] * len(VALUES)
    for _ in range(2):
        scores = (
            e.model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=1)
            .logits[:, -1]
            .float()
            .cpu()
        )
        chosen = scores[:, picks].argmax(dim=1).tolist()
        for i, d in enumerate(chosen):
            generated[i] += str(d)
            free[i] &= int(scores[i].argmax()) == picks[d]
        x = torch.cat([x, torch.tensor([[picks[d]] for d in chosen], device=e.device)], dim=1)
    print(generated, free, flush=True)
    return generated, free


def question(text, c, hint=""):
    seq = e.ids(
        f"<|im_start|>user\n{hint}Number: {text}\nIs it greater than {c}? Reply Yes or No.\nAnswer:"
        + END
        + "Answer:"
    )
    return seq, len(seq) - 2


def run():
    generated, free = convert()
    with (ROOT / "translation.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["v", "generated", "free", "cut", "arm", "margin"])
        for arm in ("direct", "english", "digits", "generated", "only", "wrong", "blank", "oracle"):
            texts = []
            for v, d in zip(VALUES, generated):
                word = spell(v)
                other = v + 40 if v < 50 else v - 40
                texts.append(
                    {
                        "direct": word,
                        "english": render(v, "words"),
                        "digits": str(v),
                        "generated": word + "\nDigits: " + d,
                        "only": d,
                        "wrong": word + "\nDigits: " + str(other),
                        "blank": word + "\nDigits: ??",
                        "oracle": word + "\nDigits: " + str(v),
                    }[arm]
                )
            count = 0
            for c in CUTS:
                scores = margin(Batch([question(text, c) for text in texts], ["Yes", "No"]).base)
                for v, d, g, s in zip(VALUES, generated, free, scores):
                    count += int(s * (1 if v > c else -1) > 0)
                    w.writerow([v, d, g, c, arm, s])
            f.flush()
            print(arm, count, flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        e.init(4)
        run()
