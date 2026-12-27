"""Collect post-block 19 at the final answer cue in both role tasks."""

import csv
import sys
from itertools import product
from pathlib import Path

import torch

from scripts import bf_digits as bf
from scripts import bg_stations as bg
from scripts.number_words import e, key, prompt, render

ROOT = Path("docs/reviews/role-generalization")
CACHE = Path("runs/role_generalization")
FORMATS = ("digits", "words")


def items(task, fmt, s, x, y, ref):
    if task == "bf":
        for row in bf.pairs(bf.VALUES, s, x, ("low", "high")[y], bool(ref)):
            yield prompt(row, fmt)[0], key(*row)
    else:
        for v in bf.VALUES:
            pair = (v, 97 if ref else 21)[:: 1 - 2 * s]
            text = bg.format_prompt(*(render(i, fmt) for i in pair), x, y, ref)
            seq = e.ids(
                "<|im_start|>user\n"
                + text
                + "\nAnswer:<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer:"
            )
            yield seq, bg.expected(x, y)


def collect(task):
    cache = {}

    def save(m, args, out):
        cache["last"] = out[:, -1].float().cpu()

    hook = e.layers[19].register_forward_hook(save)
    states = {}
    picks = [e.answer(c) for c in "AB"]
    try:
        with (ROOT / f"{task}_scores.csv").open("w") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["fmt", "slot", "rule_or_origin", "side_or_question", "ref", "value", "key", "margin"])
            for ctx in product(FORMATS, *([range(2)] * 4)):
                ids, keys = zip(*items(task, *ctx))
                hs = []
                for start in (0, 24):
                    x = torch.tensor(ids[start : start + 24], device=e.device)
                    out = e.model(
                        input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=1
                    )
                    hs.append(cache["last"])
                    for i, (a, b) in enumerate(out.logits[:, -1].float().cpu()[:, picks].tolist(), start):
                        w.writerow([*ctx, bf.VALUES[i], keys[i], (a - b) * (1 - 2 * keys[i])])
                states[ctx] = torch.cat(hs)
                f.flush()
                print(task, ctx, flush=True)
    finally:
        hook.remove()
    CACHE.mkdir(exist_ok=True, parents=True)
    torch.save(states, CACHE / f"{task}.pt")


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        e.init(4)
        for task in sys.argv[1:] or ("bf", "bg"):
            collect(task)
