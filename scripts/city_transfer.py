"""BH/BI. Does an entity state transfer more than its spelling?"""

import csv
import sys
from pathlib import Path

import torch

from scripts.reuse import Batch, e

ROOT = Path("docs/reviews/cities")
EN = ["Paris", "Lyon", "Rome", "Milan"]
ZH = ["巴黎", "里昂", "罗马", "米兰"]
QUESTIONS = {
    "france": "Is this city in France? Reply Yes or No.",
    "capital": "Is this city a national capital? Reply Yes or No.",
    "copy": "Repeat the city name exactly as written.",
}
PREFIXES = {
    "en_birth": "Birthplace: ",
    "en_trip": "Destination: ",
    "zh_birth": "出生地：",
    "zh_trip": "目的地：",
}
LAYERS = (0, 4, 8, 12, 15, 19)


def truth(q, i):
    return i < 2 if q == "france" else i % 2 == 0


def head(kind, i):
    if kind == "named":
        text = "City: " + EN[i]
    elif kind == "alias":
        text = "In this puzzle, X stands for " + EN[i] + ".\nCity: X"
    elif kind == "zh_alias":
        text = "在这个谜题中，X代表" + ZH[i] + "。\n城市： X"
    else:
        text = PREFIXES[kind] + (ZH if kind.startswith("zh") else EN)[i]
    result = e.ids("<|im_start|>user\n" + text)
    assert e.tok.decode([result[-1]]).strip() == (
        "X" if kind.endswith("alias") else (ZH if kind.startswith("zh") else EN)[i]
    )
    return result


def batch(kind, q):
    tail = e.ids(
        "\n" + QUESTIONS[q] + "\nAnswer:<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer:"
    )
    assert tail[0] == e.ids("\n")[0]
    seq = []
    for i in range(4):
        prefix = head(kind, i)
        seq.extend([(prefix + tail, len(prefix) - 1)] * 4)
    b = Batch(seq, ["Yes", "No"])
    b.picks += [e.answer(v) for v in EN] + [e.ids(v)[0] for v in ZH] + [e.answer("X")]
    assert len(set(b.picks)) == 11
    return b


def run(size):
    with (ROOT / f"transfer_{size}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["dest", "question", "source", "block", "site", "recipient", "donor", "yes", "no", *EN, *ZH, "X"]
        )
        for dest, sources in [
            ("named", ["named", *PREFIXES, "alias", "zh_alias"]),
            ("alias", ["alias", "zh_alias"]),
        ]:
            donors = {s: batch(s, "france") for s in sources}
            for q in QUESTIONS:
                target = batch(dest, q)
                for k in LAYERS:
                    for s, donor in donors.items():
                        for site in ("end", "line", "pair") if s.endswith("alias") else ("end",):
                            if site == "pair":
                                for b in [target, donor]:
                                    b.sites["pair"] = b.sites["end"] + b.sites["line"]
                            scores = target.patch(donor, k, site, [j * 4 for j in range(4)] * 4)
                            for i, y in enumerate(scores.tolist()):
                                w.writerow([dest, q, s, k, site, i // 4, i % 4, *y])
                    f.flush()
                    print(size, dest, q, k, flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        size = int(sys.argv[1])
        e.init(size)
        run(size)
