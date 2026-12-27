"""Vary whether a name or attribute must be output and how it is scored."""

import csv
import sys

import torch

from scripts.city_transfer import EN, QUESTIONS, ROOT, ZH, batch, e


def run(size):
    QUESTIONS.update(
        {
            "country": "Which country is this city in? Reply France or Italy.",
            "identity": "Is this city Paris or Rome? Reply Yes or No.",
            "spelling": "Does the city name start with P or R? Reply Yes or No.",
        }
    )
    sources = {s: batch(s, "france") for s in ("named", "zh_birth")}
    with (ROOT / f"controls_{size}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "question",
                "source",
                "block",
                "recipient",
                "donor",
                "yes",
                "no",
                *EN,
                *ZH,
                "X",
                "France",
                "Italy",
            ]
        )
        for q in QUESTIONS:
            target = batch("named", q)
            target.picks.extend(e.answer(x) for x in ("France", "Italy"))
            for k in (0, 4, 8, 12, 19):
                for s, donor in sources.items():
                    scores = target.patch(donor, k, "end", [j * 4 for j in range(4)] * 4)
                    for i, y in enumerate(scores.tolist()):
                        w.writerow([q, s, k, i // 4, i % 4, *y])
            print(size, q, flush=True)
            f.flush()


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        size = int(sys.argv[1])
        e.init(size)
        run(size)
