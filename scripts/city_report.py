"""Require both answers to identify a unique city. Score copying separately."""

import csv
from collections import defaultdict

from scripts.city_transfer import EN, ROOT, ZH, truth


def score(data):
    groups = defaultdict(dict)
    for r in data:
        key = (r["dest"], r["source"], r["site"], r["block"])
        groups[key].setdefault((int(r["recipient"]), int(r["donor"])), {})[r["question"]] = r
    for key, pairs in groups.items():
        if len(pairs) != 16 or any(len(q) != 3 for q in pairs.values()):
            continue
        sham = joint = original = english = chinese = alias = both = 0
        for (i, j), r in pairs.items():

            def correct(n, r=r):
                return all(
                    (float(r[q]["yes"]) - float(r[q]["no"])) * (1 if truth(q, n) else -1) > 0
                    for q in ("france", "capital")
                )

            if i == j:
                sham += correct(j)
                continue
            joint += correct(j)
            original += correct(i)
            names = {n: float(r["copy"][n]) for n in [*EN, *ZH, "X"]}
            winners = [n for n in names if names[n] == max(names.values())]
            english += winners == [EN[j]]
            chinese += winners == [ZH[j]]
            alias += winners == ["X"]
            both += correct(j) and winners in ([EN[j]], [ZH[j]])
        yield [*key, sham, joint, original, english, chinese, alias, both]


def run(size):
    with (ROOT / f"transfer_{size}.csv").open() as f, (ROOT / f"summary_{size}.csv").open("w") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(
            [
                "dest",
                "source",
                "site",
                "block",
                "same",
                "joint",
                "original",
                "english",
                "chinese",
                "alias",
                "joint_name",
            ]
        )
        w.writerows(score(csv.DictReader(f)))


if __name__ == "__main__":
    run(4)
