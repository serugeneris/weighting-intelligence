import csv

from scripts.writing import ROOT, WORDS
from scripts.writing_segments import parts


def read(name):
    with (ROOT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def test_segments():
    for word in WORDS:
        assert all("".join(p) == " " + word for p in parts(word).values())
    for size in (2, 4):
        rows = read(f"segments_{size}")
        margins = {(r["word"], r["arm"], int(r["q"])): float(r["yes"]) - float(r["no"]) for r in rows}
        assert len(margins) == 120
        for q in (0, 1):
            assert all((margins[word, "natural", q] > 0) == (word == WORDS[1]) for word in WORDS)
        if size == 4:
            for q in range(4):
                assert margins[WORDS[0], "natural", q] * margins[WORDS[0], "root", q] < 0
            for q in (0, 1):
                assert margins[WORDS[1], "stem", q] < 0 < margins[WORDS[1], "letter", q]


def test_stipulation():
    for size in (2, 4):
        rows = read(f"writing_{size}")
        assert len(rows) == 208
        items = [
            r
            for r in rows
            if r["context"] != "neutral" and r["task"] == "time" and r["tokenization"] == "natural"
        ]
        assert len(items) == 16
        for r in items:
            assert float(r["margin"]) * (1 if r["context"] == "delay" else -1) > 0
