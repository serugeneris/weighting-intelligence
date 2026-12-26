import csv

import torch

from scripts import judgment as j
from scripts.judgment_report import HEADER, ROOT, read, summarize, threshold


def test_prompt_alignment(monkeypatch):
    def encode(text):
        for i, word in enumerate(("smaller", "larger", "menor", "mayor", "petit", "grand")):
            text = text.replace(word, chr(200 + i))
        return list(map(ord, text))

    monkeypatch.setattr(j.e, "ids", encode)
    monkeypatch.setattr(j.e, "sep", [10], raising=False)
    for lang in range(3):
        rows = list(j.examples(lang))
        for n, (row, seq, pos) in enumerate(rows):
            other = list(j.examples(lang, "BA"))[n][1]
            assert [chr(y) for x, y in zip(seq, other) if x != y] == ["B", "A"]
            assert [seq[t] for t in pos] == encode(str(row[4]) + str(row[5]))
            for mask in range(8):
                donor = rows[n ^ mask][0]
                assert (row[1] != donor[1]) == bool(mask & 4)
                assert (row[-1] != donor[-1]) == ((mask & 3) in (1, 2))


def test_swap_sites():
    r = j.Replay.__new__(j.Replay)
    x = torch.arange(20).reshape(2, 10, 1)
    r.states = {0: x}
    r.digits = [1, 2, 5, 6]
    r.end = 7
    r.flip = {1: torch.tensor([1, 0])}
    r.replay = lambda k, h: h[0, :, 0].tolist()
    assert r.swap(0, "direct") == [0, 5, 6, 3, 4, 1, 2, 7, 8, 9]
    assert r.swap(0, "digits") == [0, 11, 12, 3, 4, 15, 16, 7, 8, 9]
    assert r.swap(0, "prefix") == [10, 11, 12, 13, 14, 15, 16, 7, 8, 9]
    assert r.swap(0, "suffix") == [0, 1, 2, 3, 4, 5, 6, 17, 18, 19]


def test_paired_replays_and_summary():
    g = read(ROOT / "sweep.csv")
    for k in range(-1, 32):
        for (i, d, o, s), v in g[k, "prefix"].items():
            assert g[k, "suffix"][i, d, 1 - o, s] == -v
    rows = [r for stage in j.STAGES for r in summarize(ROOT / f"{stage}.csv")]
    with (ROOT / "summary.csv").open() as f:
        assert list(csv.reader(f)) == [HEADER] + [list(map(str, r)) for r in rows]
    assert threshold(rows, "prefix", 5) == 19
    assert all(r[5] == 48 for r in rows if r[2] == "identity")
    assert all(r[4] == 48 for r in rows if r[2] == "whole")
