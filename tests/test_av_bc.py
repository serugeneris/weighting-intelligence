import csv
from collections import Counter

import torch

from scripts import exp_av_bc as exp
from scripts.av_bc_report import ROOT, SIZES, summarize


def test_balanced_number_rules():
    for donor in (False, True):
        clean = exp.aw_clean(donor)
        assert Counter((r["direction"], r["key"]) for r in clean) == {
            (d, k): 12 for d in range(2) for k in range(2)
        }
        for lo, hi in zip(clean[::2], clean[1::2]):
            assert lo["suffix"] == hi["suffix"]
            a, b = [int(s[3:]) for s in lo["suffix"].splitlines()[:2]]
            assert lo["key"] == int(b < a)
            assert hi["key"] == int(b > a)
    assert set(exp.fit_texts()).isdisjoint(exp.donor_inputs()[len(exp.fit_texts()) :])


def test_image_flip_has_identical_ink():
    for i in [0, 1, 22, 23]:
        a, b = (exp.image_patches(i, d).reshape(256, 3, 2, 16, 16) for d in (0, 1))
        assert torch.equal(a[:, [2, 1, 0]], b)
        assert not torch.equal(a, b)
        assert torch.equal(a.sum((0, 2, 3, 4)), b.sum((0, 2, 3, 4)))


def test_puzzle_controls():
    ba, bb, controls = exp.puzzle_rows([f"word{i}" for i in range(288)])
    assert len(bb) == 48 and len(controls) == 144
    for i in range(24):
        first, second = ba[8 * i : 8 * i + 4], ba[8 * i + 4 : 8 * i + 8]
        assert first[1]["prefix"] == second[1]["prefix"]
        assert first[0]["suffix"] == second[0]["suffix"]
        assert first[0]["key"] != second[0]["key"]
        assert first[0]["prefix"] != second[0]["prefix"]


def test_archive_matches_summary():
    rows = list(summarize(ROOT / "scores.csv"))
    with (ROOT / "summary.csv").open() as f:
        saved = list(csv.reader(f))[1:]
    assert [list(map(str, row)) for row in rows] == saved
    for run, n in SIZES.items():
        assert sum(row[3] for row in rows if row[0] == run) == n


def test_control_counts_and_matched_followup():
    by_arm = {}
    for run, arm, layer, n, wins, ties, *_ in summarize(ROOT / "scores.csv"):
        if run in ("AY-controls", "AY-early") and arm.startswith("held-"):
            _, alignment, direction = arm.split("-")
            by_arm.setdefault(alignment, {})[direction] = wins if direction == "same" else n - wins - ties
    assert by_arm["fit"] == by_arm["copula"] == {"same": 48, "opposite": 48}
    nulls = [sum(d.values()) for k, d in by_arm.items() if k.startswith("shuffle")]
    assert (len(nulls), min(nulls), max(nulls)) == (9, 34, 64)
    assert {tuple(sorted(p)) for p in exp.pairs()}.isdisjoint(tuple(sorted(p)) for p in exp.pairs(5701))
