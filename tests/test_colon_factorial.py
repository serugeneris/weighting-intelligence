import csv
import itertools

import torch

from scripts import colon_factorial as exp
from scripts import colon_report as report


def test_counterfactual_targets():
    values = set()
    for lo, hi, below, between, above in exp.FAMILIES:
        assert 10 <= below < lo < between < hi < above <= 99
        values.update([lo, hi])
        for d in (0, 1):

            def switches(rule, a, d=d, lo=lo, triplet=(below, between, above)):
                return [exp.key(d, lo, b) != exp.key(rule, a, b) for b in triplet]

            assert switches(1 - d, lo) == [True, True, True]
            assert switches(d, hi) == [False, True, False]
            assert switches(1 - d, hi) == [True, False, True]
    assert len(values) == 16


def test_patch_indices_and_independence():
    h = torch.arange(4 * 20).reshape(4, 20, 1)

    def patch(arm):
        x = h.repeat_interleave(3, 0)
        for loc, values in exp.edits(arm, h, 3, 7, 20):
            x[:, loc] = values
        return x

    for arm in exp.ARMS:
        t, r, a = map(int, arm)
        x = patch(arm)
        for j, b in itertools.product(range(4), range(3)):
            actual = x[3 * j + b]
            expected = h[j].clone()
            expected[4:7] = h[j ^ (2 * t), 4:7]
            expected[19] = h[j ^ (2 * r + a), 19]
            assert torch.equal(actual, expected)
    assert torch.equal(patch("digits")[0, 15:17], h[1, 15:17])
    assert torch.equal(patch("compose")[0, 15:17], h[1, 15:17])
    assert torch.equal(patch("compose")[0, 19], h[2, 19])
    assert torch.equal(patch("first")[0, 13], h[2, 13])


def test_readout_constant_features():
    y = torch.tensor([[-1, 20], [1, 80]], dtype=torch.double)
    out = exp.ridge(torch.ones(2, 3), y, torch.ones(1, 3))
    assert out.tolist() == [[0.0, 50.0]]


def test_archived_summaries():
    root = report.ROOT
    for name, rows in [
        ("calibration", list(report.calibration(root / "probes.csv"))),
        (
            "summary",
            [
                r
                for file in ("native", "mapped", "compose", "depth")
                for r in report.summarize(root / (file + ".csv"))
            ],
        ),
        ("readout", list(report.probes(root / "probes.csv"))),
        (
            "contrasts",
            [r for file in ("native", "mapped") for r in report.differences(root / (file + ".csv"))],
        ),
    ]:
        with (root / (name + ".csv")).open() as f:
            assert list(csv.reader(f))[1:] == [list(map(str, r)) for r in rows]
