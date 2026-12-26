import csv

import torch

from scripts.residue import TEST, TRAIN, cases, changes, key
from scripts.residue_readout import stimuli
from scripts.residue_report import HEADER, ROOT, summary
from scripts.residue_scalar import donors


def test_crossed_controls():
    assert not ({x for f in TRAIN for x in f} & {x for f in TEST for x in f})
    answers = []
    for family in TEST:
        labels = [key(*row) for row in cases(family)]
        for i in range(8):
            assert labels[i] != labels[i ^ 1]
            for j in (8 + i, 16 + i):
                assert labels[j] == labels[j ^ 1] != labels[j ^ 2]
        answers.extend(labels[:8])
    for i, a in enumerate(answers):
        for mask, j in enumerate(donors(i)):
            assert j // 8 != i // 8
            assert (answers[j] != a) == (mask in (1, 2))


def test_projection_and_value_directions():
    h = torch.arange(3 * 8 * 5 * 2, dtype=torch.float32).reshape(3, 8, 5, 2)
    axis = torch.tensor([[1.0, 0.0]] * 3)
    edits = {(name, t): v for name, t, v in changes(h, 2, axis)}
    assert torch.equal(edits["winner", 0] + edits["rest", 0], edits["suffix", 0])
    assert not edits["winner", 0][:, :, 1].any()
    assert not edits["winner_last", 0][:, :-1].any()
    assert torch.equal(edits["cross_all", 0][0], h[1, 3] - h[1, 2])
    assert torch.equal(edits["outside_all", 1][1], h[2, 2] - h[2, 3])


def test_stimuli_and_report():
    for i in range(8):
        for slot in range(2):
            for d in range(2):
                rows = stimuli("digit", i, slot, d)
                assert len({key(*row) for row in rows}) == 1
                assert [row[slot + 1] % 10 for row in rows] == list(range(10))
                a, b = stimuli("shift", i, slot, d)
                assert b[1] - a[1] == b[2] - a[2] == 40
    with (ROOT / "summary.csv").open() as f:
        assert list(csv.reader(f)) == [HEADER] + [list(map(str, row)) for row in summary()]
