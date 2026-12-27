import csv

from scripts.reuse import ROOT


def read(name):
    with (ROOT / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def test_transfer():
    pilot = [r for r in read("scores") if r["task"] == "size" and r["block"] == "19" and r["site"] == "cue"]
    assert len(pilot) == 40
    for r in pilot:
        assert (float(r["clean"]) * float(r["changed"]) < 0) == (r["source"] == "natural")
