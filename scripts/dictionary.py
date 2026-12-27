"""BM. Hold a donor state fixed while permuting the recipient's dictionary."""

import csv
import sys
from itertools import product
from pathlib import Path

import torch

from scripts.chains import END, PERMS, VOCABS, e
from scripts.chains_interchange import pred
from scripts.reuse import Batch

ROOT = Path("docs/reviews/dictionary")
SITES = {"end": (0, 8, 12, 18), "cue": (8, 15, 18, 19, 23)}
CASES = list(product(range(6), repeat=2))


def design(v, b, p):
    # b determines all features except the bilingual matches.
    foreign = (b + v) % 3
    original = (b // 2 + v) % 3
    second = PERMS[b]
    native = PERMS[p][foreign]
    source = second[(original + (1 if v == 0 else 2)) % 3]
    return foreign, original, native, second[original], source, second[native]


def render(v, b, p, arm, layout=0):
    foreign, original, native, _, source, _ = design(v, b, p)
    local = VOCABS[v][3:6]
    other = VOCABS[1 - v][3:6]
    ends = VOCABS[v][6:]
    intro = "<|im_start|>user\n"
    if arm == "source":
        # Put the donor's relevant row at the recipient's original row.
        src = [(foreign + i - original) % 3 for i in range(3)]
        table = [f" {other[j]} -> {ends[(source + j - foreign) % 3]}" for j in src]
        base = intro + "Rules:\n" + "\n".join(table)
        start = other[foreign]
    else:
        order = [(j + b // 3 + layout) % 3 for j in range(3)]
        dictionary = [f" {other[j]} = {local[PERMS[p][j]]}" for j in order]
        table = [f" {local[j]} -> {ends[PERMS[b][j]]}" for j in range(3)]
        base = (
            intro
            + "Dictionary of equivalent symbols:\n"
            + "\n".join(dictionary)
            + "\nRules:\n"
            + "\n".join(table)
        )
        start = local[original] if arm == "recipient" else other[foreign]
    assert all(len(e.ids(row)) == 3 for row in table)
    if arm in ("translate", "written"):
        text = (
            base
            + "\nTranslate the starting symbol using the dictionary, then follow one arrow."
            + END
            + "Path: "
            + start
            + " ="
        )
        if arm == "written":
            text += " " + local[native] + " ->"
    else:
        text = (
            base
            + "\nFollow one arrow from the starting symbol. Give only the endpoint."
            + END
            + "Path: "
            + start
            + " ->"
        )
    ids = e.ids(text)
    if arm in ("source", "recipient", "visible"):
        assert ids[-2:] == [e.answer(start), e.answer("->")]
    return ids, len(ids) - 2


def batch(v, grid, arm, layout):
    extra = {}

    def capture(m, args, out):
        extra[18] = out.clone()

    handle = e.layers[18].register_forward_hook(capture)
    try:
        items = [render(v, b, p, arm, layout) for b, p in grid]
        choices = VOCABS[v][3:6] if arm == "translate" else VOCABS[v][6:]
        result = Batch(items, choices)
        result.states.update(extra)
        return result
    finally:
        handle.remove()


def run(size, layout):
    with (ROOT / f"trials_{size}_{layout}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "v",
                "b",
                "p",
                "foreign",
                "local",
                "translation",
                "original",
                "donor",
                "target",
                "arm",
                "block",
                "pred",
                "s0",
                "s1",
                "s2",
            ]
        )
        for v in (0, 1):
            source = batch(v, [(b, 0) for b in range(6)], "source", layout)
            for offset in (0, 18):
                grid = CASES[offset : offset + 18]

                def save(arm, k, y, w=w, v=v, grid=grid):
                    for (b, p), scores in zip(grid, y):
                        w.writerow([v, b, p, *design(v, b, p), arm, k, pred(scores), *scores.tolist()])

                ix = [b for b, p in grid]
                save("source", -1, source.base[ix])
                for arm in ("visible", "translate", "written", "recipient"):
                    dest = batch(v, grid, arm, layout)
                    save(arm, -1, dest.base)
                for site, blocks in SITES.items():
                    for k in blocks:
                        save(site, k, dest.patch(source, k, site, ix))
                print(size, layout, v, offset, flush=True)
                f.flush()


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        size = int(sys.argv[1])
        e.init(size)
        for layout in range(2):
            run(size, layout)
