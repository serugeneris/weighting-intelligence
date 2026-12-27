"""BM split task. The translation prompt never sees the downstream rule."""

import csv
import sys

import torch

from scripts.chains import END, PERMS, VOCABS, e
from scripts.chains_interchange import pred
from scripts.dictionary import CASES, ROOT, design
from scripts.reuse import Batch


def parts(v, b, p, arm, options=False):
    foreign, original, native, *_ = design(v, b, p)
    local = VOCABS[v][3:6]
    if arm == "predict":
        left = VOCABS[1 - v][3:6]
        right = local
        mapping = PERMS[p]
        order = [(j + b // 3) % 3 for j in range(3)]
        start = foreign
    else:
        left = local
        right = VOCABS[v][6:]
        mapping = PERMS[b]
        order = list(range(3))
        start = original if arm == "recipient" else native
    facts = "\n".join(f" {left[i]} -> {right[mapping[i]]}" for i in order)
    text = (
        "<|im_start|>user\nRules:\n"
        + facts
        + "\nFollow one arrow from the starting symbol. Give only the endpoint."
        + (" Choose from:" + "".join(" " + name for name in right) + "." if options else "")
        + END
        + "Path: "
        + left[start]
        + " ->"
    )
    ids = e.ids(text)
    assert ids[-2:] == [e.answer(left[start]), e.answer("->")]
    return ids, len(ids) - 2


def run(options=False):
    name = "options" if options else "bridge"
    with (ROOT / f"{name}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "v",
                "b",
                "p",
                "middle",
                "expected",
                "original",
                "source_pred",
                "visible_pred",
                "clean",
                "site",
                "block",
                "endpoint_pred",
                "six_pred",
                "m0",
                "m1",
                "m2",
                "y0",
                "y1",
                "y2",
            ]
        )
        for v in range(2):
            for offset in (0, 18):
                grid = CASES[offset : offset + 18]
                src, visible, rec = [
                    Batch([parts(v, b, p, arm, options) for b, p in grid], VOCABS[v][3:])
                    for arm in ("predict", "visible", "recipient")
                ]
                assert src.states[0].shape == rec.states[0].shape
                for site in ("visible", "cue", "input"):
                    for k in (0, 8, 12, 15, 19, 23):
                        h = rec.states[k].clone()
                        if site == "visible":
                            h[:, -2] = visible.states[k][:, -2]
                        else:
                            h[:, -1 if site == "cue" else -2] = src.states[k][:, -1]
                        scores = rec.replay(k, h)
                        for i, (b, p) in enumerate(grid):
                            _, _, mid, original, _, target = design(v, b, p)
                            w.writerow(
                                [
                                    v,
                                    b,
                                    p,
                                    mid,
                                    target,
                                    original,
                                    pred(src.base[i, :3]),
                                    pred(visible.base[i, 3:]),
                                    pred(rec.base[i, 3:]),
                                    site,
                                    k,
                                    pred(scores[i, 3:]),
                                    pred(scores[i]),
                                    *scores[i].tolist(),
                                ]
                            )
                    f.flush()
                    print(v, offset, site, flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        e.init(4)
        run("--options" in sys.argv)
