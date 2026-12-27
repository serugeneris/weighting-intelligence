"""Hold the request to translate fixed and change only the answer prefix."""

import csv

import torch

from scripts.chains import PERMS, VOCABS, e, evaluate
from scripts.chains_interchange import pred
from scripts.dictionary import CASES, ROOT, design, render


def run():
    with (ROOT / "format.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["layout", "v", "b", "p", "arm", "target", "alternative", "pred", "top_correct", "s0", "s1", "s2"]
        )
        for layout in range(2):
            for v in range(2):
                picks = [e.answer(s) for s in VOCABS[v][6:]]
                for arm in ("direct", "blank", "written", "wrong"):
                    for offset in range(0, len(CASES), 18):
                        grid = CASES[offset : offset + 18]
                        seq = []
                        for b, p in grid:
                            ids, _ = render(v, b, p, "translate", layout)
                            assert ids[-1] == e.answer("=")
                            if arm == "direct":
                                ids[-1] = e.answer("->")
                            else:
                                m = design(v, b, p)[2]
                                text = "?" if arm == "blank" else VOCABS[v][3 + (m + int(arm == "wrong")) % 3]
                                ids.extend([e.answer(text), e.answer("->")])
                            seq.append(ids)
                        scores, tops = evaluate(seq, picks)
                        for (b, p), y, top in zip(grid, scores, tops):
                            _, _, m, _, _, target = design(v, b, p)
                            w.writerow(
                                [
                                    layout,
                                    v,
                                    b,
                                    p,
                                    arm,
                                    target,
                                    PERMS[b][(m + 1) % 3],
                                    pred(y),
                                    int(top == picks[target]),
                                    *y.tolist(),
                                ]
                            )
                    f.flush()
                    print(layout, v, arm, flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        e.init(4)
        run()
