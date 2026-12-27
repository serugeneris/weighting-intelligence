"""BN confirmation. Reuse one vector with three incompatible downstream maps."""

import csv
import random
from itertools import product

import torch
from torch.nn.functional import normalize

from scripts.bypass import (
    PERMS,
    ROOT,
    VOCABS,
    N,
    e,
    fit,
    forward,
    labels,
    pred,
    prompt,
    weights,
)


def heldout(candidates, train, fresh, keys):
    used = set(train + fresh + keys + list(sum(VOCABS, ()))) | {"Rules", "Follow", "Choose", "Give", "Path"}
    return random.Random(817).sample([s for s in candidates if s not in used], 36)


def run():
    candidates, train, fresh, keys = labels()
    new = heldout(candidates, train, fresh, keys)
    z, y, _, _ = fit(train, keys)
    mean = y.mean(0)
    centered = y - mean
    q = torch.linalg.qr(centered[:-1].T, mode="reduced").Q
    norm = centered.norm(dim=1).mean()
    emb = e.model.model.embed_tokens
    pool = torch.tensor([e.answer(s) for s in candidates])
    vectors = normalize(emb(pool.to(e.device)).cpu().float())
    shuffle = torch.randperm(N, generator=torch.Generator().manual_seed(41))
    with (ROOT / "validation.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "v",
                "group",
                "index",
                "label",
                "rule",
                "expected",
                "source",
                "token",
                "method",
                "nearest",
                "local",
                "norm",
                "pred",
                "top",
                "y0",
                "y1",
                "y2",
            ]
        )
        for v in range(2):
            choices = VOCABS[v][6:]
            picks = [e.answer(s) for s in choices]
            grid = list(product(range(6), range(3)))
            names = [new[18 * v + 3 * b : 18 * v + 3 * b + 3] for b, i in grid]
            maps = [PERMS[(b + v) % 6] for b, i in grid]
            seq = [
                prompt(keys[3:], lab, m, m.index(i), PERMS[5 - b])
                for (b, i), lab, m in zip(grid, names, maps)
            ]
            states = {}
            top = forward(seq, states).argmax(1)
            ids = torch.tensor([[e.answer(s) for s in group] for group in names])
            local = emb(ids.to(e.device)).cpu().float()
            actual = local[range(18), [i for b, i in grid]]
            alpha = weights(z[19], states[19])
            ridge = alpha @ centered

            def scaled(h, mean=mean, norm=norm):
                return mean + normalize(h) * norm

            def project(h, q=q):
                return (h @ q) @ q.T

            null = normalize(alpha @ centered[shuffle]) * ridge.norm(dim=1, keepdim=True)
            last = len(e.layers) - 1
            late = states[last] - z[last].mean(0)
            early = states[19] - z[19].mean(0)
            methods = {
                "written": actual,
                "ridge19": mean + ridge,
                "shuffled": mean + null,
                "norm_only": normalize(states[last]) * y.norm(dim=1).mean(),
                "center_last": scaled(late),
                "center19": scaled(early),
                "project_last": scaled(project(late)),
                "project19": scaled(project(early)),
            }
            for method, h in methods.items():
                nearest = pool[(normalize(h) @ vectors.T).argmax(1)]
                close = (normalize(local, dim=-1) * normalize(h)[:, None, :]).sum(2).argmax(1)
                for r in range(3):
                    orders = [tuple((x + r) % 3 for x in PERMS[b]) for b, i in grid]
                    dest = [
                        prompt(lab, choices, order, b % 3, PERMS[(b + 2) % 6])
                        for (b, i), lab, order in zip(grid, names, orders)
                    ]
                    result = forward(dest, replace=h)
                    for j, (b, i) in enumerate(grid):
                        scores = result[j, picks]
                        w.writerow(
                            [
                                v,
                                b,
                                i,
                                names[j][i],
                                r,
                                orders[j][i],
                                int(top[j]),
                                int(ids[j, i]),
                                method,
                                int(nearest[j]),
                                int(close[j]),
                                float(h[j].norm()),
                                pred(scores),
                                int(result[j].argmax()),
                                *scores.tolist(),
                            ]
                        )
                print(v, method, flush=True)
                f.flush()


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        e.init(4)
        run()
