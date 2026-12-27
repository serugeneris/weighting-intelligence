"""BO. Keep the BN query fixed and add competing keys to the rule table."""

import csv
import random
from pathlib import Path

import torch
from torch.nn.functional import normalize

from scripts.bypass import (
    PERMS,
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
from scripts.bypass_validate import heldout

ROOT = Path("docs/reviews/competition")
SIZES = (3, 6, 12, 24)


def split():
    pool, train, fresh, keys = labels()
    used = set(train + fresh + keys + heldout(pool, train, fresh, keys) + list(sum(VOCABS, ()))) | {
        "Rules",
        "Follow",
        "Choose",
        "Give",
        "Path",
    }
    rest = [s for s in pool if s not in used]
    random.Random(927).shuffle(rest)
    return train, keys, rest[:24], rest[24:48], rest[48:]


def table(i, n, targets, outputs, negatives):
    left = [targets[i], *negatives[: n - 1]]
    right = [outputs[(i + j) % 24] for j in range(n)]
    order = list(range(n))
    random.Random(183 + i).shuffle(order)
    # Balance the target's fact row and answer-list position independently.
    row = i % n
    order.remove(0)
    order.insert(row, 0)
    gold = (5 * i + 1) % n
    return left, right[gold:] + right[:gold], [(j - gold) % n for j in range(n)], order


def run():
    train, keys, targets, outputs, pool = split()
    features, y, _, _ = fit(train, keys)
    seq = []
    for i in range(24):
        group = i // 3
        mapping = PERMS[group % 6]
        seq.append(
            prompt(
                keys[3:],
                targets[3 * group : 3 * group + 3],
                mapping,
                mapping.index(i % 3),
                PERMS[(group + 3) % 6],
            )
        )
    states = {}
    source = forward(seq, states).argmax(1)
    alpha = weights(features[19], states[19])
    mean = y.mean(0)
    centered = y - mean
    ridge = alpha @ centered
    shuffle = torch.randperm(N, generator=torch.Generator().manual_seed(41))

    def embed(names):
        ids = torch.tensor([e.answer(t) for t in names], device=e.device)
        return e.model.model.embed_tokens(ids).float().cpu()

    true = embed(targets)
    vec = mean + ridge
    methods = {
        "written": true,
        "ridge": vec,
        "scaled": normalize(vec) * y.norm(dim=1).mean(),
        "raw": states[19],
        "shuffle": normalize(mean + alpha @ centered[shuffle]) * vec.norm(dim=1, keepdim=True),
    }
    similarity = normalize(true) @ normalize(embed(pool)).T
    neighbors = similarity.topk(23).indices.tolist()
    with (ROOT / "scores.csv").open("w") as f, (ROOT / "tables.csv").open("w") as g:
        w = csv.writer(f, lineterminator="\n")
        t = csv.writer(g, lineterminator="\n")
        t.writerow(["id", "style", "n", "keys", "answers", "mapping", "order", "similarity"])
        w.writerow(["id", "style", "n", "source_ok", "method", "nearest", "correct", "top_correct", "margin"])
        for n in SIZES:
            for style in ("random", "near"):
                texts = []
                all_keys = []
                choices = []
                for i in range(24):
                    negatives = (
                        [pool[j] for j in neighbors[i]]
                        if style == "near"
                        else random.Random(427 + i).sample(pool, 23)
                    )
                    left, right, mapping, order = table(i, n, targets, outputs, negatives)
                    all_keys.extend(left)
                    texts.append(prompt(left, right, mapping, 0, order))
                    choices.append([e.answer(t) for t in right])
                    sim = normalize(embed(left)[1:]) @ normalize(true)[i]
                    t.writerow(
                        [
                            i,
                            style,
                            n,
                            " ".join(left),
                            " ".join(right),
                            " ".join(map(str, mapping)),
                            " ".join(map(str, order)),
                            float(sim.mean()),
                        ]
                    )
                keys_emb = normalize(embed(all_keys)).reshape(24, n, -1)
                for method, h in methods.items():
                    nearest = (keys_emb * normalize(h)[:, None, :]).sum(2).argmax(1)
                    for j in range(0, 24, 12):
                        result = forward(texts[j : j + 12], replace=h[j : j + 12])
                        for i, out in enumerate(result, j):
                            s = out[choices[i]]
                            ix = choices[i].index(e.answer(outputs[i]))
                            margin = s[ix] - torch.cat([s[:ix], s[ix + 1 :]]).max()
                            w.writerow(
                                [
                                    i,
                                    style,
                                    n,
                                    int(source[i]) == e.answer(targets[i]),
                                    method,
                                    int(nearest[i]) == 0,
                                    pred(s) == ix,
                                    int(out.argmax()) == e.answer(outputs[i]),
                                    float(margin),
                                ]
                            )
                f.flush()
                g.flush()
                print(n, style, flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        e.init(4)
        run()
