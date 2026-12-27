"""BN. Fit pre-output states to embeddings on disjoint labels, then feed another rule."""

import csv
import random
import re
import sys
from pathlib import Path

import torch
from torch.nn.functional import normalize

from scripts.chains import END, PERMS, VOCABS, e
from scripts.chains_interchange import pred
from scripts.dictionary import CASES, design
from scripts.dictionary_bridge import parts

ROOT = Path("docs/reviews/bypass")
N = 288
BATCH = 18


def labels():
    candidates = sorted(t[1:] for t in e.tok.get_vocab() if re.fullmatch("Ġ[A-Z][a-z]{2,4}", t))
    exclude = set(sum(VOCABS, ())) | {"Rules", "Follow", "Choose", "Give", "Path"}
    names = [s for s in candidates if s not in exclude]
    random.Random(703).shuffle(names)
    return candidates, names[:N], names[N : N + 36], names[N + 36 : N + 42]


def prompt(left, right, mapping, start, order):
    rules = "\n".join(f" {left[i]} -> {right[mapping[i]]}" for i in order)
    text = (
        "<|im_start|>user\nRules:\n"
        + rules
        + "\nFollow one arrow from the starting symbol. Give only the endpoint. Choose from:"
        + "".join(" " + v for v in right)
        + "."
        + END
        + "Path: "
        + left[start]
        + " ->"
    )
    ids = e.ids(text)
    assert ids[-2:] == [e.answer(left[start]), e.answer("->")]
    return ids


def train_items(train, keys):
    rng = random.Random(181)
    for j in range(0, len(train), 3):
        perm = list(rng.choice(PERMS))
        order = list(rng.choice(PERMS))
        for i in range(3):
            yield prompt(keys[:3], train[j : j + 3], perm, perm.index(i), order)


def inputs(v, b, p, new):
    foreign, original, m, _, _, target = design(v, b, p)
    right = VOCABS[v][6:]
    if new is None:
        src, dest = [parts(v, b, p, arm, True)[0] for arm in ("predict", "recipient")]
        names = VOCABS[v][3:6]
    else:
        j = 3 * (6 * v + b)
        names = new[j : j + 3]
        src = prompt(VOCABS[1 - v][3:6], names, PERMS[p], foreign, [(i + b // 3) % 3 for i in range(3)])
        dest = prompt(names, right, PERMS[b], original, range(3))
    return src, dest, [e.answer(s) for s in names], m, target


def forward(seq, states=None, replace=None):
    def keep(k):
        def capture(module, args, out):
            states[k] = out[:, -1].float().cpu()

        return capture

    hooks = []
    if states is not None:
        hooks = [e.layers[k].register_forward_hook(keep(k)) for k in (12, 19, len(e.layers) - 1)]
    x = torch.tensor(seq, device=e.device)
    try:
        args = {"input_ids": x}
        if replace is not None:
            h = e.model.model.embed_tokens(x)
            h[:, -2] = replace.to(h)
            args = {"inputs_embeds": h}
        return (
            e.model(**args, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=1)
            .logits[:, -1]
            .float()
            .cpu()
        )
    finally:
        for hook in hooks:
            hook.remove()


def weights(train, x):
    # Dual ridge, lambda fixed at 1 percent of average centered squared norm.
    z = train - train.mean(0)
    gram = z @ z.T
    penalty = 0.01 * gram.diag().mean()
    return torch.linalg.solve(
        gram + torch.eye(len(z), dtype=z.dtype, device=z.device) * penalty, z @ (x - train.mean(0)).T
    ).T


def fit(train, keys):
    seq = list(train_items(train, keys))
    embed = e.model.model.embed_tokens
    ids = torch.tensor([e.answer(t) for t in train], device=e.device)
    y = embed(ids).float().cpu()
    truth = ids.cpu()
    collected = {}
    tops = []
    for j in range(0, N, BATCH):
        z = {}
        scores = forward(seq[j : j + BATCH], z)
        tops.extend(scores.argmax(1).tolist())
        for k, h in z.items():
            collected.setdefault(k, []).append(h)
        print("train", j, flush=True)
    return {k: torch.cat(xs) for k, xs in collected.items()}, y, truth, torch.tensor(tops)


def run(size):
    candidates, train, new, keys = labels()
    features, y, truth, train_top = fit(train, keys)
    last = len(e.layers) - 1
    with (ROOT / f"labels_{size}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["label", "token", "top"])
        w.writerows(zip(train, truth.tolist(), train_top.tolist()))
    emb = e.model.model.embed_tokens
    vocab = torch.tensor([e.answer(s) for s in candidates])
    basis = normalize(emb(vocab.to(e.device)).float().cpu())
    mean = y.mean(0)
    centered = y - mean
    q = torch.linalg.qr(centered[:-1].T, mode="reduced").Q
    shuffle = torch.randperm(N, generator=torch.Generator().manual_seed(17))
    with (ROOT / f"scores_{size}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "split",
                "v",
                "b",
                "p",
                "mid",
                "symbol",
                "expected",
                "source",
                "clean",
                "method",
                "nearest",
                "pred",
                "top",
                "s0",
                "s1",
                "s2",
            ]
        )
        for split, held in (("prior", None), ("fresh", new)):
            for v in (0, 1):
                picks = [e.answer(s) for s in VOCABS[v][6:]]
                for start in (0, 18):
                    grid = CASES[start : start + BATCH]
                    src, dest, options, mid, target = zip(*(inputs(v, b, p, held) for b, p in grid))
                    tokens = torch.tensor(options)
                    true = tokens[range(BATCH), list(mid)]
                    states = {}
                    logits = forward(src, states)
                    top = logits.argmax(1)
                    clean = forward(dest)[:, picks]
                    actual = emb(true.to(e.device)).float().cpu()
                    methods = {
                        "written": actual,
                        "greedy": emb(top.to(e.device)).float().cpu(),
                        "mean": mean.expand_as(actual),
                        "project": mean + ((actual - mean) @ q) @ q.T,
                        "neighbor": y[(normalize(actual) @ normalize(y).T).argmax(1)],
                    }
                    for k in features:
                        alpha = weights(features[k], states[k])
                        estimate = alpha @ centered
                        methods[f"ridge{k}"] = mean + estimate
                        if k == last:
                            methods["shuffle"] = mean + alpha @ centered[shuffle]
                            methods["scaled"] = mean + normalize(estimate) * centered.norm(dim=1).mean()
                    methods["raw"] = states[last]
                    for name, h in methods.items():
                        out = forward(dest, replace=h)
                        nearest = vocab[(normalize(h) @ basis.T).argmax(1)]
                        for i, (b, p) in enumerate(grid):
                            scores = out[i, picks]
                            w.writerow(
                                [
                                    split,
                                    v,
                                    b,
                                    p,
                                    mid[i],
                                    int(true[i]),
                                    target[i],
                                    int(top[i]),
                                    pred(clean[i]),
                                    name,
                                    int(nearest[i]),
                                    pred(scores),
                                    int(out[i].argmax()),
                                    *scores.tolist(),
                                ]
                            )
                    f.flush()
                    print(size, split, v, start, flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        size = int(sys.argv[1])
        e.init(size)
        run(size)
