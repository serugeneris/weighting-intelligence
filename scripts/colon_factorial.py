"""Counterfactual donors end at the B marker. Run each stage in its own process."""

import argparse
import csv
import itertools
from pathlib import Path

import torch

from scripts import exp_av_bc as e
from scripts import trace_aw_ay as trace

ROOT = Path("docs/reviews/colon")
# low A, high A, and the three B values
FAMILIES = [
    (35, 75, 18, 54, 92),
    (22, 62, 15, 47, 83),
    (41, 89, 24, 68, 95),
    (16, 58, 12, 34, 76),
    (39, 51, 28, 45, 66),
    (67, 82, 55, 74, 94),
    (23, 28, 19, 26, 38),
    (71, 78, 63, 74, 88),
]
ARMS = ["".join(map(str, x)) for x in itertools.product(range(2), repeat=3)]
CONTROLS = ["first", "first-tail", "digits", "prefix", "prefix-minus-colon"]
LAYERS = [6, 7, 8, 9, 10, 12]
OUT = Path("runs/colon")


def key(rule, a, b):
    assert a != b
    return int((a < b) == bool(rule))


def tokens(lang, rule, a, mark=":"):
    pre = e.ids("<|im_start|>user\n")
    left, right = [e.ids(s) for s in e.RULES[lang]]
    assert len(left) == len(right)
    (slot,) = [i for i, (x, y) in enumerate(zip(left, right)) if x != y]
    instruction = pre + [left, right][rule]
    labels = e.ids(f"A{mark} {a}\nB{mark}")
    assert len(labels) == 8 and labels[3:5] == e.ids(str(a)) and labels[1] == labels[7] == e.ids(mark)[0]
    return instruction + e.sep + labels, len(pre) + slot, len(instruction)


def suffix(b):
    return e.ids(f" {b}\nAnswer:") + e.ids(
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer:"
    )


@torch.inference_mode()
def evaluate(inputs, capture=(), patches=None):
    hooks = []
    states = {}

    def hook(k):
        def edit(_module, _args, out):
            h = out[0] if isinstance(out, tuple) else out
            if patches and k in patches:
                for where, values in patches[k]:
                    h[:, where] = values.to(h)
            if k in capture:
                states[k] = h.clone()

        return edit

    try:
        for k in sorted(set(capture) | set(patches or {})):
            hooks.append(e.layers[k].register_forward_hook(hook(k)))
        x = torch.tensor(inputs, device=e.device)
        y = e.model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=1).logits
        return y[:, -1].float().cpu()[:, [e.answer("A"), e.answer("B")]].tolist(), states
    finally:
        for handle in hooks:
            handle.remove()


def make_group(i, lang, bridge=None, mark=":"):
    family = FAMILIES[i]
    cases = list(itertools.product((0, 1), (0, 1)))
    encoded = [tokens(lang, i % 2 if bridge is not None else d, family[j], mark) for d, j in cases]
    prefixes = [r[0] for r in encoded]
    assert len({(len(x), s, t) for x, s, t in encoded}) == 1
    slot, end = encoded[0][1:]
    n = len(prefixes[0])
    inputs = []
    metadata = []
    for ix, (d, j) in enumerate(cases):
        for rank, b in enumerate(family[2:]):
            a = family[j]
            assert e.ids(f"A{mark} {a}\nB{mark} {b}\nAnswer:") == prefixes[ix][-8:] + e.ids(f" {b}\nAnswer:")
            inputs.append(prefixes[ix] + suffix(b))
            metadata.append((i, lang, d, j, rank, a, b, key(d, a, b)))
    src = (lang + 1 + i % 2) % 3
    mapped = None if bridge is None else bridge[[2 * src + d for d, _ in cases]]
    return prefixes, inputs, metadata, slot, end, n, mapped


def edits(arm, h, slot, end, n):
    # Donor indices ordered (min low, min high, max low, max high).
    def take(where, delta):
        return where, h[[i ^ delta for i in range(4)], where].repeat_interleave(3, 0)

    tail = slice(slot + 1, end)
    if arm in ARMS:
        t, r, a = map(int, arm)
        return [take(tail, 2 * t), take(n - 1, 2 * r + a)]
    if arm.startswith("first"):
        return [take(tail, 2 * int(arm == "first-tail")), take(n - 7, 2)]
    if arm in ("compose", "compose-all"):
        # Mix a rule-only donor and a value-only donor. Alternative uses one joint donor.
        digit_source, colon_source = (1, 2) if arm == "compose" else (3, 3)
        return [take(tail, 2), take(slice(n - 5, n - 3), digit_source), take(n - 1, colon_source)]
    if arm == "digits":
        return [take(slice(n - 5, n - 3), 1)]
    if arm in ("prefix", "prefix-minus-colon"):
        return [take(slice(n - 5, n - int(arm == "prefix-minus-colon")), 1)]
    raise ValueError(arm)


def ridge(train, target, test):
    # Fit an intercept and use a scale-invariant dual ridge penalty.
    train, test = train.double(), test.double()
    x = train - train.mean(0)
    gram = x @ x.T
    if gram.diag().mean() < 1e-12:
        return target.mean(0).expand(len(test), -1)
    weights = torch.linalg.solve(
        gram + 0.01 * gram.diag().mean() * torch.eye(len(x)), target - target.mean(0)
    )
    return (test - train.mean(0)) @ x.T @ weights + target.mean(0)


@torch.inference_mode()
def probe():
    # No eval value occurs in the fit, irrespective of rule or language.
    test = [a for f in FAMILIES for a in f[:2]]
    fit = [a for a in range(10, 100) if a not in test]
    samples = list(itertools.product(fit + test, (0, 1)))
    split = len(fit) * 2
    y = torch.tensor([[2 * d - 1, a] for a, d in samples], dtype=torch.float64)
    with (ROOT / "probes.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["lang", "layer", "site", "a", "rule", "rule_score", "inferred_a", "other_rule_a"])
        for l in range(3):
            vec = {}
            for j in range(0, len(samples), 12):
                seq = [tokens(l, d, a)[0] for a, d in samples[j : j + 12]]
                _, states = evaluate(seq, LAYERS)
                for k, h in states.items():
                    for name, idx in [("first", -7), ("digits", slice(-5, -3)), ("label", -2), ("colon", -1)]:
                        z = h[:, idx].flatten(1).float().cpu()
                        vec.setdefault((k, name), []).append(z)
            for (k, name), parts in vec.items():
                z = torch.cat(parts)
                pred = ridge(z[:split], y[:split], z[split:])
                # Train exclusively on the opposite instruction for this second estimate.
                cross = torch.empty_like(pred[:, 1])
                for d in (0, 1):
                    train = slice(1 - d, split, 2)
                    cross[d::2] = ridge(z[train], y[train], z[split + d :: 2])[:, 1]
                for (a, d), (rule, value), other in zip(samples[split:], pred.tolist(), cross.tolist()):
                    w.writerow([l, k, name, a, d, rule, value, other])
            f.flush()
            print("probe", l, flush=True)


def run(stage):
    if stage == "probe":
        return probe()
    mapped = stage == "mapped"
    bridge = trace.bridge_vectors() if mapped else None
    layers = [8]
    arms = ARMS + CONTROLS
    if stage == "depth":
        layers = [6, 10, 12]
        arms = ["000", "001", "100", "110"]
    if stage == "compose":
        arms = ["compose", "compose-all"]
    with (ROOT / (stage + ".csv")).open("w", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(
            ["family", "lang", "rule", "side", "rank", "a", "b", "key", "layer", "arm", "logitA", "logitB"]
        )
        for i, lang in itertools.product(range(len(FAMILIES)), range(3)):
            if stage == "depth" and lang != 1:
                continue
            pre, x, rows, slot, end, n, v = make_group(i, lang, bridge)
            _, states = evaluate(pre, layers, None if v is None else {4: [(slot, v)]})
            base = {} if v is None else {4: [(slot, v.repeat_interleave(3, 0))]}
            for k in layers:
                for arm in ["clean", *arms]:
                    patches = base if arm == "clean" else {**base, k: edits(arm, states[k], slot, end, n)}
                    logits, _ = evaluate(x, patches=patches)
                    w.writerows([(*r, k, arm, *y) for r, y in zip(rows, logits)])
            out.flush()
            print(stage, i, lang, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["native", "mapped", "probe", "depth", "compose"])
    stage = p.parse_args().stage
    e.init(4)
    run(stage)
