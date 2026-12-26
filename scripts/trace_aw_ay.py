"""Trace a paired adjective contrast through the first Qwen blocks. Offline only."""

import argparse
import csv
import time
from pathlib import Path

import torch

from scripts import exp_av_bc as e

ROOT = Path("runs/aw-ay")
REPORT = Path("docs/reviews/aw-ay")
MARK = ":"
REGIONS = ["tail", "separator", "options", "response"]


def cases(seed=34113):
    """Twelve pairs, two orders and both rules. Adjacent rows are counterfactuals."""
    for i, (a, b) in enumerate(list(e.pairs(seed))[:12]):
        for order in range(2):
            for d in range(2):
                yield (i, order, d, (i // 2) % 3, ((i // 2) + 1 + i // 6) % 3, a, b)
            a, b = b, a


def encode(row, mapped):
    i, _order, d, lang, _source, a, b = row
    rules = [e.ids(x) for x in e.RULES[lang]]
    assert len(rules[0]) == len(rules[1])
    (slot,) = [j for j, (x, y) in enumerate(zip(*rules)) if x != y]
    pre = e.ids("<|im_start|>user\n")
    # Hold the entire prompt fixed in each mapped pair, varying only the 2B donor.
    prefix = pre + rules[i % 2 if mapped else d]
    word = len(pre) + slot
    item = e.nums(i, d, a, b, "")
    item["suffix"] = item["suffix"].replace("A:", "A" + MARK).replace("B:", "B" + MARK)
    options = e.ids(item["suffix"].split("Answer:")[0])
    assert options + e.ids("Answer:") == e.ids(item["suffix"])
    end = e.ids("Answer:") + e.ids("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer:")
    body = prefix + e.sep + options
    return (
        body + end,
        [word, word + 1, len(prefix), len(prefix) + len(e.sep), len(body), len(body + end)],
        item["key"],
    )


def batch(rows, mapped):
    seq, cuts, keys = zip(*(encode(r, mapped) for r in rows))
    width = max(map(len, seq))
    pad = [width - len(x) for x in seq]
    ids = torch.tensor([[e.tok.pad_token_id] * p + x for p, x in zip(pad, seq)])
    pos = torch.arange(width)[None, :]
    mask = pos >= torch.tensor(pad)[:, None]
    edges = torch.tensor(cuts) + torch.tensor(pad)[:, None]
    zones = {
        name: ((pos >= edges[:, j, None]) & (pos < edges[:, j + 1, None]))
        for j, name in enumerate(["word"] + REGIONS)
    }
    zones["after"] = pos >= edges[:, 1, None]
    zones["next"] = pos == edges[:, 1, None]
    zones["later"] = zones["after"] & ~zones["next"]
    zones["next-options"] = zones["next"] | zones["options"]
    zones["next-response"] = zones["next"] | zones["response"]
    zones["tail-options"] = zones["tail"] | zones["options"]
    zones["period"] = pos == edges[:, 2, None] - 1
    zones["noun"] = zones["tail"] & ~zones["period"]
    # Two decimal digits per candidate. Use token identity to avoid assuming offsets.
    digits = torch.tensor([e.ids(str(x))[0] for x in range(10)])
    zones["digits"] = torch.isin(ids, digits) & zones["options"]
    assert torch.all(zones["digits"].sum(1) == 4)
    zones["markers"] = zones["options"] & ~zones["digits"]
    for part in ("period", "noun", "digits", "markers"):
        zones["no-" + part] = zones["after"] & ~zones[part]
        partner = "options" if part in ("period", "noun") else "tail"
        zones[part + "-" + partner] = zones[part] | zones[partner]
    for part, tokens in (("letter", "AB"), ("colon", MARK), ("space", " "), ("newline", "\n")):
        found = torch.isin(ids, torch.tensor([e.ids(t)[0] for t in tokens])) & zones["markers"]
        assert torch.all(found.sum(1) == 2)
        zones["no-" + part] = zones["after"] & ~found
        zones[part + "-tail"] = found | zones["tail"]
    offset = pos - edges[:, 3, None]
    assert torch.equal(zones["options"] & (ids == e.ids(MARK)[0]), (offset == 1) | (offset == 7))
    zones["first-tail"] = zones["tail"] | (offset == 1)
    zones["second-tail"] = zones["tail"] | (offset == 7)
    zones["punctuation"] = (offset == 1) | (offset == 7)
    zones["first-only"] = offset == 1
    zones["pre-choice"] = zones["after"] & (offset <= 1)
    zones["whole"] = pos >= edges[:, 0, None]
    zones["before"] = mask & ~zones["whole"]
    for region in REGIONS:
        zones["except-" + region] = zones["after"] & ~zones[region]
    assert all(torch.equal(x[::2], x[1::2]) for x in zones.values())
    assert torch.equal(ids[::2] != ids[1::2], zones["word"][::2] & (not mapped))
    return (
        {"input_ids": ids.to(e.device), "attention_mask": mask.long().to(e.device)},
        {k: v.to(e.device)[:, :, None] for k, v in zones.items()},
        keys,
    )


def conditions(start, stop):
    yield "baseline", 0, "none"
    for k in range(start, stop + 1):
        for region in ("word", "after"):
            yield "state", k, region
    for region in ("whole", "before", *REGIONS, *["except-" + r for r in REGIONS]):
        yield "state", stop, region
    for k in range(start + 1, stop + 1):
        yield "mixer", k, "after"
        yield "omit", k, "after"
    yield "all", stop, "after"


def mixer(k):
    block = e.layers[k]
    return block.linear_attn if hasattr(block, "linear_attn") else block.self_attn


def route_conditions():
    yield "baseline", 0, "none"
    yield "state", 6, "after"
    for route in ("both", "local", "memory", "next", "farther"):
        yield "route", 6, route
    for layer in (5, 6):
        for route in ("local", "memory", "both"):
            yield "single", layer, route


def joint_conditions():
    yield "baseline", 0, "none"
    for left in ("both", "local", "memory"):
        for right in ("both", "local", "memory"):
            yield "route", 6, left + "+" + right
    for site in ("nextmem", "farmem"):
        yield "route", 6, site


def route_hooks(handles, cache, zones, flip, op, layer, region):
    """Separate the word's direct convolution edges to future tokens from its recurrent write.

    Recompute the actual convolution twice. The second input differs only at the
    adjective. Use its outputs at the current position for memory, and only at
    subsequent positions for local. Restore the original word after each block.
    """
    from transformers.models.qwen3_5 import modeling_qwen3_5 as impl

    original = impl.causal_conv1d_fn
    active = []
    calls = []
    by_layer = dict(zip((5, 6), region.split("+"))) if "+" in region else {5: region, 6: region}
    memory = {k for k, v in by_layer.items() if v in ("memory", "both", "nextmem", "farmem")}
    targets = {
        "local": "after",
        "both": "after",
        "next": "next",
        "farther": "later",
        "nextmem": "next",
        "farmem": "later",
    }

    def mixed(x, *args, **kwargs):
        normal = original(x, *args, **kwargs)
        if not active:
            return normal
        calls.append(active[0])
        mask = zones["word"].transpose(1, 2)
        alt = original(torch.where(mask, x.index_select(0, flip), x), *args, **kwargs)
        take = mask if active[0] in memory else torch.zeros_like(mask)
        future = targets.get(by_layer[active[0]])
        if future:
            take = take | zones[future].transpose(1, 2)
        return torch.where(take, alt, normal)

    def swap_gate(_m, _args, out):
        return torch.where(zones["word"], out.index_select(0, flip), out)

    def restore(k):
        def reset(_m, _args, out):
            return torch.where(zones["word"], cache["state", k], out)

        return reset

    blocks = [layer] if op == "single" else [5, 6]
    for k in blocks:
        m = mixer(k)
        assert m.conv_kernel_size == 4
        handles.append(m.register_forward_pre_hook(lambda _m, _args, k=k: active.append(k)))
        handles.append(m.register_forward_hook(lambda *_: active.clear()))
        if k in memory:
            for gate in (m.in_proj_a, m.in_proj_b):
                handles.append(gate.register_forward_hook(swap_gate))
        handles.append(e.layers[k].register_forward_hook(restore(k)))

    def close():
        impl.causal_conv1d_fn = original
        assert calls == blocks, (calls, blocks)

    impl.causal_conv1d_fn = mixed
    return close


@torch.inference_mode()
def trace(rows, start, stop, bridge=None, extra=None):
    kw, zones, keys = batch(rows, bridge is not None)
    cache = {}
    if bridge is not None:
        injection = bridge[[2 * r[4] + r[2] for r in rows]].to(e.device, torch.bfloat16)[:, None, :]
    candidates = [e.answer(x) for x in ("A", "B")]
    flip = torch.arange(len(rows), device=e.device) ^ 1

    def hook(site, k, op, layer, region):
        def apply(module, inputs, out):
            h = out[0] if isinstance(out, tuple) else out
            if bridge is not None and site == "state" and k == start:
                h.copy_(torch.where(zones["word"], injection, h))
            if op == "baseline":
                cache[site, k] = h.clone()
            elif (op == site and k == layer) or (
                site == "mixer"
                and (op == "all" or (op == "path" and k <= layer) or (op == "omit" and k != layer))
            ):
                h.copy_(torch.where(zones[region], cache[site, k].index_select(0, flip), h))

        return apply

    for op, layer, region in extra or conditions(start, stop):
        handles = []
        close = None
        try:
            for k in range(start, stop + 1):
                if op == "baseline" or (op == "state" and k == layer) or (bridge is not None and k == start):
                    handles.append(e.layers[k].register_forward_hook(hook("state", k, op, layer, region)))
                if k > start and (
                    op in ("baseline", "all", "omit", "path") or (op == "mixer" and layer == k)
                ):
                    handles.append(mixer(k).register_forward_hook(hook("mixer", k, op, layer, region)))
            if op in ("route", "single"):
                close = route_hooks(handles, cache, zones, flip, op, layer, region)
            logits = (
                e.model(**kw, use_cache=False, logits_to_keep=1).logits[:, -1].float().cpu()[:, candidates]
            )
        finally:
            for h in handles:
                h.remove()
            if close:
                close()
        for row, key, (a, b) in zip(rows, keys, logits.tolist()):
            yield (*row, key, op, layer, region, a, b)


def bridge_vectors():
    # Reuse the original word list and the 2B states from exp_av_bc small.
    src, x = torch.load(Path("runs/av-bc/bridge.pt"), weights_only=True, map_location="cpu")
    m = len(src) - 18
    assert m == 184
    e.raw = e.plain = False
    e.LAYERS = [4]
    e.sites = [4]
    vec = []
    for i in range(0, m, 8):
        _, z = e.forward(src[i : i + 8], True)
        vec.append(z[4][:, 0].double())
    y = torch.cat(vec)
    xc = x - x[:m].mean(0)
    gram = xc[:m] @ xc[:m].T
    w = torch.linalg.solve(gram + 0.01 * gram.diag().mean() * torch.eye(m), xc[:m] @ xc[m + 12 :].T).T
    pred = w @ (y - y.mean(0)) + y.mean(0)
    pred *= y.norm(dim=1).mean() / pred.norm(dim=1, keepdim=True)
    return pred.float()


def punctuation():
    yield "baseline", 0, "none"
    for name in (
        "after",
        "tail",
        "first-only",
        "punctuation",
        "first-tail",
        "second-tail",
        "colon-tail",
        "no-colon",
        "pre-choice",
    ):
        yield "state", 8, name


def markers():
    yield "baseline", 0, "none"
    for name in ("letter", "colon", "space", "newline"):
        yield "state", 8, "no-" + name
        yield "state", 8, name + "-tail"


def detail():
    yield "baseline", 0, "none"
    for name in (
        "after",
        "tail-options",
        "period-options",
        "noun-options",
        "digits-tail",
        "markers-tail",
        "no-period",
        "no-noun",
        "no-digits",
        "no-markers",
    ):
        yield "state", 8, name


def followup():
    """Cross recipient language and presence of a post-adjective noun."""
    return [
        ("baseline", 0, "none"),
        ("state", 4, "word"),
        ("state", 5, "after"),
        ("state", 6, "word"),
        ("state", 6, "after"),
        ("state", 6, "next"),
        ("state", 6, "later"),
        ("state", 8, "after"),
        ("state", 8, "next"),
        ("state", 8, "later"),
        ("state", 8, "next-options"),
        ("state", 8, "tail-options"),
        ("state", 8, "next-response"),
        ("state", 8, "whole"),
        ("path", 6, "after"),
        ("path", 6, "next"),
        ("path", 6, "later"),
        ("path", 8, "next"),
        ("path", 8, "later"),
    ]


def templates(noun):
    return [
        [stem + word + (extra if noun else "") + "." for word in words]
        for stem, words, extra in [
            ("Choose the ", ("smaller", "larger"), " number"),
            ("Elige el ", ("menor", "mayor"), " número"),
            ("Choisis le plus ", ("petit", "grand"), " nombre"),
        ]
    ]


def crossed_cases(seed):
    for i, (a, b) in enumerate(list(e.pairs(seed))[:4]):
        for lang in range(3):
            for order in range(2):
                for d in range(2):
                    yield i, order, d, lang, (lang + 1 + i % 2) % 3, a, b
                a, b = b, a


def run(name, start, stop, bridge=None, extra=None, seed=34113):
    rows = list(crossed_cases(seed) if name in ("short", "noun") else cases(seed))
    t = time.monotonic()
    with (REPORT / (name + ".csv")).open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "pair",
                "order",
                "rule",
                "lang",
                "source",
                "a",
                "b",
                "key",
                "op",
                "layer",
                "region",
                "logitA",
                "logitB",
            ]
        )
        for j in range(0, len(rows), 8):
            writer.writerows(trace(rows[j : j + 8], start, stop, bridge, extra))
            out.flush()
            print(name, j + 8, round(time.monotonic() - t, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "size", choices=("2", "4", "syntax", "routes", "detail", "joint", "markers", "punctuation")
    )
    size = p.parse_args().size
    REPORT.mkdir(parents=True, exist_ok=True)
    e.init(2 if size == "2" else 4)
    if size == "syntax":
        for noun in (True, False):
            e.RULES = templates(noun)
            run("noun" if noun else "short", 4, 8, extra=followup(), seed=14899)
    elif size == "punctuation":
        for MARK, name in [(":", "colon"), ("=", "equals"), (")", "paren")]:
            run(name, 4, 8, extra=list(punctuation()))
        MARK = ":"
        run("colonAY", 4, 8, bridge_vectors(), list(punctuation()))
    elif size == "markers":
        run("markers4", 4, 8, extra=list(markers()))
        run("markersAY", 4, 8, bridge_vectors(), list(markers()))
    elif size == "joint":
        run("joint4", 4, 6, extra=list(joint_conditions()))
        run("jointAY", 4, 6, bridge_vectors(), list(joint_conditions()))
    elif size == "detail":
        run("detail4", 4, 8, extra=list(detail()))
        run("detailAY", 4, 8, bridge_vectors(), list(detail()))
    elif size == "routes":
        run("routes4", 4, 6, extra=list(route_conditions()))
        run("routesAY", 4, 6, bridge_vectors(), list(route_conditions()))
    elif size == "2":
        run("native2", 3, 8)
    else:
        run("native4", 4, 8)
        run("mapped4", 4, 8, bridge_vectors())
