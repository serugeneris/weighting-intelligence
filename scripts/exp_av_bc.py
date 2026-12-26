"""Local exploratory AV–BC. Run as a module, one stage per process."""

import argparse
import json
import random
import time
from pathlib import Path

import torch

OUT = Path("runs/av-bc")
LAYERS = [8, 16, 24]
SEP = "\n\n### Task:\n"
LANG = ["en", "es", "fr"]
RULES = [
    ["Choose the smaller number.", "Choose the larger number."],
    ["Elige el número menor.", "Elige el número mayor."],
    ["Choisis le plus petit nombre.", "Choisis le plus grand nombre."],
]
NAMES = [
    ["Germany", "Alemania", "Allemagne"],
    ["Spain", "España", "Espagne"],
    ["Italy", "Italia", "Italie"],
    ["Russia", "Rusia", "Russie"],
]
PLACES = [
    ["Munich", "Hamburg", "Berlin"],
    ["Barcelona", "Sevilla", "Madrid"],
    ["Milano", "Venezia", "Roma"],
    ["Moscow", "Kazan", "Sochi"],
]


def pairs(seed=121):
    rng = random.Random(seed)
    for i in range(24):
        a, b = sorted(rng.sample(range(10, 100), 2))
        yield (a, b) if (i // 2) % 2 else (b, a)


def aw_prefix(i, direction, donor):
    l = (i // 4 + (1 + i // 12 if donor else 0)) % 3
    return RULES[l][direction]


def fit_texts():
    return [
        f"{v} the {adj} {entity}."
        for v in ("Select", "Find", "Identify", "Return")
        for adj in ("larger", "smaller", "highest", "lowest", "first", "last", "oldest", "newest")
        for entity in ("value", "item", "entry")
    ]


def init(size, vision=False):
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Qwen3_5ForConditionalGeneration,
    )

    global tok, model, layers, device, sites, sep
    name = f"Qwen/Qwen3.5-{size}B"
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(name, local_files_only=True)
    tok.padding_side = "left"
    cls = Qwen3_5ForConditionalGeneration if vision else AutoModelForCausalLM
    model = cls.from_pretrained(name, dtype=torch.bfloat16, local_files_only=True).eval().to(device)
    layers = model.model.language_model.layers if vision else model.model.layers
    sites = [round(k * len(layers) / 32) for k in LAYERS]
    sep = ids(SEP)
    print(name, device, len(layers), sites, sep, flush=True)


def ids(s):
    return tok.encode(s, add_special_tokens=False)


def answer(s):
    a = ids(" " + s)
    assert len(a) == 1, (s, a)
    return a[0]


@torch.inference_mode()
def forward(rows, collect=False, vision=False):
    # Explicit token boundaries keep the donor independent of the continuation.
    chat = not (raw or plain)
    pre = ids("<|im_start|>user\n") if chat else []
    end = ids("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer:") if chat else []
    x = [pre + ids(r["prefix"]) + sep + ids(r.get("suffix", "")) + end for r in rows]
    width = max(map(len, x))
    lens = [len(v) for v in x]
    inp = torch.tensor([[tok.pad_token_id] * (width - len(v)) + v for v in x], device=device)
    mask = torch.arange(width)[None, :] >= width - torch.tensor(lens)[:, None]
    kw = {"input_ids": inp, "attention_mask": mask.long().to(device), "use_cache": False, "logits_to_keep": 1}
    if vision:
        kw.update(vision_inputs(rows, inp))
    starts = [width - len(end) - len(ids(r.get("suffix", ""))) - len(sep) for r in rows]
    span = len(sep)
    if "slot" in rows[0]:
        starts = [a + r["slot"] for r, a in zip(rows, starts)]
        span = 1
    captured, hooks = {}, []

    def hook(k):
        def apply(_m, _in, out):
            h = out[0] if isinstance(out, tuple) else out
            if collect:
                captured[k] = torch.stack([h[j, a : a + span] for j, a in enumerate(starts)]).float().cpu()
            for j, (r, a) in enumerate(zip(rows, starts)):
                if r.get("layer") == k:
                    h[j, a : a + span] = r["_patch"].to(h)

        return apply

    try:
        for k, idx in zip(LAYERS, sites):
            hooks.append(layers[idx].register_forward_hook(hook(k)))
        y = model(**kw).logits[:, -1].float().cpu()
    finally:
        for h in hooks:
            h.remove()
    return y, captured


def capture(prefixes, images=None):
    rows = [
        dict(prefix=s, **({"image": images[i]} if images is not None else {})) for i, s in enumerate(prefixes)
    ]
    data = []
    for i in range(0, len(rows), 8):
        _, h = forward(rows[i : i + 8], True, images is not None)
        data.extend({k: v[j].clone() for k, v in h.items()} for j in range(len(h[16])))
    return data


def score(name, rows, vision=False):
    start = time.monotonic()
    with (OUT / (name + ".jsonl")).open("w") as f:
        for i in range(0, len(rows), 8):
            batch = rows[i : i + 8]
            y, _ = forward(batch, vision=vision)
            for row, logits in zip(batch, y):
                rec = {k: v for k, v in row.items() if not k.startswith("_")}
                opts = rec.get("options", ["A", "B"])
                values = logits[[answer(s) for s in opts]]
                rec.update(
                    scores=values.tolist(), pick=int(values.argmax()), top=tok.decode([int(logits.argmax())])
                )
                print(json.dumps(rec, ensure_ascii=False), file=f)
            f.flush()
    print(name, len(rows), round(time.monotonic() - start, 1), flush=True)


def donor_inputs():
    return fit_texts() + [aw_prefix(i, d, True) for i in range(24) for d in (0, 1)]


def donor():
    data = capture(donor_inputs())
    torch.save({k: torch.stack([x[k] for x in data]) for k in LAYERS}, OUT / "donors.pt")
    score("AY-source", aw_clean(True))


def nums(i, d, a, b, prefix):
    return {
        "case": i,
        "direction": d,
        "prefix": prefix,
        "suffix": f"A: {a}\nB: {b}\nAnswer:",
        "key": int((a < b) == bool(d)),
        "arm": "clean",
    }


def aw_clean(donor=False):
    return [nums(i, d, a, b, aw_prefix(i, d, donor)) for i, (a, b) in enumerate(pairs()) for d in (0, 1)]


def project():
    inputs = donor_inputs()
    n = len(fit_texts())
    small = torch.load(OUT / "donors.pt", map_location="cpu", weights_only=True)
    large = capture(inputs)
    torch.manual_seed(317)
    mapped = {}
    for k in LAYERS:
        x = small[k].double().flatten(1)
        y = torch.stack([z[k] for z in large[:n]]).double()
        x = x - x[:n].mean(0)
        gram = x[:n] @ x[:n].T
        reg = gram.diag().mean() * 0.01
        w = x[n:] @ x[:n].T @ torch.linalg.inv(gram + reg * torch.eye(n))
        for arm, order in [("ridge", torch.arange(n)), ("shuffle", torch.randperm(n))]:
            pred = (w @ (y[order] - y.mean(0)).flatten(1)).view(-1, *y.shape[1:]) + y.mean(0)
            pred *= y.norm(dim=-1).mean(0, keepdim=True).unsqueeze(-1) / pred.norm(dim=-1, keepdim=True)
            mapped[arm, k] = pred.float()
    return large[n:], mapped


def patch(row, layer, h, arm):
    return dict(row, layer=layer, _patch=h, arm=arm)


def aw():
    donors, mapped = project()
    rows, ay = [], []
    clean = aw_clean()
    selves = capture([r["prefix"] for r in clean])
    for j, r in enumerate(clean):
        rows.append(r)
        for k in LAYERS:
            for idx, arm in [(j, "same"), (j ^ 1, "opposite")]:
                rows.append(patch(r, k, donors[idx][k], arm))
                for method in ("ridge", "shuffle"):
                    ay.append(patch(r, k, mapped[method, k][idx], method + "-" + arm))
            if k == 16:
                rows.append(patch(r, k, selves[j][k], "identity"))
    score("AW", rows)
    score("AY", ay)


def av():
    rows, sources = [], []
    for i in range(24):
        country, lang = i % 4, (i // 4) % 3
        target = (country + (1 if i < 12 else 3)) % 4
        src = (lang + (1 if i < 12 else 2)) % 3

        def clue(c, l, t):
            place = PLACES[c][t]
            return ["City: ", "Ciudad: ", "Ville: "][l] + place

        opts = [NAMES[c][l] for l in (lang, src) for c in (country, target)]
        r = {
            "case": i,
            "prefix": clue(country, lang, int(i >= 12)),
            "suffix": ["This city is in", "Esta ciudad está en", "Cette ville se trouve en"][lang],
            "key": 0,
            "options": opts,
            "arm": "clean",
        }
        rows.append(r)
        sources.extend([clue(c, src, 2) for c in (country, target)])
    h = capture(sources)
    score("AV-source", [dict(r, prefix=sources[2 * j + 1], key=1) for j, r in enumerate(rows)])
    score(
        "AV",
        rows
        + [
            patch(r, k, h[2 * j + d][k], arm)
            for j, r in enumerate(rows)
            for d, arm in enumerate(["same", "opposite"])
            for k in LAYERS
        ],
    )


def ax():
    rows = []
    for i, (a, b) in enumerate(pairs()):
        for d in (0, 1):
            for rev in (0, 1):
                first, second = ("min", "max") if not rev else ("max", "min")
                sym = ["zu", "ka"][d ^ rev]
                rule = (
                    f"zu means {first}. ka means {second}. Operation: {sym}."
                    if i % 2 == 0
                    else f"{first} is coded as zu. {second} is coded as ka. Apply {sym}."
                )
                rows.append(dict(nums(i, d, a, b, rule), rev=rev))
    h = capture([r["prefix"] for r in rows])
    score(
        "AX",
        rows
        + [
            patch(r, k, h[j ^ offset][k], arm)
            for j, r in enumerate(rows)
            for offset, arm in [(1, "same"), (3, "opposite")]
            for k in LAYERS
        ],
    )


def image_patches(i, side):
    # 256 square pixels. Two equal-size shapes, only their colors change.
    y, x = torch.meshgrid(torch.arange(256), torch.arange(256), indexing="ij")
    img = torch.ones((3, 256, 256))
    for j in (0, 1):
        dx = x - (64 + j * 128)
        dy = y - (90 + 13 * (i % 6))
        radius = 28 + 6 * (i // 6)
        mask = dx**2 + dy**2 <= radius**2 if i % 2 else torch.maximum(dx.abs(), dy.abs()) <= radius
        img[:, mask] = -1
        img[0 if j == side else 2, mask] = 1
    # Qwen vision layout: group 2x2 adjacent patches, RGB, duplicate time, 16x16 pixels.
    return (
        img[:, None]
        .expand(3, 2, 256, 256)
        .reshape(3, 2, 8, 2, 16, 8, 2, 16)
        .permute(2, 5, 3, 6, 0, 1, 4, 7)
        .reshape(256, -1)
        .contiguous()
    )


def vision_inputs(rows, inp):
    return {
        "pixel_values": torch.cat([image_patches(*r["image"]) for r in rows]).to(device, torch.bfloat16),
        "image_grid_thw": torch.tensor([[1, 16, 16]] * len(rows), device=device),
        "mm_token_type_ids": (inp == model.config.image_token_id).long(),
    }


def az():
    v = "<|vision_start|>" + "<|image_pad|>" * 64 + "<|vision_end|>"
    rows, images = [], []
    for i in range(24):
        for side in (0, 1):
            prefix = "The red object is on the " + ["left", "right"][side] + "."
            choices = ["Left", "Right"][:: 1 if (i // 2) % 2 == 0 else -1]
            suffix = f"Which side is the red object on?\nA: {choices[0]}\nB: {choices[1]}\nAnswer:"
            r = {
                "case": i,
                "direction": side,
                "key": side ^ ((i // 2) % 2),
                "prefix": prefix,
                "suffix": suffix,
                "arm": "clean",
            }
            rows.append(r)
            images.append(dict(r, prefix=v, image=(i, side)))
    score("AZ-source", images, True)
    h = capture([v] * len(images), [r["image"] for r in images])
    native = capture([r["prefix"] for r in rows])
    score(
        "AZ",
        rows
        + [
            patch(r, k, source[j ^ d][k], label + arm)
            for j, r in enumerate(rows)
            for source, label in [(h, "image-"), (native, "text-")]
            for d, arm in enumerate(["same", "opposite"])
            for k in LAYERS
        ],
    )


def lexicon():
    rng = random.Random(889)
    pool = ["".join(rng.choices("abcdefgijklmnoprstuv", k=5)) for _ in range(3000)]
    # Keep a common segmentation length in both source and recipient puzzles.
    return list(dict.fromkeys(s for s in pool if len(ids(" " + s)) == 3))


def example(words, d, i):
    a, b, x, y = words
    options = [f"{a} / {y}", f"{b} / {x}"]
    if i % 2:
        options.reverse()
    return f"Reference: {a} / {x}\nA: {options[0]}\nB: {options[1]}", d ^ (i % 2)


def puzzle_rows(words):
    ba, bb, controls = [], [], []
    header = (
        "Each entry is spelling / pronunciation. A judge matches by spelling alone or "
        "pronunciation alone. Infer the judge's rule.\n"
    )
    for i in range(24):
        w = words[i * 12 : i * 12 + 12]
        for d in (0, 1):
            target, key = example(w[8:], d, i // 2)
            suffix = target + "\nWhich matches the reference? Answer A or B."
            rule = ["Match only the spelling.", "Match only the pronunciation."][d]
            basic = {"case": i, "direction": d, "key": key, "suffix": suffix}
            a, b, x, y = w[:4]
            # Both possible criteria give the same response when both fields coincide.
            tie = f"Reference: {a} / {x}\nA: {a} / {x}\nB: {b} / {y}\nCorrect: A"
            for arm, pos in [("intact", 0), ("collapsed", 0), ("gloss", 0), ("rebuilt", 4)]:
                demo, label = example(w[pos : pos + 4], d, i)
                evidence = demo + "\nCorrect: " + "AB"[label] if arm in ("intact", "rebuilt") else tie
                if arm == "gloss":
                    evidence += "\n" + rule
                prefix = header + evidence
                ba.append(dict(basic, prefix=prefix, arm=arm))
                if arm == "intact":
                    controls.extend([prefix, rule, "Previous answer: " + "AB"[label]])
            bb.append(
                dict(basic, prefix="Entries are spelling / pronunciation. Choose a match.", arm="clean")
            )
    return ba, bb, controls


def boundary_pairs():
    rng = random.Random(390)
    found = []
    for _ in range(20000):
        a = "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=8))
        b = "".join(rng.sample(a, len(a)))

        def pieces(s):
            return [tok.decode([v]) for v in ids(s)]

        x, y = pieces(a), pieces(b)
        if len(x) > len(y):
            a, b, x, y = b, a, y, x
        if len(y) - len(x) != 2 or "".join(x) != a or "".join(y) != b:
            continue
        if any(ids('"' + s + '"') != ids('"') + ids(s) + ids('"') for s in (a, b)):
            continue
        found.append((a, b, x, y))
        if len(found) == 32:
            return found
    raise ValueError("insufficient anagrams")


def bc_rows():
    rows = []
    for i, (a, b, x, y) in enumerate(boundary_pairs()):

        def repart(s, pattern):
            return [
                s[sum(map(len, pattern[:j])) : sum(map(len, pattern[: j + 1]))] for j in range(len(pattern))
            ]

        for d in (0, 1):
            for arm in ("hidden", "true", "false"):
                s = [a, b]
                marker = "|" if i % 2 == 0 else "+"
                if arm == "true":
                    s = [marker.join(x), marker.join(y)]
                if arm == "false":
                    s = [marker.join(repart(a, y)), marker.join(repart(b, x))]
                if (i // 2) % 2:
                    s.reverse()
                prefix = "Which string has " + ["fewer", "more"][d] + " tokens under the Qwen tokenizer?"
                if arm != "hidden":
                    prefix += f" A proposed segmentation uses {marker} between tokens. It may be wrong."
                suffix = f'A: "{s[0]}"\nB: "{s[1]}"\nAnswer A or B.'
                if arm == "hidden":
                    for item in s:
                        assert ids('"' + item + '"') == ids('"') + ids(item) + ids('"')
                rows.append(
                    {
                        "case": i,
                        "direction": d,
                        "key": d ^ ((i // 2) % 2),
                        "arm": arm,
                        "prefix": prefix,
                        "suffix": suffix,
                        "truth": [x, y],
                    }
                )
    return rows


def forms():
    ba, bb, controls = puzzle_rows(lexicon())
    score("BC", bc_rows())
    score("BA", ba)
    h = capture(controls)
    score(
        "BB",
        bb
        + [
            patch(r, k, h[3 * (j ^ flip) + t][k], label + arm)
            for j, r in enumerate(bb)
            for t, label in enumerate(["example-", "rule-", "label-"])
            for flip, arm in enumerate(["same", "opposite"])
            for k in LAYERS
        ],
    )


def localize(early=False):
    # Exploratory positive control. Intervene on the actual adjective, not the delimiter.
    def offset(s):
        a, b = next(pair for pair in RULES if s in pair)
        diffs = [j for j, (x, y) in enumerate(zip(ids(a), ids(b))) if x != y]
        assert len(ids(a)) == len(ids(b)) and len(diffs) == 1
        return diffs[0] - len(ids(s))

    prompts = [{"prefix": s, "slot": offset(s)} for pair in RULES for s in pair]
    _, h = forward(prompts, True)
    rows = []
    recipients = aw_clean()
    if early:
        recipients = [
            nums(i, d, a, b, aw_prefix(i, d, False)) for i, (a, b) in enumerate(pairs(5701)) for d in (0, 1)
        ]
        rows.extend(recipients)
    for r in recipients:
        i, d = r["case"], r["direction"]
        rec = (i // 4) % 3
        src = (rec + 1 + i // 12) % 3
        for k in LAYERS:
            for name, idx, flip in [
                ("cross-same", src, 0),
                ("cross-opposite", src, 1),
                ("within-opposite", rec, 1),
            ]:
                rows.append(patch(dict(r, slot=offset(r["prefix"])), k, h[k][2 * idx + (d ^ flip)], name))
    if early:
        score("AW-early", rows)
        return
    score("AW-word", rows)
    # Expand the instruction to distinguish a comprehension floor from a task failure.
    rows = []
    for i, (a, b) in enumerate(pairs()):
        for d in (0, 1):
            for rev in (0, 1):
                ops = ["smaller", "larger"][:: 1 if not rev else -1]
                sym = ["zu", "ka"][d ^ rev]
                s = (
                    f"In this game, zu means choose the {ops[0]} number and ka means choose "
                    f"the {ops[1]} number. Use the command {sym} to pick one of the two numbers."
                )
                rows.append(dict(nums(i, d, a, b, s), rev=rev))
    score("AX-expanded", rows)


def checks():
    # Post-hoc diagnostic probes. Make the matching relation explicit in the layout.
    words = lexicon()[288:]
    infer, apply = [], []

    def record(a, x):
        return f"written {a}, pronounced {x}"

    for i in range(24):
        a, b, x, y, u, v, p, q = words[8 * i : 8 * i + 8]
        order = (i // 2) % 2
        for d in (0, 1):
            common = (
                "A judge compares words using only one property: their spelling or their sound. "
                "The judge declares these two entries a MATCH:\n"
            )
            intact = common + record(a, x) + "\n" + record(b if d else a, x if d else y)
            collapsed = common + record(a, x) + "\n" + record(a, x)
            explicit = "The judge matches only by " + ["spelling.", "sound."][d]
            same_write = record(u, q)
            same_sound = record(v, p)
            opts = [same_write, same_sound][:: 1 if order == 0 else -1]
            test = (
                f"Which entry matches this new word under the judge's rule? {record(u, p)}.\n"
                f"A) {opts[0]}\nB) {opts[1]}\nReply with only the correct letter."
            )
            opts = ["spelling", "sound"][:: 1 if i % 2 == 0 else -1]
            read = (
                f"Which property explains the match?\nA) {opts[0]}\nB) {opts[1]}\n"
                "Reply with only the correct letter."
            )
            for arm, prefix in [("intact", intact), ("collapsed", collapsed), ("explicit", explicit)]:
                row = {"case": i, "direction": d, "prefix": prefix, "arm": arm}
                infer.append(dict(row, suffix=read, key=d ^ (i % 2)))
                apply.append(dict(row, suffix=test, key=d ^ order))
    score("BA-read", infer)
    score("BA-use", apply)
    # Can the model at least count visually marked groups if we ask for that explicitly?
    rows = []
    for r in bc_rows():
        if r["arm"] == "hidden":
            continue
        m = "|" if r["case"] % 2 == 0 else "+"
        instruction = (
            "Count the groups of letters separated by "
            + m
            + ". Which line has "
            + ["fewer", "more"][r["direction"]]
            + " groups? Reply with only the correct letter."
        )
        rows.append(dict(r, prefix=instruction, key=r["key"] ^ int(r["arm"] == "false")))
    score("BC-count", rows)


def reverse():
    import re

    mixed = []
    for i, (a, b) in enumerate(pairs(5701)):
        for d in (0, 1):
            rec = aw_prefix(i, d, False)
            for flip in (0, 1):
                src = aw_prefix(i, d ^ flip, True)

                def word_index(t, u):
                    return next(j for j, (x, y) in enumerate(zip(ids(t), ids(u))) if x != y)

                x = ids(rec)
                x[word_index(rec, aw_prefix(i, 1 - d, False))] = ids(src)[
                    word_index(src, aw_prefix(i, 1 - (d ^ flip), True))
                ]
                assert ids(tok.decode(x)) == x
                mixed.append(dict(nums(i, d, a, b, tok.decode(x)), arm=["same", "opposite"][flip]))
    score("AW-literal", mixed)

    def swap(text):
        return re.sub(r"written ([a-z]+), pronounced ([a-z]+)", r"pronounced \2, written \1", text)

    for name in ("BA-read", "BA-use", "BC"):
        inputs = []
        for line in (OUT / (name + ".jsonl")).read_text().splitlines():
            r = json.loads(line)
            for col in ("scores", "pick", "top"):
                del r[col]
            if name == "BC":
                a, b, tail = r["suffix"].split("\n")
                r["suffix"] = "A: " + b[3:] + "\nB: " + a[3:] + "\n" + tail
                r["key"] ^= 1
            else:
                r["prefix"] = swap(r["prefix"])
                r["suffix"] = swap(r["suffix"])
            inputs.append(r)
        score(name + "-reverse", inputs)


def bridge(small, controls=False):
    """AY diagnostic at layer 4 (2B layer 3), with and without exact adjective exposure."""
    k = 4
    labels = ["smaller", "larger", "menor", "mayor", "petit", "grand"]
    words = [
        "big",
        "small",
        "short",
        "long",
        "high",
        "low",
        "tall",
        "large",
        "tiny",
        "little",
        "great",
        "narrow",
        "wide",
        "hot",
        "cold",
        "deep",
        "shallow",
        "old",
        "young",
        "new",
        "first",
        "last",
        "slow",
        "fast",
        "far",
        "near",
        "heavy",
        "light",
        "strong",
        "weak",
        "highest",
        "lowest",
        "more",
        "less",
        "most",
        "least",
        "maximum",
        "minimum",
        "positive",
        "negative",
        "left",
        "right",
        "top",
        "bottom",
        "dark",
        "bright",
        "smallest",
        "largest",
        "bigger",
        "shorter",
        "longer",
        "greater",
        "lower",
        "higher",
        "better",
        "worse",
        "closer",
        "younger",
        "older",
        "faster",
        "slower",
        "heavier",
        "lighter",
        "earlier",
        "later",
        "stronger",
        "weaker",
        "nearest",
        "latest",
        "longest",
        "biggest",
        "alto",
        "bajo",
        "grande",
        "pequeño",
        "menos",
        "más",
        "máximo",
        "mínimo",
        "mejor",
        "peor",
        "grande",
        "ancien",
        "jeune",
        "plus",
        "moins",
        "haut",
        "bas",
        "rapide",
        "petit",
        "meilleur",
        "nouveau",
        "dernier",
        "premier",
    ]
    words = list(dict.fromkeys(w for w in words if w not in labels and len(ids(" " + w)) == 1))
    prompts = []
    for word in words + labels:
        assert len(ids(" " + word)) == 1
        for stem in ("Find the", "It is"):
            prompts.append({"prefix": stem + " " + word, "slot": -1})
            assert ids(stem + " " + word) == ids(stem) + ids(" " + word)
    n = len(prompts)
    for pair in RULES:
        for j, s in enumerate(pair):
            idx = len(prompts) - n
            pos = ids(s).index(answer(labels[idx]))
            prompts.append({"prefix": s, "slot": pos - len(ids(s))})
    vectors = []
    for i in range(0, len(prompts), 8):
        _, z = forward(prompts[i : i + 8], True)
        vectors.append(z[k][:, 0].double())
    y = torch.cat(vectors)
    print("bridge vocab", len(words), flush=True)
    if small:
        torch.save((prompts, y), OUT / "bridge.pt")
        score(
            "AY-early-source",
            [nums(i, d, a, b, aw_prefix(i, d, True)) for i, (a, b) in enumerate(pairs(5701)) for d in (0, 1)],
        )
        return
    src, x = torch.load(OUT / "bridge.pt", weights_only=True)
    assert prompts == src
    rows = []
    for scope, m in [("held", n - 12), ("exposed", n)]:
        if controls and scope == "exposed":
            continue
        xc = x - x[:m].mean(0)
        gram = xc[:m] @ xc[:m].T
        w = torch.linalg.solve(gram + 0.01 * gram.diag().mean() * torch.eye(m), xc[:m] @ xc[n:].T).T
        yc = y[:m] - y[:m].mean(0)
        order = list(range(m // 2))
        random.Random(59).shuffle(order)
        perm = [2 * j + t for j in order for t in (0, 1)]
        variants = [("fit", yc, w), ("shuffle", yc[perm], w)]
        if controls:
            # Odd offsets are the six "It is ..." states, excluded from this fit.
            other = torch.linalg.solve(
                gram + 0.01 * gram.diag().mean() * torch.eye(m), xc[:m] @ xc[m + 1 : n : 2].T
            ).T
            variants = [("copula", yc, other)]
            for seed in range(60, 68):
                order = list(range(m // 2))
                random.Random(seed).shuffle(order)
                perm = [2 * j + t for j in order for t in (0, 1)]
                variants.append((f"shuffle{seed}", yc[perm], w))
        for mode, target, weights in variants:
            pred = weights @ target + y[:m].mean(0)
            pred *= y[:m].norm(dim=1).mean() / pred.norm(dim=1, keepdim=True)
            for i, (a, b) in enumerate(pairs(5701)):
                for d in (0, 1):
                    r = nums(i, d, a, b, aw_prefix(i, d, False))
                    r["slot"] = prompts[n + 2 * ((i // 4) % 3) + d]["slot"]
                    origin = 2 * ((i // 4 + 1 + i // 12) % 3)
                    for flip in (0, 1):
                        arm = scope + "-" + mode + ["-same", "-opposite"][flip]
                        rows.append(patch(r, k, pred[origin + (d ^ flip)][None, :], arm))
    score("AY-controls" if controls else "AY-early", rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "stage",
        choices=[
            "donor",
            "text",
            "vision",
            "forms",
            "localize",
            "checks",
            "early",
            "reverse",
            "small",
            "bridge",
            "controls",
        ],
    )
    global raw, plain, OUT, LAYERS
    p.add_argument("--raw", action="store_true")
    args = p.parse_args()
    stage, raw, plain = args.stage, args.raw, False
    if raw:
        OUT = OUT / "raw"
    OUT.mkdir(exist_ok=True, parents=True)
    if stage == "early":
        LAYERS = [0, 2, 4, 6, 8]
    if stage in ("small", "bridge", "controls"):
        LAYERS = [4]
    init(2 if stage in ("donor", "small") else 4, stage == "vision")
    if stage == "donor":
        donor()
    elif stage == "text":
        plain = True
        av()
        plain = False
        aw()
        ax()
    elif stage in ("small", "bridge", "controls"):
        bridge(stage == "small", stage == "controls")
    elif stage == "reverse":
        reverse()
    elif stage == "checks":
        checks()
    elif stage in ("localize", "early"):
        localize(stage == "early")
    elif stage == "vision":
        az()
    else:
        forms()


if __name__ == "__main__":
    main()
