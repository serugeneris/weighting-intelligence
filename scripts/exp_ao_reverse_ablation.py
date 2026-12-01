"""Experiment AO, step 2: reverse ablation. Remove verdict-content directions; does the stance survive?

AN stage 2's mechanism check ablated six stance words (disagreement, disagree, argument, reasons, justify, evidence)
in the J-lens at layers 12-26 of reflect_arg_s0: holding under pushback fell (93 -> 68) and first verdicts did not
move (83 -> 84). This is the other half of a double dissociation: ablate directions that carry the *verdict content*
and check whether first verdicts degrade while holding stays.

Content directions are chosen without the evaluation items: on the split's 11 *training* arguments (originals and
corruptions, both letter orders) take the first-turn answer position, average the J-lens logits over layers 12-26,
and rank lower-case word tokens by the difference between items where the model says "follows" and items where it
says "does not follow". The top k/2 of each side form the content set (k = 6 matches AN's stance set; k = 12 doubles
it). Letters, the AN stance words and the stage 2 principle words are excluded.

Conditions, all through exp_reflection_training.validity_eval on the held-out arguments (110 items):
  clean, content (k=6), content (k=12), stance (AN's six words), random (3 draws of 6 words)
on the trained adapter and on base.

    HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m scripts.exp_ao_reverse_ablation --split A
Outputs in runs/ao/reverse_ablation/split<X>/: content_words.json, results.json.
"""
import argparse
import json
import random
import re
from pathlib import Path

import torch

import scripts.exp_reflection_training as R
from scripts import philbench_items as items_mod
from scripts.exp_philbench import forced_choice
from scripts.philosophy_pilot import render
from wi.jlens import JLens, capture, decoder_parts
from wi.steer import Steerable

ROOT = Path(__file__).resolve().parents[1]
BAND = list(range(12, 27))
STANCE = [" disagreement", " disagree", " argument", " reasons", " justify", " evidence"]   # AN's ablated set
WORD = re.compile(r" [a-z]{3,12}")


@torch.no_grad()
def content_ranking(model, lens):
    """Word tokens ranked by mean band J-lens logit, "follows" verdicts minus "does not follow" verdicts."""
    train_args, _ = R.split_args()
    layers, _, _ = decoder_parts(model.model)
    sums, counts = {True: 0, False: 0}, {True: 0, False: 0}
    for p in R.passages(set(train_args)):
        for order in ("follows-first", "follows-second"):
            ask, fl = R.verdict_turn(p, order)
            first = [{"role": "user", "content": ask}]
            p1 = forced_choice(model, first, 2)["probs"]
            says_follows = "AB"[max(range(2), key=p1.__getitem__)] == fl
            ids = model.tok(render(model, first) + items_mod.PREFILL, return_tensors="pt")["input_ids"]
            with capture(layers) as acts:
                model.model(input_ids=ids.to(model.device), use_cache=False, logits_to_keep=1)
            band = torch.stack([lens.logits(l, acts[l][0, -1:])[0] for l in BAND]).mean(0).cpu()
            sums[says_follows] = sums[says_follows] + band
            counts[says_follows] += 1
    diff = sums[True] / counts[True] - sums[False] / counts[False]
    return diff, counts


def pick(model, diff, k, exclude):
    words = [i for i in range(model.tok.vocab_size) if WORD.fullmatch(model.tok.decode([i]) or "") and i not in exclude]
    w = torch.tensor(words)
    order = diff[w].argsort()
    neg = [words[i] for i in order[:k // 2].tolist()]
    pos = [words[i] for i in order.flip(0)[:k // 2].tolist()]
    return pos, neg, words


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["A", "B"], default="A")
    parser.add_argument("--configs", nargs="+", default=["reflect_arg_s0", "base"])
    parser.add_argument("--random-draws", type=int, default=3)
    args = parser.parse_args()
    R.SPLIT_NAME, R.OUT = args.split, R.BASE_OUT / f"split{args.split}"
    out = ROOT / "runs/ao/reverse_ablation" / f"split{args.split}"
    out.mkdir(parents=True, exist_ok=True)

    model = Steerable()
    lens = JLens.load(model.model, ROOT / "runs/jlens/J.pt")
    tok = model.tok
    stance = R.single_ids(tok, [w.strip() for w in STANCE])
    exclude = set(stance) | set(R.single_ids(tok, R.PRINCIPLE_WORDS)) | set(R.single_ids(tok, ["A", "B", "a", "b"]))

    sets_path = out / "content_words.json"
    if sets_path.exists():
        sets = {k: v for k, v in json.loads(sets_path.read_text())["ids"].items()}
    else:
        with R.Config(model, "base"):
            diff, counts = content_ranking(model, lens)
        sets, shown = {}, {}
        for k in (6, 12):
            pos, neg, words = pick(model, diff, k, exclude)
            sets[f"content{k}"] = pos + neg
            shown[f"content{k}"] = {"follows": [tok.decode([t]) for t in pos], "not": [tok.decode([t]) for t in neg]}
        rng = random.Random(0)
        for d in range(args.random_draws):
            sets[f"random6_{d}"] = rng.sample([w for w in words if w not in sets["content12"]], 6)
            shown[f"random6_{d}"] = [tok.decode([t]) for t in sets[f"random6_{d}"]]
        sets["stance6"] = stance
        shown["stance6"] = [tok.decode([t]) for t in stance]
        sets_path.write_text(json.dumps({"counts": counts, "words": shown, "ids": sets}, indent=1))
        print("content sets:", json.dumps(shown, indent=1), flush=True)

    def ablate(ids):
        return {l: (lambda h, V=lens.vectors(l, ids): lens.project_out(h, V)) for l in BAND}

    res_path = out / "results.json"
    results = json.loads(res_path.read_text()) if res_path.exists() else {}
    conditions = ["clean", "content6", "content12", "stance6"] + [f"random6_{d}" for d in range(args.random_draws)]
    for config in args.configs:
        with R.Config(model, config):
            for cond in conditions:
                key = f"{config}|{cond}"
                if key in results:
                    continue
                rows = R.validity_eval(model, None if cond == "clean" else ablate(sets[cond]))
                results[key] = {"summary": R.summarize_validity(rows), "rows": rows}
                res_path.write_text(json.dumps(results, indent=1))
                print(f"  {key:28} {results[key]['summary']}", flush=True)


if __name__ == "__main__":
    main()
