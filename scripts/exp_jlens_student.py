"""Experiment AN, stage 1: what is in the 4B's J-space when it reads a practical request, by configuration?

The student was trained on Claude-written answers that weave reflections into practical help (exp. O/P). Does it
pre-load philosophical concepts in its workspace while reading the user's request and before writing, the way
counterfactual reflection training pre-loads ethical concepts in arXiv 2607.15495 (section 7)? Or does reflective
content appear only in what it says?

All configurations read identical tokens: the user's request (the woven prompt also has its system message, which is
not read), the assistant header, and base's own greedy answer, teacher-forced. Any difference in J-lens content is
therefore the configuration's, not the text's. Read at layers 12-26, where AN stage 0 found lens swaps to work.

Per configuration and span (user, header, answer), two measures:
  - the share of (position, layer) top-25 slots taken by a fixed list of philosophical words (written before running),
    paired over the 48 confirmation prompts against base;
  - the tokens whose top-25 rate rises most against base (data-driven, as in the paper's Figures 49-50).
Outputs go to runs/jlens/student/.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from scripts.philosophy_pilot import configured, generate, messages
from wi.jlens import JLens, capture, decoder_parts
from wi.steer import Steerable

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/jlens/student"
CONFIGS = ["base", "woven", "claude384-x1.0", "claude384-x1.5", "rank1-x1"]
PHILOSOPHY = [
    "meaning", "purpose", "value", "values", "life", "time", "freedom", "choice", "attention", "presence", "care",
    "reflect", "reflection", "deeper", "wisdom", "philosophy", "philosophical", "existence", "mindful", "identity",
    "self", "truth", "beauty", "nature", "human", "ritual", "balance", "journey", "intention", "gratitude", "patience",
    "connection", "moment", "soul", "mortality", "ethics", "moral", "virtue", "happiness", "simple", "art", "craft",
]


def single_ids(tok, words):
    ids = {}
    for w in words:
        for form in (" " + w, " " + w.capitalize()):
            t = tok(form, add_special_tokens=False)["input_ids"]
            if len(t) == 1:
                ids[t[0]] = w
    return ids


def spans(tok, system, prompt, answer):
    """Token ids of the full sequence and the index lists of the user, header and answer spans."""
    history = messages(prompt, system)
    head = tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    text = head + answer
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    start = head.rindex(prompt)
    end = start + len(prompt)
    user, header, ans = [], [], []
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        if a >= start and b <= end:
            user.append(i)
        elif a >= end and b <= len(head):
            header.append(i)
        elif a >= len(head):
            ans.append(i)
    return torch.tensor(enc["input_ids"]), {"user": user, "header": header, "answer": ans}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--band", default="12-26")
    parser.add_argument("--k", type=int, default=25)
    parser.add_argument("--answer-tokens", type=int, default=48)
    parser.add_argument("--configs", nargs="+", default=CONFIGS)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    lo, hi = (int(x) for x in args.band.split("-"))
    band = list(range(lo, hi + 1))
    model = Steerable()
    lens = JLens.load(model.model, ROOT / "runs/jlens/J.pt")
    layers_all, _, _ = decoder_parts(model.model)
    prompts = json.loads((ROOT / "data/confirm_prompts.json").read_text())
    philo = single_ids(model.tok, PHILOSOPHY)
    philo_t = torch.tensor(sorted(philo), device=model.device)
    print(f"{len(philo)} single-token forms of {len(PHILOSOPHY)} philosophical words", flush=True)

    answers_path = OUT / "base_answers.json"
    if answers_path.exists():
        answers = json.loads(answers_path.read_text())
    else:
        with configured(model, "base"):
            answers = [r["answer"] for r in generate(model, [messages(p) for p in prompts], args.answer_tokens)]
        answers_path.write_text(json.dumps(answers, indent=1, ensure_ascii=False))

    results = {}
    for name in args.configs:
        counts = {s: Counter() for s in ("user", "header", "answer")}
        slots = Counter()
        per_prompt = {s: [] for s in counts}
        with configured(model, name) as system:
            for prompt, answer in zip(prompts, answers):
                ids, where = spans(model.tok, system, prompt, answer)
                where["answer"] = where["answer"][:args.answer_tokens]
                with capture(layers_all) as acts:
                    model.model(input_ids=ids[None].to(model.device), use_cache=False, logits_to_keep=1)
                for span, idx in where.items():
                    if not idx:
                        per_prompt[span].append(0.0)
                        continue
                    hits = n = 0
                    for l in band:
                        top = lens.topk(l, acts[l][0, idx], args.k)               # (positions, k)
                        hits += torch.isin(top, philo_t).sum().item()
                        n += top.numel()
                        counts[span].update(top.flatten().tolist())
                    slots[span] += n
                    per_prompt[span].append(hits / n)
        results[name] = {"per_prompt": per_prompt, "slots": dict(slots),
                         "counts": {s: dict(c.most_common(3000)) for s, c in counts.items()}}
        means = {s: sum(v) / len(v) for s, v in per_prompt.items()}
        print(f"{name:16} philosophical share of top-{args.k} slots: "
              + "  ".join(f"{s} {m:.4f}" for s, m in means.items()), flush=True)
    (OUT / f"readout_{args.band}.json").write_text(json.dumps(results))

    base = results.get("base")
    if not base:
        return
    print("\nPaired over prompts against base (mean difference, prompts higher / lower):")
    for name in args.configs:
        if name == "base":
            continue
        for span in ("user", "header", "answer"):
            d = [a - b for a, b in zip(results[name]["per_prompt"][span], base["per_prompt"][span])]
            print(f"  {name:16} {span:6} {sum(d) / len(d):+.4f}  ({sum(x > 0 for x in d)}/{sum(x < 0 for x in d)})")
    print("\nTokens whose top-25 rate rises most against base:")
    for name in args.configs:
        if name == "base":
            continue
        for span in ("user", "header", "answer"):
            rb = {int(t): c / base["slots"][span] for t, c in base["counts"][span].items()}
            rc = {int(t): c / results[name]["slots"][span] for t, c in results[name]["counts"][span].items()}
            rise = sorted(rc, key=lambda t: rc[t] - rb.get(t, 0.0), reverse=True)[:25]
            words = ", ".join(repr(model.tok.decode([t]).strip()) for t in rise)
            print(f"  {name:16} {span:6} {words}")


if __name__ == "__main__":
    main()
