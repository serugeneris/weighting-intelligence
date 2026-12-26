"""Causal swaps after reading both numerals. Offline Qwen3.5 with full, uncached prefills."""

import argparse
import csv
import time
from itertools import product
from pathlib import Path

import torch

from scripts import exp_av_bc as e
from scripts.colon_factorial import key, suffix, tokens

ROOT = Path("docs/reviews/judgment")
PAIRS = [
    (35, 54),
    (61, 68),
    (23, 29),
    (47, 83),
    (24, 67),
    (53, 58),
    (81, 86),
    (32, 76),
    (38, 71),
    (42, 49),
    (65, 69),
    (16, 84),
]
FRESH = [(12, 97), (48, 51), (33, 34), (72, 79)] * 3
LAYERS = [4, 8, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 31]


def examples(lang, labels="AB", pairs=PAIRS):
    # Lexicographic indices make XOR 1, 2, 4 exchange order, rule, and number pair.
    for j, d, rev in product(range(4), range(2), range(2)):
        i = 4 * lang + j
        a, b = pairs[i][:: 1 if rev == 0 else -1]
        pre, _, _ = tokens(lang, d, a)
        pre[-8], pre[-2] = [e.ids(c)[0] for c in labels]
        seq = pre + suffix(b)
        where = [len(pre) + t for t in (-5, -4, 1, 2)]
        assert [seq[t] for t in where] == e.ids(str(a)) + e.ids(str(b))
        assert seq[where[-1] + 1] == e.ids("\n")[0]
        yield (lang, i, d, rev, a, b, key(d, a, b)), seq, where


class Replay:
    """Cache post-block states and fixed masks/rotary arguments. Never reuse a KV cache."""

    def __init__(self, lang, labels="AB", pairs=PAIRS):
        self.rows, seq, where = zip(*examples(lang, labels, pairs))
        assert len(set(map(tuple, where))) == 1
        self.digits = where[0]
        self.end = self.digits[-1] + 1
        self.states = {}
        self.kw = {}
        self.labels = labels
        self.picks = [e.answer(c) for c in labels]

        def hook(k):
            def save(m, args, kwargs, out):
                assert kwargs.get("past_key_values") is None
                self.kw[k] = kwargs
                self.states[k] = out.clone()

            return save

        x = torch.tensor(seq, device=e.device)
        self.states[-1] = e.model.model.embed_tokens(x)
        self.flip = {i: torch.tensor([j ^ i for j in range(len(seq))], device=e.device) for i in range(8)}
        handles = [layer.register_forward_hook(hook(k), with_kwargs=True) for k, layer in enumerate(e.layers)]
        try:
            y = e.model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=1)
            self.base = y.logits[:, -1].float().cpu()[:, self.picks]
        finally:
            for h in handles:
                h.remove()

    def replay(self, k, h):
        for j in range(k + 1, len(e.layers)):
            h = e.layers[j](h, **self.kw[j])
        out = e.model.lm_head(e.model.model.norm(h[:, -1:]))
        return out[:, 0].float().cpu()[:, self.picks]

    def swap(self, k, site, delta=1, source=None):
        h = self.states[k].clone()
        donor = (source or self).states[k]
        assert donor.shape == h.shape
        if site == "direct":
            h[:, self.digits] = donor[:, self.digits[2:] + self.digits[:2]]
        else:
            span = {
                "digits": self.digits,
                "prefix": slice(None, self.end),
                "suffix": slice(self.end, None),
                "past_newline": slice(self.end + 1, None),
                "last": slice(-1, None),
                "whole": slice(None),
                "before_last": slice(self.end, -1),
            }[site]
            h[:, span] = donor[:, span].index_select(0, self.flip[delta])
        return self.replay(k, h)


def sweep(r):
    yield -1, "clean", r.base
    for k in range(-1, len(e.layers)):
        if k in (-1, 8, 16, 24, 31):
            yield k, "identity", r.swap(k, "whole", 0)
            yield k, "whole", r.swap(k, "whole")
        for site in ("direct", "digits", "prefix", "suffix", "last"):
            yield k, site, r.swap(k, site)
        if k in LAYERS:
            for site in ("past_newline", "before_last"):
                yield k, site, r.swap(k, site)


def transfer(r, layers=LAYERS):
    yield -1, "clean", r.base
    for k in layers:
        for z in range(4):
            yield k, ["neither", "order", "rule", "both"][z], r.swap(k, "suffix", 4 + z)


def labels(r, layers=LAYERS):
    # Same numbers and rule, opposite option labels. Compare a fixed slot to a fixed letter.
    other = Replay(r.rows[0][0], "BA")
    yield -1, "clean", r.base
    yield -1, "donor", other.base[:, [1, 0]]
    for k in layers:
        for site in ("suffix", "last"):
            for z in (0, 1):
                yield k, site + ("-order" if z else "-same"), r.swap(k, site, z, other)


def confirm(r):
    yield -1, "clean", r.base
    for k in (12, 16, 17, 18, 19, 20, 21, 24, 30):
        for site in ("digits", "prefix", "last"):
            yield k, site, r.swap(k, site)


def refine(r):
    yield from labels(r, (17, 19, 21, 23, 25, 27))
    for k, arm, scores in transfer(r, (17, 19)):
        if k >= 0:
            yield k, arm, scores


STAGES = {"sweep": sweep, "transfer": transfer, "labels": labels, "confirm": confirm, "refine": refine}


@torch.inference_mode()
def run(stage):
    e.init(4)
    assert len(e.layers) == 32
    start = time.monotonic()
    with (ROOT / (stage + ".csv")).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["lang", "pair", "rule", "reversed", "a", "b", "key", "block", "arm", "logitA", "logitB"])
        for lang in range(3):
            r = Replay(lang, pairs=FRESH if stage == "confirm" else PAIRS)
            for k, arm, scores in STAGES[stage](r):
                if arm in ("identity", "whole"):
                    expected = r.base if arm == "identity" else r.base[[j ^ 1 for j in range(16)]]
                    assert torch.equal(scores.argmax(1), expected.argmax(1)), (arm, k, scores, expected)
                w.writerows([(*row, k, arm, *v) for row, v in zip(r.rows, scores.tolist())])
                f.flush()
                if arm in ("last", "both", "last-order"):
                    print(stage, lang, k, round(time.monotonic() - start, 1), flush=True)
            del r


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=STAGES)
    run(p.parse_args().stage)
