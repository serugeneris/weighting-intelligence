"""BD/BE. Transfer comparison states to independent yes/no questions."""

import csv
from pathlib import Path

import torch

from scripts.judgment import Replay
from scripts.number_words import e, prompt

ROOT = Path("docs/reviews/reuse")
VALUES = [34, 35, 44, 45, 54, 55, 64, 65]
BLOCKS = (4, 8, 12, 15, 19, 23, 27)
TASKS = {"size": "Is it greater than 50?", "parity": "Is it even?"}
SITES = ("cue", "line", "end", "span")


def truth(task, v):
    if task == "mixed":
        return v > 46
    return v > 50 if task == "size" else v % 2 == 0


def question(v, task):
    head = e.ids(f"<|im_start|>user\nNumber: {v}")
    tail = e.ids("\n" + TASKS[task] + " Reply Yes or No.\nAnswer:")
    seq = head + tail + e.ids("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer:")
    assert seq[len(head)] == e.ids("\n")[0]
    assert head[-2:] == e.ids(str(v))
    return seq, len(head) - 1


class Batch:
    replay = Replay.replay

    def __init__(self, items, answers):
        seq, ends = zip(*items)
        assert len(set(ends)) == 1
        n = ends[0]
        self.sites = {"cue": [-1], "line": [n + 1], "end": [n], "span": [n - 1, n, n + 1]}
        self.picks = [e.answer(s) for s in answers]
        self.states, self.kw = {}, {}

        def save(k):
            def hook(m, args, kw, out):
                assert kw.get("past_key_values") is None
                self.kw[k] = kw
                if k in BLOCKS or k < 4:
                    self.states[k] = out.clone()

            return hook

        hooks = [layer.register_forward_hook(save(k), with_kwargs=True) for k, layer in enumerate(e.layers)]
        try:
            x = torch.tensor(seq, device=e.device)
            y = e.model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False, logits_to_keep=1)
            self.base = y.logits[:, -1].float().cpu()[:, self.picks]
        finally:
            for hook in hooks:
                hook.remove()

    def patch(self, donor, k, site, indices):
        h = self.states[k].clone()
        h[:, self.sites[site]] = donor.states[k][:, donor.sites[site]][indices]
        return self.replay(k, h)


def comparison(v, opponent, fmt):
    seq, pos = prompt((0, opponent, v), fmt)
    return seq, pos[1]


def run():
    swap = [i ^ 5 for i in range(len(VALUES))]
    sources = {}
    for fmt in ("digits", "words"):
        for role, opp in (("win", 83), ("lose", 21)):
            donor = Batch([comparison(v, opp, fmt) for v in VALUES], "AB")
            assert (donor.base[:, int(role == "win")] > donor.base[:, int(role == "lose")]).all()
            sources[fmt, role] = donor
    with (ROOT / "scores.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["task", "source", "role", "block", "site", "recipient", "donor", "clean", "same", "changed"]
        )
        for task in TASKS:
            dest = Batch([question(v, task) for v in VALUES], ["Yes", "No"])

            def margin(y):
                return (y[:, 0] - y[:, 1]).tolist()

            base = margin(dest.base)
            print(task, base, flush=True)
            for k in BLOCKS:
                assert torch.allclose(dest.replay(k, dest.states[k].clone()), dest.base, atol=0.125)
                for (fmt, role), donor in {("natural", "none"): dest, **sources}.items():
                    for site in SITES:
                        if site == "span" and fmt == "words":
                            continue
                        same = base if donor is dest else margin(dest.patch(donor, k, site, slice(None)))
                        changed = margin(dest.patch(donor, k, site, swap))
                        for i, v in enumerate(VALUES):
                            w.writerow(
                                [task, fmt, role, k, site, v, VALUES[swap[i]], base[i], same[i], changed[i]]
                            )
                f.flush()
                print(task, k, flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        e.init(4)
        run()
