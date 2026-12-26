"""Test if word comparison states can steer a constrained digit response."""

import csv
from itertools import product

import torch

from scripts.number_words import prompt
from scripts.role import CACHE, GRID, ROOT, e, rows
from scripts.role_report import center, fit, fitting_data


def numeric(row):
    d, a, b = row
    v = max(a, b) if d else min(a, b)
    seq, _ = prompt(row, "digits")
    start = e.ids("<|im_start|>user\n") + e.ids(e.RULES[0][d])
    return start + e.ids(" Reply with the number in digits.") + seq[len(start) :] + e.ids(" " + str(v // 10))


def run():
    data = torch.load(CACHE / "states.pt", weights_only=True)
    x, y = fitting_data(data["train"])
    u, a, b = fit(x, y)
    _, p, q = fit(x, y[torch.randperm(len(y), generator=torch.Generator().manual_seed(35))])
    picks = [e.ids(str(n))[0] for n in (1, 4, 5, 9)]
    shift = [4 * (j // 4) + (j + 1) % 4 for j in range(16)]
    with (ROOT / "numeric.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["slot", "side", "target", "recipient", "arm", "pred", "score1", "score4", "score5", "score9"]
        )
        for s, c in product(range(2), repeat=2):
            d = 1 - c
            text = [numeric(row) for row in rows(GRID, s, d, (21, 83)[c])]
            inputs = torch.tensor(text, device=e.device)
            cache = {}

            def capture(m, args, out, cache=cache):
                cache["h"] = out[:, -1].cpu().float()

            def predict(hook, inputs):
                handle = e.layers[19].register_forward_hook(hook)
                try:
                    out = e.model(
                        input_ids=inputs,
                        attention_mask=torch.ones_like(inputs),
                        use_cache=False,
                        logits_to_keep=1,
                    )
                    return out.logits[:, -1].float().cpu()[:, picks]
                finally:
                    handle.remove()

            baseline = predict(capture, inputs)
            h = cache["h"]
            inputs = inputs[shift]
            win = center(data["test"]["words", s, d, c])
            lose = center(data["test"]["words", s, 1 - d, c])
            arms = {
                "natural": center(h),
                "winner": win,
                "loser": lose,
                "reflect": lose - 2 * (lose @ u) @ u.T,
                "translate": (lose @ a) @ b.T,
                "shuffle": (lose @ p) @ q.T,
                "neutral": torch.zeros_like(h),
            }
            for arm in ["clean", *arms]:
                if arm == "clean":
                    scores = baseline[shift]
                else:
                    delta = arms[arm]
                    z = h.mean(0) + delta * (center(h).norm() / delta.norm().clamp_min(1e-8))

                    def patch(m, args, out, z=z):
                        edited = out.clone()
                        edited[:, -1] = z.to(out)
                        return edited

                    scores = predict(patch, inputs)
                for i, score in enumerate(scores):
                    digit = (1, 4, 5, 9)[int(score.argmax())] if (score == score.max()).sum() == 1 else -1
                    w.writerow([s, c, GRID[i], GRID[shift[i]], arm, digit, *score.tolist()])
            print(s, c, flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        e.init(4)
        run()
