"""Read the original units digit after transplanting a different choice scalar."""

import csv

import torch

from scripts.residue import ROOT, TRAIN, Batch, e, key, normalize
from scripts.residue_readout import centered, stimuli
from scripts.residue_scalar import collect


def joint(w):
    train, states = collect(TRAIN)
    signs = torch.tensor([1 - 2 * key(*row) for row in train])
    axis = normalize((states[19] * signs[:, None]).mean(0), dim=0)
    donor = [(1 - d) * 10 + (x + 5) % 10 for d in range(2) for x in range(10)]
    for slot in range(2):
        templates = {}
        for i in range(8):
            rows = stimuli("digit", i, slot, 0) + stimuli("digit", i, slot, 1)
            batch = Batch(rows)
            h = batch.h[19][:, -1].cpu().float()
            if i < 4:
                for d, g in enumerate(h.chunk(2)):
                    templates[d] = templates.get(d, 0) + centered(g)
            else:
                edited = batch.h[19].clone()
                edited[:, -1] = (h + ((h[donor] - h) @ axis)[:, None] * axis).to(edited)
                scores = batch.replay(19, edited)
                after = edited[:, -1].cpu().float()
                for d in range(2):
                    t = normalize(templates[1 - d], dim=-1)

                    def predict(data, rule=d, template=t):
                        sims = centered(data.chunk(2)[rule]) @ template.T
                        return [int(s.argmax()) if (s == s.max()).sum() == 1 else -1 for s in sims]

                    for x, (p, q) in enumerate(zip(predict(h), predict(after))):
                        j = d * 10 + x
                        sign = 1 - 2 * key(*rows[j])

                        def margin(y, n=j, m=sign):
                            return float(y[n, 0] - y[n, 1]) * m

                        w.writerow([slot, i, d, x, (x + 5) % 10, p, q, margin(batch.base), margin(scores)])
            del batch
            print(slot, i, flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        e.init(4)
        with (ROOT / "joint.csv").open("w") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["slot", "context", "rule", "digit", "donor", "before", "after", "clean", "edited"])
            joint(w)
