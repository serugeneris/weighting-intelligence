"""Compare relative city similarities across languages and model sizes."""

import csv
import sys
from itertools import combinations, product

import torch
from torch.nn.functional import normalize

from scripts.city_transfer import EN, ROOT, ZH, Batch, e

NAMES = {
    "en": EN
    + [
        "London",
        "Liverpool",
        "Tokyo",
        "Osaka",
        "Berlin",
        "Hamburg",
        "Madrid",
        "Barcelona",
        "Beijing",
        "Shanghai",
    ],
    "zh": ZH + ["伦敦", "利物浦", "东京", "大阪", "柏林", "汉堡", "马德里", "巴塞罗那", "北京", "上海"],
}


def collect(size):
    with (ROOT / f"geometry_{size}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["lang", "site", "block", "a", "b", "cosine"])
        for lang, names in NAMES.items():
            items = []
            for name in names:
                prefix = (
                    e.ids(
                        "<|im_start|>user\nIn this puzzle, X stands for"
                        + (" " if lang == "en" else "")
                        + name
                    )
                    if lang == "en"
                    else e.ids("<|im_start|>user\n在这个谜题中，X代表" + name)
                )
                assert e.tok.decode([prefix[-1]]).strip() == name
                tail = e.ids(".\nCity: X\n" if lang == "en" else "。\n城市： X\n")
                items.append((prefix + tail, len(prefix) - 1))
            b = Batch(items, ["Yes", "No"])
            for k in (0, 4, 8, 12, 19):
                for site, pos in [("name", b.sites["end"][0]), ("alias", -2)]:
                    x = b.states[k][:, pos].float().cpu()
                    x = normalize(x - x.mean(0))
                    cos = x @ x.T
                    for i, j in combinations(range(len(names)), 2):
                        w.writerow([lang, site, k, i, j, float(cos[i, j])])


def report():
    n = len(NAMES["en"])
    mats = {}
    for size in (2, 4):
        with (ROOT / f"geometry_{size}.csv").open() as f:
            for r in csv.DictReader(f):
                key = (size, r["lang"], r["site"], int(r["block"]))
                mat = mats.setdefault(key, torch.zeros(n, n))
                i, j = int(r["a"]), int(r["b"])
                mat[i, j] = mat[j, i] = float(r["cosine"])
    g = torch.Generator().manual_seed(912)
    perms = {
        "country": torch.tensor(
            [[i ^ bits[i // 2] for i in range(n)] for bits in product((0, 1), repeat=n // 2)]
        ),
        "status": torch.stack(
            [
                torch.stack([2 * torch.randperm(n // 2, generator=g) + i for i in range(2)], 1).flatten()
                for _ in range(1024)
            ]
        ),
    }
    i, j = torch.triu_indices(n, n, 1)
    keep = i // 2 != j // 2
    aidx, bidx = i[keep], j[keep]
    design = torch.cat(
        [
            torch.eye(n)[aidx] + torch.eye(n)[bidx],
            torch.eye(49)[7 * (aidx // 2) + bidx // 2],
            (aidx % 2 == bidx % 2).float()[:, None],
        ],
        1,
    ).double()
    residual = torch.eye(len(aidx), dtype=torch.double) - design @ torch.linalg.pinv(design)

    def adjusted(mat):
        return normalize(residual @ mat[aidx, bidx].double(), dim=0)

    def norm(x):
        return normalize(x - x.mean(-1, keepdim=True), dim=-1)

    with (ROOT / "geometry.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["left", "right", "site", "block", "r", "country_ge_128", "status_ge_1024", "adjusted_r"])
        for a, b in combinations(product((2, 4), ("en", "zh")), 2):
            for site, k in product(("name", "alias"), (0, 4, 8, 12, 19)):
                x = norm(mats[(*a, site, k)][i, j])
                y = mats[(*b, site, k)]
                r = x @ norm(y[i, j])
                ge = [int(((norm(y[p[:, i], p[:, j]]) @ x) >= r - 1e-6).sum()) for p in perms.values()]
                w.writerow(
                    [
                        str(a[0]) + a[1],
                        str(b[0]) + b[1],
                        site,
                        k,
                        float(r),
                        *ge,
                        float(adjusted(mats[(*a, site, k)]) @ adjusted(y)),
                    ]
                )


if __name__ == "__main__":
    with torch.inference_mode():
        torch.set_num_threads(2)
        if sys.argv[1] == "report":
            report()
        else:
            size = int(sys.argv[1])
            e.init(size)
            collect(size)
