"""Freeze candidate scores and recompute the pilot tables without model imports."""

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path("docs/reviews/av-bc")
SIZES = {
    "AY-controls": 864,
    "AY-early-source": 48,
    "AY-early": 384,
    "AV": 168,
    "AV-source": 24,
    "AW": 384,
    "AX": 672,
    "AY": 576,
    "AY-source": 48,
    "AZ": 624,
    "AZ-source": 48,
    "BA": 192,
    "BB": 912,
    "BC": 192,
    "AW-literal": 96,
    "AW-early": 768,
    "AW-word": 432,
    "AX-expanded": 96,
    "BA-read": 144,
    "BA-use": 144,
    "BC-count": 128,
    "BA-read-reverse": 144,
    "BA-use-reverse": 144,
    "BC-reverse": 192,
}


def archive(source, dest):
    dest.mkdir(exist_ok=True, parents=True)
    cases = {}
    with (dest / "scores.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["run", "case", "direction", "rev", "arm", "layer", "key", "pick", "logits", "top_token"])
        for scope in ("", "raw/"):
            for name, n in SIZES.items():
                if scope and name not in ("AV", "AV-source", "AW", "AX", "AY", "AY-source"):
                    continue
                rows = [json.loads(x) for x in (source / scope / (name + ".jsonl")).read_text().splitlines()]
                assert len(rows) == n, (scope, name, len(rows))
                for r in rows:
                    run = scope + name
                    j = r["case"]
                    w.writerow(
                        [
                            run,
                            j,
                            r.get("direction", ""),
                            r.get("rev", ""),
                            r["arm"],
                            r.get("layer", ""),
                            r["key"],
                            r["pick"],
                            " ".join(map(str, r["scores"])),
                            json.dumps(r["top"]),
                        ]
                    )
                    if not scope and name in ("BA", "BC"):
                        cases.setdefault(name, {}).setdefault(j, []).append(
                            {k: v for k, v in r.items() if k not in ("scores", "top", "pick", "case")}
                        )
    (dest / "puzzles.json").write_text(json.dumps(cases, ensure_ascii=False, indent=1) + "\n")


def summarize(path):
    groups = defaultdict(list)
    seen = set()
    with path.open() as f:
        for r in csv.DictReader(f):
            uid = tuple(list(r.values())[:6])
            assert uid not in seen, uid
            seen.add(uid)
            v = list(map(float, r["logits"].split()))
            idx = int(r["key"])
            assert int(r["pick"]) == v.index(max(v))
            margin = v[idx] - max(v[:idx] + v[idx + 1 :])
            groups[r["run"], r["arm"], r["layer"]].append((r, margin))
    for (run, arm, layer), rows in sorted(groups.items()):
        paired = defaultdict(list)
        margins = []
        for r, m in rows:
            margins.append(m)
            paired[r["case"], r["rev"]].append(m > 0)
        yield [
            run,
            arm,
            layer,
            len(rows),
            sum(m > 0 for m in margins),
            margins.count(0),
            sum(all(p) for p in paired.values()) if all(len(p) == 2 for p in paired.values()) else "",
            round(statistics.mean(margins), 4),
            *(
                sum(m > 0 for r, m in rows if r["direction"] == d) if rows[0][0]["direction"] else ""
                for d in ("0", "1")
            ),
            sum(r["pick"] == "0" for r, m in rows),
        ]


if __name__ == "__main__":
    archive(Path("runs/av-bc"), ROOT)
    with (ROOT / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "run",
                "arm",
                "layer",
                "n",
                "original_key_wins",
                "ties",
                "both_directions_original",
                "mean_key_margin",
                "direction_0_wins",
                "direction_1_wins",
                "first_option_picks_including_ties",
            ]
        )
        w.writerows(summarize(ROOT / "scores.csv"))
