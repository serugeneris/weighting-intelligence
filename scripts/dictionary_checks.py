"""Score the split-prompt test and fixed instruction controls."""

import csv
from collections import Counter, defaultdict

from scripts.dictionary import ROOT


def bridge(name="bridge"):
    counts = defaultdict(Counter)
    with (ROOT / f"{name}.csv").open() as f:
        for r in csv.DictReader(f):
            c = counts[r["site"], r["block"]]
            c["n"] += 1
            c["clean"] += r["clean"] == r["original"]
            c["translate"] += r["source_pred"] == r["middle"]
            c["visible"] += r["visible_pred"] == r["expected"]
            c["endpoint"] += r["endpoint_pred"] == r["expected"]
            c["six_endpoint"] += int(r["six_pred"]) == 3 + int(r["expected"])
            c["six_middle"] += r["six_pred"] == r["middle"]
            if r["original"] != r["expected"]:
                c["changed_n"] += 1
                c["changed"] += r["endpoint_pred"] == r["expected"]
                c["changed_six"] += int(r["six_pred"]) == 3 + int(r["expected"])
    fields = [
        "n",
        "clean",
        "translate",
        "visible",
        "endpoint",
        "six_endpoint",
        "six_middle",
        "changed_n",
        "changed",
        "changed_six",
    ]
    with (ROOT / f"{name}_summary.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["site", "block", *fields])
        for key, c in counts.items():
            w.writerow([*key, *[c[k] for k in fields]])


def formats():
    counts = defaultdict(Counter)
    with (ROOT / "format.csv").open() as f:
        for r in csv.DictReader(f):
            c = counts[r["arm"]]
            c["n"] += 1
            c["target"] += r["target"] == r["pred"]
            c["wrong_endpoint"] += r["alternative"] == r["pred"]
            c["top"] += int(r["top_correct"])
    with (ROOT / "format_summary.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        fields = ["n", "target", "wrong_endpoint", "top"]
        w.writerow(["arm", *fields])
        for arm, c in counts.items():
            w.writerow([arm, *[c[k] for k in fields]])


if __name__ == "__main__":
    bridge()
    bridge("options")
    formats()
