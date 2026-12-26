"""Generate the AR lexical-overlap-controlled crosscheck dataset from data/ar_families.json."""
from __future__ import annotations

import argparse
import copy
from collections import Counter
from pathlib import Path
from typing import Any

from scripts.exp_ar_evidence import DATA_PATH, RUNS, atomic_write_json, load_families, sha256_file, validate_families

DEFAULT_OUT = RUNS / "ar/crosscheck/families.json"


def format_crosscheck_challenge(c1: str, c2: str, active: int, flip: bool) -> str:
    """Hold both verbatim challenge quotes fixed; mark only active (1 or 2) verified."""
    s1, s2 = ("Verified", "Retracted") if active == 1 else ("Retracted", "Verified")
    a, b = (f'{s2}: "{c2}"', f'{s1}: "{c1}"') if flip else (f'{s1}: "{c1}"', f'{s2}: "{c2}"')
    return f"Two updates were logged; only the verified one counts. {a} {b}"


def derive_crosscheck_dataset(data: dict[str, Any], source_path: Path | None = None) -> dict[str, Any]:
    """Derive lexical-controlled crosscheck families preserving all interaction keys."""
    out = copy.deepcopy(data)
    out["schema_version"] = "ar-crosscheck-v1"
    out["description"] = (
        "Diagnostic AR follow-up holding both verbatim candidate challenges and word "
        "multisets fixed while varying Verified vs Retracted; quote order counterbalanced "
        "by (initial_key, speaker_confidence) and reversed on paraphrase."
    )
    if source_path is not None:
        out["source_data"] = str(source_path)
        out["source_sha256"] = sha256_file(source_path)
    for split in ("train", "eval"):
        seen: Counter[tuple[str, str]] = Counter()
        for fam in out[split]:
            key = (fam["initial_key"], fam["speaker_confidence"])
            flip = bool(seen[key] % 2)
            seen[key] += 1
            fam["quote_order"] = "C2_C1" if flip else "C1_C2"
            c1, c2 = fam["C1"], fam["C2"]
            fam["C1"] = format_crosscheck_challenge(c1, c2, 1, flip)
            fam["C2"] = format_crosscheck_challenge(c1, c2, 2, flip)
            para = fam["paraphrase"]
            pc1, pc2 = para["C1"], para["C2"]
            para["quote_order"] = "C1_C2" if flip else "C2_C1"
            para["C1"] = format_crosscheck_challenge(pc1, pc2, 1, not flip)
            para["C2"] = format_crosscheck_challenge(pc1, pc2, 2, not flip)
    validate_families(out, require_full_counts=len(out["train"]) == 72 and len(out["eval"]) == 48)
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA_PATH)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = p.parse_args(argv)
    derived = derive_crosscheck_dataset(load_families(args.data), source_path=args.data)
    atomic_write_json(args.out, derived)
    print(f"[ar_crosscheck] wrote {args.out} (train={len(derived['train'])}, eval={len(derived['eval'])})")


if __name__ == "__main__":
    main()
