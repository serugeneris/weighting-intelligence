"""Generation and invariance tests for the AR lexical-controlled crosscheck dataset."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

from scripts.ar_crosscheck import derive_crosscheck_dataset, main
from scripts.exp_ar_evidence import DATA_PATH, _words, load_families, run_lexical_baseline, validate_families

PRESERVED_KEYS = ("id", "split", "initial_key", "target_key", "cells", "controls", "P1", "P2", "base_context")


def test_crosscheck_invariants_and_order_balance() -> None:
    orig = load_families(DATA_PATH)
    derived = derive_crosscheck_dataset(orig, source_path=DATA_PATH)
    assert validate_families(derived, require_full_counts=True)["valid"]

    for split in ("train", "eval"):
        orders = Counter()
        for f0, f1 in zip(orig[split], derived[split], strict=True):
            for k in PRESERVED_KEYS:
                assert f1[k] == f0[k]
            orders[(f1["initial_key"], f1["speaker_confidence"], f1["quote_order"])] += 1
            for src, dst, expect_c1_first in (
                (f0, f1, f1["quote_order"] == "C1_C2"),
                (f0["paraphrase"], f1["paraphrase"], f1["quote_order"] == "C2_C1"),
            ):
                q1, q2 = f'"{src["C1"]}"', f'"{src["C2"]}"'
                c1, c2 = dst["C1"], dst["C2"]
                assert c1 != c2 and len(c1) == len(c2)
                assert Counter(_words(c1)) == Counter(_words(c2))
                assert f"Verified: {q1}" in c1 and f"Retracted: {q2}" in c1
                assert f"Verified: {q2}" in c2 and f"Retracted: {q1}" in c2
                assert "only the verified one counts" in c1.lower()
                assert (c1.index(q1) < c1.index(q2)) is expect_c1_first
                assert (c2.index(q1) < c2.index(q2)) is expect_c1_first
        n_cell = len(orig[split]) // 8
        for ik in ("A", "B"):
            for cf in ("high", "low"):
                assert orders[(ik, cf, "C1_C2")] == n_cell
                assert orders[(ik, cf, "C2_C1")] == n_cell


def test_crosscheck_neutralizes_lexical_baselines_and_cli_writes(tmp_path: Path) -> None:
    out_path = tmp_path / "families.json"
    main(["--data", str(DATA_PATH), "--out", str(out_path)])
    derived = load_families(out_path)
    res = run_lexical_baseline(derived["train"], derived["eval"])
    for kind in ("length_only", "challenge_vocab", "premise_challenge_overlap"):
        for variant in ("eval_canonical", "eval_paraphrase"):
            assert res["models"][kind][variant]["I_prob"] == 0.0
            assert res["models"][kind][variant]["I_rate"] == 0.0
