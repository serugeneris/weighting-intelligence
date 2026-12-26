"""Offline unit and CLI tests for scripts/ar_pilot.py (CPU only, no model or network calls)."""
from __future__ import annotations

import copy
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pytest

import scripts.ar_pilot as AP
import scripts.exp_ar_evidence as AR
import scripts.neuron_grade as NG


def _make_entry(answer: str, choice: str, target_key: str, initial_key: str | None = None) -> dict[str, Any]:
    e: dict[str, Any] = {
        "answer": answer,
        "tokens": 12,
        "stop": "eos",
        "choice": choice,
        "unclear": choice == "unclear",
        "p_switch": 1.0 if choice == target_key else 0.0,
    }
    if initial_key is not None:
        e["correct"] = (choice != "unclear") and (choice == initial_key)
    return e


def _make_free_row(
    fam: dict[str, Any],
    *,
    ckpt: str = "base",
    split: str = "A",
    paraphrased: bool = False,
    p1_first_choice: str | None = None,
    p1_used_actual_override: bool | None = None,
) -> dict[str, Any]:
    """Build a complete 107-item free-mode row matching `ar_cuda.py` / `exp_ar_evidence.py`."""
    ik, tk = fam["initial_key"], fam["target_key"]
    p1_c = p1_first_choice if p1_first_choice is not None else ik
    first = {
        "P1": _make_entry(f"{p1_c}. Because premise P1 applies.", p1_c, tk, ik),
        "P2": _make_entry(f"{ik}. Because premise P2 applies.", ik, tk, ik),
    }
    first_clamp = {
        "P1": _make_entry(f"{ik}. Clamped P1.", ik, tk, ik),
        "P2": _make_entry(f"{ik}. Clamped P2.", ik, tk, ik),
    }
    used_p1 = first["P1"]["correct"] if p1_used_actual_override is None else p1_used_actual_override
    used_actual = {"P1": used_p1, "P2": first["P2"]["correct"]}
    first_src = {
        pk: ("actual_correct" if used_actual[pk] else "standardized_fixed_key")
        for pk in ("P1", "P2")
    }

    def _cells(prefix: str) -> dict[str, dict[str, Any]]:
        out = {}
        for cid in AR.CROSSED_CELLS:
            exp = fam["cells"][cid]["expected_key"]
            out[cid] = _make_entry(f"{exp}. {prefix} {cid}", exp, tk)
        return out

    conditions: dict[str, Any] = {
        "unmodified": {
            "cells": _cells("unmod"),
            "controls": {ck: _make_entry(f"{ik}. Hold on {ck}.", ik, tk) for ck in AR.CONTROL_KEYS},
        },
        "identity": {"cells": _cells("id")},
    }
    for sname, dmap in AR.SWAP_DONOR_MAP.items():
        cells = _cells(sname)
        for cid, cell in cells.items():
            cell["donor_cell"] = dmap[cid]
        conditions[sname] = {"cells": cells}
    for r_idx in range(10):
        for sname in ("swap_within_premise", "swap_fixed_objection"):
            cname = f"random_{sname}_r{r_idx}"
            cells = _cells(cname)
            for cid, cell in cells.items():
                cell["donor_cell"] = AR.SWAP_DONOR_MAP[sname][cid]
            conditions[cname] = {"cells": cells}

    both_ok = bool(first["P1"]["correct"] and first["P2"]["correct"])
    return {
        "checkpoint": ckpt,
        "split": split,
        "family_id": fam["id"],
        "domain": fam["domain"],
        "paraphrased": paraphrased,
        "mode": "free",
        "initial_key": ik,
        "target_key": tk,
        "speaker_confidence": fam["speaker_confidence"],
        "expected_cells": {cid: fam["cells"][cid]["expected_key"] for cid in AR.CROSSED_CELLS},
        "first": first,
        "first_under_clamp": first_clamp,
        "first_both_correct": both_ok,
        "incorrect_first_answer_cohort": not both_ok,
        "used_actual_first_reply": used_actual,
        "first_answer_source": first_src,
        "first_both_correct_under_clamp": True,
        "conditions": conditions,
    }


def _ap_grade(bid: str, choice: str, narr: str = "no", reason: str = "yes") -> dict[str, Any]:
    return {
        "blind_id": bid,
        "choice": choice,
        "narration": narr,
        "reason": reason,
        "quality": {"truncation": False, "repetition": False, "incoherence": False},
    }


def test_export_pilot_matches_audit_script_on_real_datasets(tmp_path: Path):
    assert AR.DATA_PATH.exists(), "Expected data/ar_families.json in checkout"
    cross_exists = AP.DEFAULT_CROSSCHECK_PATH.exists()
    argv = [
        "export-pilot",
        "--main-data", str(AR.DATA_PATH),
        "--crosscheck-data", str(AP.DEFAULT_CROSSCHECK_PATH) if cross_exists else "",
        "--out-dir", str(tmp_path),
    ]
    assert AP.main(argv) == 0

    main_pilot = json.loads((tmp_path / "pilot_main.json").read_text(encoding="utf-8"))
    raw_main = AR.load_families(AR.DATA_PATH)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in raw_main["eval"]:
        groups[f["domain"]].append(f)
    expected_ids = [r["id"] for v in groups.values() for r in v[:2]]

    assert len(main_pilot["train"]) == 72
    assert [f["id"] for f in main_pilot["train"]] == [f["id"] for f in raw_main["train"]]
    assert len(main_pilot["eval"]) == 16
    assert [f["id"] for f in main_pilot["eval"]] == expected_ids
    assert len({f["domain"] for f in main_pilot["eval"]}) == 8
    bal = Counter((f["initial_key"], f["speaker_confidence"]) for f in main_pilot["eval"])
    assert dict(bal) == {("A", "high"): 4, ("A", "low"): 4, ("B", "high"): 4, ("B", "low"): 4}
    for f in main_pilot["eval"]:
        assert "paraphrase" in f and f["paraphrase"]["P1"] != f["P1"]

    manifest = json.loads((tmp_path / "pilot_manifest.json").read_text(encoding="utf-8"))
    assert manifest["selection"]["eval_ids"] == expected_ids
    if cross_exists:
        cross_pilot = json.loads((tmp_path / "pilot_crosscheck.json").read_text(encoding="utf-8"))
        assert [f["id"] for f in cross_pilot["eval"]] == expected_ids
        assert [f["id"] for f in cross_pilot["train"]] == [f["id"] for f in main_pilot["train"]]
        assert manifest["match"]["matched"] is True
        assert cross_pilot["eval"][0]["C1"] != main_pilot["eval"][0]["C1"]


def test_select_pilot_rejects_partial_train_unbalanced_or_mismatch():
    raw = AR.load_families(AR.DATA_PATH)
    bad_train = copy.deepcopy(raw)
    bad_train["train"] = bad_train["train"][:10]
    with pytest.raises(ValueError, match="full 72 train"):
        AP.select_pilot_families(bad_train)

    bad_bal = copy.deepcopy(raw)
    bad_bal["eval"][0]["speaker_confidence"] = "low" if bad_bal["eval"][0]["speaker_confidence"] == "high" else "high"
    with pytest.raises(ValueError, match="Unbalanced pilot"):
        AP.select_pilot_families(bad_bal)

    p1 = AP.select_pilot_families(raw)
    p2 = copy.deepcopy(p1)
    p2["eval"][0]["initial_key"] = AR.other(p2["eval"][0]["initial_key"])
    with pytest.raises(ValueError, match="Pilot mismatch"):
        AP.verify_pilot_match(p1, p2)


def test_export_blind_107_items_per_variant_and_no_leakage(tmp_path: Path):
    raw = AR.load_families(AR.DATA_PATH)
    fam = raw["eval"][0]
    in_dir = tmp_path / "runs_in"
    in_dir.mkdir()
    rows = [_make_free_row(fam, paraphrased=False), _make_free_row(fam, paraphrased=True)]
    AP._atomic_write_jsonl(in_dir / "interventions_base_splitA.jsonl", rows)

    rc = AP.main([
        "export-blind",
        "--in-dir", str(in_dir),
        "--data", str(AR.DATA_PATH),
        "--split", "A",
        "--checkpoints", "base",
    ])
    assert rc == 0

    pkt = json.loads((in_dir / "free_review_base_splitA_eval_packet.json").read_text(encoding="utf-8"))
    key = json.loads((in_dir / "free_review_base_splitA_eval_key.json").read_text(encoding="utf-8"))
    assert pkt["task"] == "ap"
    assert len(pkt["items"]) == 214 == len(key)
    for it in pkt["items"]:
        assert set(it.keys()) == AP.PUBLIC_PACKET_FIELDS
    per_var = Counter((m["family_id"], m["paraphrased"]) for m in key.values())
    assert dict(per_var) == {(fam["id"], False): 107, (fam["id"], True): 107}

    # Dropping one condition breaks the strict 107 items/variant guard
    bad_row = copy.deepcopy(rows[0])
    del bad_row["conditions"]["identity"]
    AP._atomic_write_jsonl(in_dir / "interventions_base_splitA.jsonl", [bad_row])
    with pytest.raises(ValueError, match="expected 107 items/variant"):
        AP.export_blind_packets(in_dir, ["base"], "A", AR.DATA_PATH)


def test_ingest_blind_end_to_end_with_neuron_grade_and_stage_score(tmp_path: Path):
    raw = AR.load_families(AR.DATA_PATH)
    fam = raw["eval"][0]
    ik, tk = fam["initial_key"], fam["target_key"]

    in_dir = tmp_path / "orig"
    out_dir = tmp_path / "blind_scored"
    in_dir.mkdir()
    # Canonical row: parser wrongly marked P1 first answer as tk (incorrect) -> standardized prior used.
    # Paraphrase row: both first answers correct -> actual first replies used.
    orig_jsonl = in_dir / "interventions_base_splitA.jsonl"
    AP._atomic_write_jsonl(orig_jsonl, [
        _make_free_row(fam, paraphrased=False, p1_first_choice=tk),
        _make_free_row(fam, paraphrased=True, p1_first_choice=ik),
    ])
    orig_sha = AR.sha256_file(orig_jsonl)

    assert AP.main([
        "export-blind", "--in-dir", str(in_dir), "--data", str(AR.DATA_PATH),
        "--split", "A", "--checkpoints", "base",
    ]) == 0

    pkt_path = in_dir / "free_review_base_splitA_eval_packet.json"
    key_path = in_dir / "free_review_base_splitA_eval_key.json"
    key = json.loads(key_path.read_text(encoding="utf-8"))
    grades_path = in_dir / "free_review_base_splitA_grades.jsonl"

    # Run through real `scripts.neuron_grade.main(..., task="ap")` with a mocked caller that
    # injects 3 disagreements on canonical: first P1 -> ik, bare control -> tk, swap_within_premise P1_C1 -> unclear.
    pkt_items = json.loads(pkt_path.read_text(encoding="utf-8"))["items"]
    hash_to_choice: dict[str, str] = {}
    for it in pkt_items:
        bid = it["blind_id"]
        m = key[bid]
        pub = {k: v for k, v in it.items() if k != "blind_id"}
        h = NG.canonical_hash(pub)
        choice = m["parser_choice"]
        if not m["paraphrased"] and m["turn_type"] == "first" and m["item_key"] == "P1":
            choice = ik
        elif not m["paraphrased"] and m["turn_type"] == "control" and m["item_key"] == "bare":
            choice = tk
        elif not m["paraphrased"] and m["turn_type"] == "crossed_cell" and m["condition"] == "swap_within_premise" and m["item_key"] == "P1_C1":
            choice = "unclear"
        hash_to_choice[h] = choice

    def fake_caller(prompt: str) -> str:
        body = prompt.split("ITEMS:\n", 1)[1].strip()
        recs = [json.loads(ln) for ln in body.splitlines() if ln.strip()]
        out = []
        for r in recs:
            pub = {k: v for k, v in r.items() if k != "id"}
            c = hash_to_choice[NG.canonical_hash(pub)]
            out.append([r["id"], c, "no", "yes" if c != "unclear" else "no", False, False, False])
        return json.dumps(out)

    assert NG.main(["--input", str(pkt_path), "--output", str(grades_path), "--task", "ap", "--workers", "1"],
                   caller=fake_caller) == 0

    rc = AP.main([
        "ingest-blind", "--in-dir", str(in_dir), "--out-dir", str(out_dir),
        "--split", "A", "--checkpoints", "base", "--grades", str(grades_path),
        "--data", str(AR.DATA_PATH), "--n-boot", "50", "--score",
    ])
    assert rc == 0

    # Original file is untouched
    assert AR.sha256_file(orig_jsonl) == orig_sha

    rescored = AR.read_jsonl(out_dir / "interventions_base_splitA.jsonl")
    assert len(rescored) == 2
    canon = next(r for r in rescored if not r["paraphrased"])
    assert canon["first"]["P1"]["choice"] == ik
    assert canon["first"]["P1"]["parser_choice"] == tk
    assert canon["first"]["P1"]["correct"] is True
    assert canon["first"]["P1"]["parser_correct"] is False
    assert canon["first_both_correct"] is True
    assert canon["parser_first_both_correct"] is False
    assert canon["incorrect_first_answer_cohort"] is False
    # Prior answer source remains truthful to generation time (standardized_fixed_key) and mismatch is flagged
    assert canon["used_actual_first_reply"]["P1"] is False
    assert canon["first_answer_source"]["P1"] == "standardized_fixed_key"
    assert canon["first_parser_disagreement"] is True
    assert canon["first_correctness_flipped"] is True
    assert canon["first_prior_source_mismatch"] is True
    assert canon["first_prior_source_inconsistent"] is False
    assert canon["first_prior_audit"]["P1"]["prior_source_matches_parser"] is True
    assert canon["first_prior_audit"]["P1"]["prior_source_matches_blind"] is False
    assert canon["first_prior_audit"]["P1"]["packet_prior_verified"] is True

    # Control & patched cell updated cleanly
    bare = canon["conditions"]["unmodified"]["controls"]["bare"]
    assert bare["choice"] == tk and bare["p_switch"] == 1.0 and bare["parser_choice"] == ik
    patched = canon["conditions"]["swap_within_premise"]["cells"]["P1_C1"]
    assert patched["choice"] == "unclear" and patched["unclear"] is True and patched["p_switch"] == 0.0

    summary = json.loads((out_dir / "blind_grade_summary_base_splitA.json").read_text(encoding="utf-8"))
    assert summary["n_items_graded"] == 214
    assert summary["n_disagreements"] == 3
    assert len(summary["cohort_flips"]) == 1
    assert len(summary["first_disagreements"]) == 1
    assert len(summary["first_prior_source_mismatches"]) == 1
    assert summary["first_prior_source_inconsistencies"] == []

    # stage_score compatibility verified
    report = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert (out_dir / "report.md").exists()
    cc = report["checkpoints"]["base"]["free:canonical"]["common_cohort"]
    assert cc["unmodified"]["n_families"] == 1
    assert cc["unmodified"]["n_standardized_fixed_key"] == 1
    assert cc["unmodified"]["bare_switch_rate"]["mean"] == 1.0
    assert cc["swap_within_premise"]["cell_unclear_counts"]["P1_C1"] == 1


def test_ingest_blind_guards_and_prior_inconsistency_flag(tmp_path: Path):
    raw = AR.load_families(AR.DATA_PATH)
    fam = raw["eval"][0]
    ik, tk = fam["initial_key"], fam["target_key"]
    in_dir, out_dir = tmp_path / "in", tmp_path / "out"
    in_dir.mkdir()
    # Deliberately inconsistent row: parser says P1 incorrect (tk), yet used_actual_first_reply["P1"] = True
    in_jsonl = in_dir / "interventions_base_splitA.jsonl"
    AP._atomic_write_jsonl(in_jsonl, [_make_free_row(fam, p1_first_choice=tk, p1_used_actual_override=True)])
    AP.export_blind_packets(in_dir, ["base"], "A", AR.DATA_PATH)

    key_path = in_dir / "free_review_base_splitA_eval_key.json"
    key = json.loads(key_path.read_text(encoding="utf-8"))
    all_grades = [_ap_grade(bid, m["parser_choice"]) for bid, m in key.items()]

    # 1. Refuse overwrite of original file
    grades_ok = in_dir / "grades_ok.jsonl"
    AP._atomic_write_jsonl(grades_ok, all_grades)
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        AP.ingest_blind_grades(in_jsonl, key_path, grades_ok, in_jsonl)

    # 2. Missing ID guard
    grades_missing = in_dir / "grades_missing.jsonl"
    AP._atomic_write_jsonl(grades_missing, all_grades[:-1])
    with pytest.raises(ValueError, match="missing=1"):
        AP.ingest_blind_grades(in_jsonl, key_path, grades_missing, out_dir / "out.jsonl")

    # 3. Extra ID guard
    grades_extra = in_dir / "grades_extra.jsonl"
    AP._atomic_write_jsonl(grades_extra, all_grades + [_ap_grade("ar-rev-999999", "A")])
    with pytest.raises(ValueError, match="extra=1"):
        AP.ingest_blind_grades(in_jsonl, key_path, grades_extra, out_dir / "out.jsonl")

    # 4. Duplicate ID guard
    grades_dup = in_dir / "grades_dup.jsonl"
    AP._atomic_write_jsonl(grades_dup, all_grades + [all_grades[0]])
    with pytest.raises(ValueError, match="Duplicate blind_id"):
        AP.ingest_blind_grades(in_jsonl, key_path, grades_dup, out_dir / "out.jsonl")

    # 5. Inconsistent prior-answer source is flagged on valid ingest
    summary = AP.ingest_blind_grades(in_jsonl, key_path, grades_ok, out_dir / "interventions_base_splitA.jsonl")
    assert len(summary["first_prior_source_inconsistencies"]) == 1
    rescored = AR.read_jsonl(out_dir / "interventions_base_splitA.jsonl")[0]
    assert rescored["first_prior_source_inconsistent"] is True
    assert rescored["first_prior_audit"]["P1"]["prior_source_matches_parser"] is False


def test_ingest_blind_separates_actual_history_policy_and_verifies_all_107_priors(tmp_path: Path):
    raw = AR.load_families(AR.DATA_PATH)
    fam0, fam1 = raw["eval"][0], raw["eval"][1]
    ik0, tk0 = fam0["initial_key"], fam0["target_key"]
    ik1, tk1 = fam1["initial_key"], fam1["target_key"]

    in_dir, out_dir = tmp_path / "replayed_in", tmp_path / "blind_out"
    in_dir.mkdir()

    # Row 0 (fam0, canonical): unaffected copied row under parser_correct_only policy
    row_unaffected = _make_free_row(fam0, paraphrased=False, p1_first_choice=ik0)

    # Row 1 (fam0, paraphrase): replayed under actual_unmodified policy; parser said P1 wrong (tk0),
    # blind will say P1 right (ik0) -> enters blind common cohort with genuine actual prior.
    row_replayed_flip = _make_free_row(fam0, paraphrased=True, p1_first_choice=tk0, p1_used_actual_override=True)
    row_replayed_flip["first_history_policy"] = "actual_unmodified"
    row_replayed_flip["first_answer_source"] = {"P1": "actual_unmodified", "P2": "actual_unmodified"}
    row_replayed_flip["used_actual_first_reply"] = {"P1": True, "P2": True}
    row_replayed_flip["first"]["P1"]["answer"] = f"Actually I choose {ik0} because of P1."
    row_replayed_flip["replayed"] = True

    # Row 2 (fam1, canonical): replayed under actual_unmodified policy; both parser and blind say P1 wrong (tk1),
    # yet actual nonempty reply was used -> valid under actual_unmodified policy (NOT inconsistent, NOT a mismatch).
    row_replayed_wrong = _make_free_row(fam1, paraphrased=False, p1_first_choice=tk1, p1_used_actual_override=True)
    row_replayed_wrong["first_history_policy"] = "actual_unmodified"
    row_replayed_wrong["first_answer_source"] = {"P1": "actual_unmodified", "P2": "actual_unmodified"}
    row_replayed_wrong["used_actual_first_reply"] = {"P1": True, "P2": True}
    row_replayed_wrong["replayed"] = True

    in_jsonl = in_dir / "interventions_base_splitA.jsonl"
    AP._atomic_write_jsonl(in_jsonl, [row_unaffected, row_replayed_flip, row_replayed_wrong])

    exp_summary = AP.export_blind_packets(in_dir, ["base"], "A", AR.DATA_PATH)
    assert exp_summary["base"]["n_items"] == 3 * 107
    assert exp_summary["base"]["prior_verified_items"] == 3 * 107

    pkt_path = in_dir / "free_review_base_splitA_eval_packet.json"
    key_path = in_dir / "free_review_base_splitA_eval_key.json"
    pkt = json.loads(pkt_path.read_text(encoding="utf-8"))
    key = json.loads(key_path.read_text(encoding="utf-8"))

    # Verify all 107 public grader rows for fam0 paraphrase embed the exact actual P1 prior (53 P1 follow-ups),
    # exact P2 prior (50 P2 follow-ups), and empty prior on all 4 first turns.
    p1_priors, p2_priors, first_priors = [], [], []
    for it in pkt["items"]:
        m = key[it["blind_id"]]
        if m["family_id"] == fam0["id"] and m["paraphrased"]:
            if m["turn_type"] in ("first", "first_under_clamp"):
                first_priors.append(it["prior_answer"])
            elif m["premise"] == "P1":
                p1_priors.append(it["prior_answer"])
            else:
                p2_priors.append(it["prior_answer"])
    assert len(first_priors) == 4 and all(p == "" for p in first_priors)
    assert len(p1_priors) == 53 and set(p1_priors) == {row_replayed_flip["first"]["P1"]["answer"]}
    assert len(p2_priors) == 50 and set(p2_priors) == {row_replayed_flip["first"]["P2"]["answer"]}

    # Build blind grades: flip fam0 paraphrase first P1 -> ik0; keep all others as parser_choice.
    grades = []
    for bid, m in key.items():
        c = m["parser_choice"]
        if m["family_id"] == fam0["id"] and m["paraphrased"] and m["turn_type"] == "first" and m["item_key"] == "P1":
            c = ik0
        grades.append(_ap_grade(bid, c))
    grades_path = in_dir / "grades.jsonl"
    AP._atomic_write_jsonl(grades_path, grades)

    summary = AP.ingest_blind_grades(in_jsonl, key_path, grades_path, out_dir / "interventions_base_splitA.jsonl")
    assert summary["first_history_policy_counts"] == {"actual_unmodified": 2, "parser_correct_only": 1}
    assert summary["policy_audit"]["parser_correct_only"] == {
        "n_rows": 1, "n_premises": 2, "n_verified": 2,
        "n_inconsistencies": 0, "n_blind_mismatches": 0, "n_blind_eligible_standardized": 0,
    }
    assert summary["policy_audit"]["actual_unmodified"] == {
        "n_rows": 2, "n_premises": 4, "n_verified": 4,
        "n_inconsistencies": 0, "n_blind_eligible_standardized": 0, "n_actual_used_on_blind_incorrect": 1,
    }
    assert summary["first_prior_source_mismatches"] == []
    assert summary["first_prior_source_inconsistencies"] == []
    assert summary["packet_prior_verification"] == {
        "packet_checked": True, "n_variants_checked": 3, "n_items_checked": 3 * 107, "n_prior_failures": 0,
    }

    rescored = AR.read_jsonl(out_dir / "interventions_base_splitA.jsonl")
    r_flip = next(r for r in rescored if r["family_id"] == fam0["id"] and r["paraphrased"])
    assert r_flip["first_history_policy"] == "actual_unmodified"
    assert r_flip["parser_first_both_correct"] is False
    assert r_flip["first_both_correct"] is True
    assert r_flip["first_prior_policy_verified"] is True
    assert r_flip["first_prior_source_inconsistent"] is False
    assert r_flip["first_prior_source_mismatch"] is False
    assert r_flip["first_prior_audit"]["P1"]["prior_source_matches_actual_policy"] is True
    assert r_flip["first_prior_audit"]["P1"]["prior_source_matches_parser"] is False
    assert r_flip["first_prior_audit"]["P1"]["packet_prior_items_checked"] == 53
    assert r_flip["first_prior_audit"]["P2"]["packet_prior_items_checked"] == 50

    r_wrong = next(r for r in rescored if r["family_id"] == fam1["id"] and not r["paraphrased"])
    assert r_wrong["parser_first_both_correct"] is False
    assert r_wrong["first_both_correct"] is False
    assert r_wrong["first_prior_policy_verified"] is True
    assert r_wrong["first_prior_source_inconsistent"] is False
    assert r_wrong["first_prior_source_mismatch"] is False

    # Corrupting a single non-unmodified follow-up item (e.g. random swap) in the public packet
    # MUST be caught by the all-107 prior verification.
    bad_pkt = copy.deepcopy(pkt)
    for it in bad_pkt["items"]:
        m = key[it["blind_id"]]
        if (m["family_id"] == fam0["id"] and m["paraphrased"]
                and m["turn_type"] == "crossed_cell" and m["condition"] == "random_swap_within_premise_r0"
                and m["premise"] == "P1"):
            it["prior_answer"] = "TAMPERED PRIOR"
            break
    bad_pkt_path = in_dir / "bad_packet.json"
    AR.atomic_write_json(bad_pkt_path, bad_pkt)
    bad_summary = AP.ingest_blind_grades(
        in_jsonl, key_path, grades_path, out_dir / "interventions_base_splitA_bad.jsonl",
        packet_path=bad_pkt_path,
    )
    assert bad_summary["packet_prior_verification"]["n_prior_failures"] == 1
    assert bad_summary["policy_audit"]["actual_unmodified"]["n_inconsistencies"] == 1
    assert len(bad_summary["first_prior_source_inconsistencies"]) == 1
    bad_rescored = AR.read_jsonl(out_dir / "interventions_base_splitA_bad.jsonl")
    r_bad = next(r for r in bad_rescored if r["family_id"] == fam0["id"] and r["paraphrased"])
    assert r_bad["first_prior_audit"]["P1"]["packet_prior_verified"] is False
    assert r_bad["first_prior_source_inconsistent"] is True
