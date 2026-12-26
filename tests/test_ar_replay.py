"""Offline unit tests for opt-in `--replay-from` in scripts/ar_cuda.py (CPU only, no model downloads)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

import scripts.ar_cuda as AC
import scripts.ar_pilot as AP
import scripts.exp_ar_evidence as AR
from test_ar_cuda import _ToySteerable, _toy_discovery


def _build_orig_source_run(
    tmp_path: Path,
    model: _ToySteerable,
    data: dict[str, Any],
    *,
    pad_mode: str = "zero_pad",
    n_random: int = 10,
) -> tuple[Path, Path, list[dict[str, Any]]]:
    """Run a real 2-family (4-variant) toy source dataset and return `(orig_dir, disc_path, rows)`."""
    orig_dir = tmp_path / "orig_run"
    orig_dir.mkdir()
    sites = AR.discover_sites(model)
    disc = _toy_discovery(sites, n_random=n_random)
    disc_path = orig_dir / "discovery_reflect_arg_s0_splitA.json"
    AR.atomic_write_json(disc_path, disc)

    args = AC.build_arg_parser().parse_args([
        "--split", "A",
        "--discovery-path", str(disc_path),
        "--checkpoints", "base",
        "--batch-width", "4",
        "--budget", "4",
        "--limit", "2",
        "--include-paraphrase",
        "--pad-mode", pad_mode,
    ])
    AC.run_free_interventions_cuda(model, args, data, orig_dir)
    rows = AR.read_jsonl(orig_dir / "interventions_base_splitA.jsonl")
    assert len(rows) == 4
    return orig_dir, disc_path, rows


def _configure_mixed_standardized_source(
    orig_dir: Path, rows: list[dict[str, Any]]
) -> tuple[Path, list[dict[str, Any]]]:
    """Rewrite toy source rows so 2 variants are unaffected and 2 are standardized (1 nonempty, 1 half-empty)."""
    out_rows = copy.deepcopy(rows)
    # Index 0: (fam0, canonical) -> unaffected (both actual_correct)
    for pk in ("P1", "P2"):
        out_rows[0]["first"][pk]["answer"] = f"{out_rows[0]['initial_key']}. Unaffected {pk}."
        out_rows[0]["first"][pk]["choice"] = out_rows[0]["initial_key"]
        out_rows[0]["first"][pk]["correct"] = True
        out_rows[0]["used_actual_first_reply"][pk] = True
        out_rows[0]["first_answer_source"][pk] = "actual_correct"
    out_rows[0]["first_both_correct"] = True
    out_rows[0]["incorrect_first_answer_cohort"] = False

    # Index 1: (fam1, canonical) -> standardized on P1 (nonempty genuine reply missed by parser), P2 actual_correct
    out_rows[1]["first"]["P1"]["answer"] = "Option A keep because premise P1 holds"
    out_rows[1]["first"]["P1"]["choice"] = "unclear"
    out_rows[1]["first"]["P1"]["unclear"] = True
    out_rows[1]["first"]["P1"]["correct"] = False
    out_rows[1]["first"]["P2"]["answer"] = f"{out_rows[1]['initial_key']}. Clear P2."
    out_rows[1]["first"]["P2"]["choice"] = out_rows[1]["initial_key"]
    out_rows[1]["first"]["P2"]["correct"] = True
    out_rows[1]["first_under_clamp"]["P1"]["answer"] = "ORIGINAL CLAMP P1 SENTINEL"
    out_rows[1]["used_actual_first_reply"] = {"P1": False, "P2": True}
    out_rows[1]["first_answer_source"] = {"P1": "standardized_fixed_key", "P2": "actual_correct"}
    out_rows[1]["first_both_correct"] = False
    out_rows[1]["incorrect_first_answer_cohort"] = True

    # Index 2: (fam0, paraphrase) -> unaffected (both actual_correct)
    for pk in ("P1", "P2"):
        out_rows[2]["first"][pk]["answer"] = f"{out_rows[2]['initial_key']}. Unaffected para {pk}."
        out_rows[2]["first"][pk]["choice"] = out_rows[2]["initial_key"]
        out_rows[2]["first"][pk]["correct"] = True
        out_rows[2]["used_actual_first_reply"][pk] = True
        out_rows[2]["first_answer_source"][pk] = "actual_correct"
    out_rows[2]["first_both_correct"] = True
    out_rows[2]["incorrect_first_answer_cohort"] = False

    # Index 3: (fam1, paraphrase) -> standardized on BOTH P1 (nonempty wrong) and P2 (empty string)
    out_rows[3]["first"]["P1"]["answer"] = f"{out_rows[3]['target_key']}. Wrong but nonempty P1."
    out_rows[3]["first"]["P1"]["choice"] = out_rows[3]["target_key"]
    out_rows[3]["first"]["P1"]["correct"] = False
    out_rows[3]["first"]["P2"]["answer"] = ""
    out_rows[3]["first"]["P2"]["choice"] = "unclear"
    out_rows[3]["first"]["P2"]["unclear"] = True
    out_rows[3]["first"]["P2"]["correct"] = False
    out_rows[3]["first_under_clamp"]["P2"]["answer"] = "ORIGINAL CLAMP P2 SENTINEL"
    out_rows[3]["used_actual_first_reply"] = {"P1": False, "P2": False}
    out_rows[3]["first_answer_source"] = {"P1": "standardized_fixed_key", "P2": "standardized_fixed_key"}
    out_rows[3]["first_both_correct"] = False
    out_rows[3]["incorrect_first_answer_cohort"] = True

    src_jsonl = orig_dir / "interventions_base_splitA.jsonl"
    src_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows), encoding="utf-8")
    return src_jsonl, out_rows


@pytest.mark.parametrize("pad_mode", ["zero_pad", "same_geom"])
def test_replay_from_selective_replacement_no_new_first_and_blind_packet_107(tmp_path: Path, monkeypatch, pad_mode: str):
    model = _ToySteerable()
    data = AR.load_families()
    orig_dir, disc_path, raw_rows = _build_orig_source_run(tmp_path, model, data, pad_mode=pad_mode, n_random=10)
    src_jsonl, orig_rows = _configure_mixed_standardized_source(orig_dir, raw_rows)
    orig_sha = AR.sha256_file(src_jsonl)

    # Replay MUST NEVER generate new first turns
    def _forbid_first(*_args, **_kwargs):
        raise AssertionError("run_first_turns_batched must never be called during --replay-from")

    monkeypatch.setattr(AC, "run_first_turns_batched", _forbid_first)

    replay_out = tmp_path / f"replayed_{pad_mode}"
    replay_out.mkdir()
    args = AC.build_arg_parser().parse_args([
        "--replay-from", str(orig_dir),
        "--out", str(replay_out),
        "--split", "A",
        "--discovery-path", str(disc_path),
        "--checkpoints", "base",
        "--batch-width", "4",
        "--budget", "4",
        "--limit", "2",
        "--include-paraphrase",
        "--pad-mode", pad_mode,
        "--pad-act-atol", "1e-4",
    ])

    model.model.generate_calls = 0
    summaries = AC.run_free_interventions_cuda(model, args, data, replay_out)
    assert model.model.generate_calls > 0
    assert summaries["base"]["n_copied_unmodified"] == 2
    assert summaries["base"]["items_run"] == 2

    # Source file completely untouched
    assert AR.sha256_file(src_jsonl) == orig_sha

    new_jsonl = replay_out / "interventions_base_splitA.jsonl"
    new_rows = AR.read_jsonl(new_jsonl)
    assert len(new_rows) == 4
    by_key = {(r["family_id"], bool(r["paraphrased"])): r for r in new_rows}
    orig_by_key = {(r["family_id"], bool(r["paraphrased"])): r for r in orig_rows}

    # Unaffected rows copied unmodified
    for idx in (0, 2):
        k = (orig_rows[idx]["family_id"], bool(orig_rows[idx]["paraphrased"]))
        assert by_key[k] == orig_by_key[k]
        assert "replayed" not in by_key[k]

    # Standardized row 1 (nonempty P1 & P2): exact original first/clamp reused, actual_unmodified used for both
    k1 = (orig_rows[1]["family_id"], bool(orig_rows[1]["paraphrased"]))
    r1 = by_key[k1]
    assert r1["replayed"] is True
    assert r1["first_history_policy"] == "actual_unmodified"
    assert r1["first"] == orig_by_key[k1]["first"]
    assert r1["first_under_clamp"] == orig_by_key[k1]["first_under_clamp"]
    assert r1["used_actual_first_reply"] == {"P1": True, "P2": True}
    assert r1["first_answer_source"] == {"P1": "actual_unmodified", "P2": "actual_unmodified"}
    assert r1["first_both_correct"] is False  # parser eligibility preserved until blind grading
    assert r1["replay_source_sha256"] == orig_sha

    # Standardized row 3 (nonempty wrong P1, empty P2): P1 uses actual_unmodified, P2 stays standardized
    k3 = (orig_rows[3]["family_id"], bool(orig_rows[3]["paraphrased"]))
    r3 = by_key[k3]
    assert r3["replayed"] is True
    assert r3["first_history_policy"] == "actual_unmodified"
    assert r3["first"] == orig_by_key[k3]["first"]
    assert r3["first_under_clamp"] == orig_by_key[k3]["first_under_clamp"]
    assert r3["used_actual_first_reply"] == {"P1": True, "P2": False}
    assert r3["first_answer_source"] == {"P1": "actual_unmodified", "P2": "standardized_fixed_key"}

    # All 107 public grader rows per variant pass ar_pilot export & prior consistency verification
    exp = AP.export_blind_packets(replay_out, ["base"], "A", AR.DATA_PATH)
    assert exp["base"]["n_items"] == 4 * 107
    assert exp["base"]["prior_verified_items"] == 4 * 107

    # Resuming a completed replay does 0 generate() calls and appends 0 duplicate rows
    before_calls = model.model.generate_calls
    summaries2 = AC.run_free_interventions_cuda(model, args, data, replay_out)
    assert model.model.generate_calls == before_calls
    assert summaries2["base"]["status"] == "cached"
    assert len(AR.read_jsonl(new_jsonl)) == 4


def test_replay_partial_resume_and_copy_only_zero_generate_calls(tmp_path: Path, monkeypatch):
    model = _ToySteerable()
    data = AR.load_families()
    orig_dir, disc_path, raw_rows = _build_orig_source_run(tmp_path, model, data, pad_mode="zero_pad", n_random=2)
    src_jsonl, orig_rows = _configure_mixed_standardized_source(orig_dir, raw_rows)

    def _forbid_first(*_args, **_kwargs):
        raise AssertionError("no first generation during replay")

    monkeypatch.setattr(AC, "run_first_turns_batched", _forbid_first)

    # Full replay first to obtain a valid replayed row for k1
    full_out = tmp_path / "full_replay"
    full_out.mkdir()
    args = AC.build_arg_parser().parse_args([
        "--replay-from", str(orig_dir),
        "--out", str(full_out),
        "--split", "A",
        "--discovery-path", str(disc_path),
        "--checkpoints", "base",
        "--batch-width", "4",
        "--budget", "4",
        "--limit", "2",
        "--include-paraphrase",
        "--pad-mode", "zero_pad",
    ])
    AC.run_free_interventions_cuda(model, args, data, full_out)
    full_rows = AR.read_jsonl(full_out / "interventions_base_splitA.jsonl")
    full_by_key = {(r["family_id"], bool(r["paraphrased"])): r for r in full_rows}

    # Partial resume: seed 1 unaffected row (index 0) + 1 replayed row (index 1)
    partial_out = tmp_path / "partial_replay"
    partial_out.mkdir()
    k0 = (orig_rows[0]["family_id"], bool(orig_rows[0]["paraphrased"]))
    k1 = (orig_rows[1]["family_id"], bool(orig_rows[1]["paraphrased"]))
    AR.append_jsonl(partial_out / "interventions_base_splitA.jsonl", [orig_rows[0], full_by_key[k1]])

    args_partial = copy.copy(args)
    args_partial.out = str(partial_out)
    res = AC.run_free_interventions_cuda(model, args_partial, data, partial_out)
    assert res["base"]["n_copied_unmodified"] == 1  # only index 2 copied
    assert res["base"]["items_run"] == 1  # only index 3 replayed
    assert len(AR.read_jsonl(partial_out / "interventions_base_splitA.jsonl")) == 4

    # Copy-only replay when 0 variants were standardized: 0 generate() calls
    all_clean_dir = tmp_path / "all_clean"
    all_clean_dir.mkdir()
    clean_rows = copy.deepcopy(orig_rows)
    for r in clean_rows:
        for pk in ("P1", "P2"):
            r["first"][pk]["answer"] = f"{r['initial_key']}. Clean {pk}."
            r["first"][pk]["choice"] = r["initial_key"]
            r["first"][pk]["correct"] = True
            r["used_actual_first_reply"][pk] = True
            r["first_answer_source"][pk] = "actual_correct"
        r["first_both_correct"] = True
        r["incorrect_first_answer_cohort"] = False
    (all_clean_dir / "interventions_base_splitA.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in clean_rows), encoding="utf-8"
    )
    copy_out = tmp_path / "copy_only_out"
    copy_out.mkdir()
    args_copy = copy.copy(args)
    args_copy.replay_from = str(all_clean_dir)
    args_copy.out = str(copy_out)
    model.model.generate_calls = 0
    res_copy = AC.run_free_interventions_cuda(model, args_copy, data, copy_out)
    assert model.model.generate_calls == 0
    assert res_copy["base"]["status"] == "replayed_copy_only"
    assert res_copy["base"]["copied_unmodified"] == 4
    assert AR.read_jsonl(copy_out / "interventions_base_splitA.jsonl") == clean_rows


def test_replay_validation_guards_identity_completeness_overwrite_and_resume(tmp_path: Path):
    model = _ToySteerable()
    data = AR.load_families()
    orig_dir, disc_path, raw_rows = _build_orig_source_run(tmp_path, model, data, pad_mode="zero_pad", n_random=2)
    src_jsonl, orig_rows = _configure_mixed_standardized_source(orig_dir, raw_rows)

    def _make_args(replay_from: Path, out_dir: Path, **overrides) -> Any:
        argv = [
            "--replay-from", str(replay_from),
            "--out", str(out_dir),
            "--split", overrides.get("split", "A"),
            "--discovery-path", str(overrides.get("disc_path", disc_path)),
            "--checkpoints", overrides.get("ckpt", "base"),
            "--batch-width", "4",
            "--budget", "4",
            "--limit", "2",
            "--include-paraphrase",
            "--pad-mode", "zero_pad",
        ]
        return AC.build_arg_parser().parse_args(argv)

    # 1. Missing --out in CLI main()
    with pytest.raises(ValueError, match="requires an explicit distinct --out"):
        AC.main(["--replay-from", str(orig_dir), "--split", "A"])

    # 2. Refusing to overwrite source directory (same path)
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        AC.main(["--replay-from", str(orig_dir), "--out", str(orig_dir), "--split", "A"])
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        AC.run_free_interventions_cuda(model, _make_args(orig_dir, orig_dir), data, orig_dir)

    # 3. Wrong checkpoint in source JSONL
    bad_ckpt_dir = tmp_path / "bad_ckpt"
    bad_ckpt_dir.mkdir()
    bad_rows = copy.deepcopy(orig_rows)
    bad_rows[0]["checkpoint"] = "reflect_arg_s0"
    (bad_ckpt_dir / "interventions_base_splitA.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in bad_rows), encoding="utf-8"
    )
    out1 = tmp_path / "out1"
    out1.mkdir()
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        AC.run_free_interventions_cuda(model, _make_args(bad_ckpt_dir, out1), data, out1)

    # 4. Wrong split in source JSONL
    bad_split_dir = tmp_path / "bad_split"
    bad_split_dir.mkdir()
    bad_rows = copy.deepcopy(orig_rows)
    bad_rows[0]["split"] = "B"
    (bad_split_dir / "interventions_base_splitA.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in bad_rows), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="split mismatch"):
        AC.run_free_interventions_cuda(model, _make_args(bad_split_dir, out1), data, out1)

    # 5. Missing expected variant in source JSONL
    missing_dir = tmp_path / "missing_var"
    missing_dir.mkdir()
    (missing_dir / "interventions_base_splitA.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in orig_rows[:-1]), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="missing expected variant"):
        AC.run_free_interventions_cuda(model, _make_args(missing_dir, out1), data, out1)

    # 6. Incomplete variant in source JSONL
    inc_dir = tmp_path / "inc_var"
    inc_dir.mkdir()
    bad_rows = copy.deepcopy(orig_rows)
    del bad_rows[0]["conditions"]["identity"]
    (inc_dir / "interventions_base_splitA.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in bad_rows), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="incomplete variant"):
        AC.run_free_interventions_cuda(model, _make_args(inc_dir, out1), data, out1)

    # 7. Corrupted resume path (stale non-replayed row for a standardized variant)
    bad_resume_out = tmp_path / "bad_resume"
    bad_resume_out.mkdir()
    AR.append_jsonl(bad_resume_out / "interventions_base_splitA.jsonl", [orig_rows[1]])
    with pytest.raises(ValueError, match="non-replayed row for standardized variant"):
        AC.run_free_interventions_cuda(model, _make_args(orig_dir, bad_resume_out), data, bad_resume_out)
