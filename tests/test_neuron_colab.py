"""Concise CPU-only unit tests for scripts/neuron_colab.py.

Clean-checkout safe: requires no local runs/ artifacts, no model downloads, no GPU/MPS, no network.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from scripts import neuron_colab as nc


def test_normalize_stages_canonical_and_preserve_order():
    assert nc.normalize_stages(None) == list(nc.DEFAULT_STAGES)
    assert "aq_rerun_all" not in nc.DEFAULT_STAGES
    assert nc.normalize_stages(["all"]) == list(nc.STAGE_ORDER)
    assert nc.normalize_stages(["au_reflect", "as_confirm"]) == ["as_confirm", "au_reflect"]
    assert nc.normalize_stages(["au_reflect", "as_confirm"], preserve_order=True) == ["au_reflect", "as_confirm"]
    with pytest.raises(ValueError, match="Unknown stage"):
        nc.normalize_stages(["not_a_stage"])


def test_allowlist_and_forbidden_path_guardrails():
    # AQ stages must include aq_open_review and neuron_grade in allowlist
    aq_allow = nc.collect_allowlist(["aq_supplement", "aq_rerun_all"])
    assert "scripts/aq_open_review.py" in aq_allow["code"]
    assert "scripts/neuron_grade.py" in aq_allow["code"]
    assert "runs/aq/base/free_gen_eval.jsonl" in aq_allow["data_and_frozen"]

    # Every allowlisted code/data entry across all stages must pass guardrails
    full_allow = nc.collect_allowlist(list(nc.STAGE_ORDER))
    for rel in full_allow["code"] + full_allow["data_and_frozen"]:
        assert nc.is_forbidden_zip_path(rel) is None, f"Forbidden path in allowlist: {rel}"
    for adapter in full_allow["excluded_adapters_required"]:
        assert adapter not in full_allow["data_and_frozen"]
        assert nc.is_forbidden_zip_path(adapter) is not None

    # Explicit denylist spot-checks
    for bad in (
        "runs/reflection_training/splitA/reflect_arg_s0.pt",
        "runs/distill/down8-r1.pt",
        "runs/more_teacher/mlp-r8_claude384.pt",
        "runs/as_timing/confirm_gen.jsonl",
        "runs/ar/main/interventions_base_splitA.jsonl",
        ".env",
        "Qwen/Qwen3.5-4B/model.safetensors",
        ".git/config",
    ):
        assert nc.is_forbidden_zip_path(bad) is not None


def test_build_prep_zip_excludes_adapters_and_raw_gens(tmp_path: Path):
    stages = ["as_confirm", "aq_supplement", "ar_main"]
    allow = nc.collect_allowlist(stages)
    for rel in allow["code"] + allow["data_and_frozen"]:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"stub:{rel}\n")

    for decoy in (
        "runs/reflection_training/splitA/reflect_arg_s0.pt",
        "runs/as_timing/confirm_gen.jsonl",
        "runs/ar/main/interventions_base_splitA.jsonl",
        ".env",
    ):
        dp = tmp_path / decoy
        dp.parent.mkdir(parents=True, exist_ok=True)
        dp.write_text("DO_NOT_ZIP")

    out_zip = tmp_path / "out/prep.zip"
    manifest = nc.build_prep_zip(tmp_path, out_zip, stages)
    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
        assert "colab_bundle_manifest.json" in names
        assert "scripts/aq_open_review.py" in names
        assert "scripts/neuron_grade.py" in names
        assert "runs/aq/base/free_gen_eval.jsonl" in names
        assert "runs/ar/main/discovery_reflect_arg_s0_splitA.json" in names
        assert "runs/reflection_training/splitA/reflect_arg_s0.pt" not in names
        assert "runs/as_timing/confirm_gen.jsonl" not in names
        assert "runs/ar/main/interventions_base_splitA.jsonl" not in names
        assert ".env" not in names
        embedded = json.loads(zf.read("colab_bundle_manifest.json"))
        assert "runs/reflection_training/splitA/reflect_arg_s0.pt" in embedded["excluded_adapters_required"]
    assert manifest["file_count"] == len(allow["code"]) + len(allow["data_and_frozen"])


def test_preflight_validates_adapters_and_as_frozen_config(tmp_path: Path):
    stages = ["as_confirm", "ar_main"]
    allow = nc.collect_allowlist(stages)
    for rel in allow["code"] + allow["data_and_frozen"]:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if rel == "runs/as_timing/frozen_config.json":
            p.write_text(json.dumps({"selection": {"ranking": "omp"}, "n_perm_draws": 10}))
        else:
            p.write_text("{}")

    rep_fail = nc.run_preflight(tmp_path, stages, require_cuda=False, state_dir=tmp_path / "state")
    assert rep_fail["passed"] is False
    assert "runs/reflection_training/splitA/reflect_arg_s0.pt" in rep_fail["missing_adapters"]
    assert rep_fail["stage_checks"]["as_confirm_frozen_config"]["ok"] is True
    assert "omp_selected_continuous" in rep_fail["stage_checks"]["as_confirm_frozen_config"]["detail"]
    assert "n_perm_draws=10" in rep_fail["stage_checks"]["as_confirm_frozen_config"]["detail"]

    a0 = tmp_path / "runs/reflection_training/splitA/reflect_arg_s0.pt"
    a0.parent.mkdir(parents=True, exist_ok=True)
    a0.write_bytes(b"stub")
    mcfg = tmp_path / "Qwen/Qwen3.5-4B/config.json"
    mcfg.parent.mkdir(parents=True, exist_ok=True)
    mcfg.write_text("{}")

    rep_ok = nc.run_preflight(tmp_path, stages, require_cuda=False, state_dir=tmp_path / "state")
    assert rep_ok["passed"] is True
    assert (tmp_path / "state/preflight.json").exists()


def test_build_stage_commands_explicit_flags_unique_aq_paths_and_smoke_isolation(tmp_path: Path):
    # Seed frozen_config with n_perm_draws=10 to verify full AS uses all perm draws
    as_frozen = tmp_path / "runs/as_timing/frozen_config.json"
    as_frozen.parent.mkdir(parents=True, exist_ok=True)
    as_frozen.write_text(json.dumps({"selection": {"ranking": "omp"}, "n_perm_draws": 10}))

    cfg = nc.RunnerConfig(repo_root=tmp_path, smoke=False)
    smoke_cfg = nc.RunnerConfig(repo_root=tmp_path, smoke=True)

    # 1. AS confirm full uses all perm draws (10); smoke uses 1 and _smoke out dir
    as_cmd = nc.build_stage_commands("as_confirm", cfg)[0]
    assert as_cmd[as_cmd.index("--n-perm-draws") + 1] == "10"
    assert not as_cmd[as_cmd.index("--out-dir") + 1].endswith("_smoke")
    as_smoke = nc.build_stage_commands("as_confirm", smoke_cfg)[0]
    assert as_smoke[as_smoke.index("--n-perm-draws") + 1] == "1"
    assert as_smoke[as_smoke.index("--out-dir") + 1].endswith("_smoke")

    # 2. AQ supplement vs rerun_all reuse scripts.aq_open_review with unique paths
    sup_cmds = nc.build_stage_commands("aq_supplement", cfg)
    assert len(sup_cmds) == 2
    assert sup_cmds[0][2:4] == ["scripts.aq_open_review", "supplement"]
    assert sup_cmds[1][2:4] == ["scripts.aq_open_review", "export"]

    rerun_cmds = nc.build_stage_commands("aq_rerun_all", cfg)
    assert len(rerun_cmds) == 3
    assert rerun_cmds[0][2] == "scripts.exp_aq_memory"
    assert rerun_cmds[1][2:4] == ["scripts.aq_open_review", "supplement"]
    assert rerun_cmds[2][2:4] == ["scripts.aq_open_review", "export"]

    assert sup_cmds[0][sup_cmds[0].index("--base-jsonl") + 1] != rerun_cmds[1][rerun_cmds[1].index("--base-jsonl") + 1]
    assert sup_cmds[0][sup_cmds[0].index("--supplement-jsonl") + 1] != rerun_cmds[1][rerun_cmds[1].index("--supplement-jsonl") + 1]
    assert sup_cmds[1][sup_cmds[1].index("--audit-dir") + 1] != rerun_cmds[2][rerun_cmds[2].index("--audit-dir") + 1]

    # Smoke AQ paths are isolated from real paths
    sup_smoke = nc.build_stage_commands("aq_supplement", smoke_cfg)
    assert sup_smoke[0][sup_smoke[0].index("--supplement-jsonl") + 1].endswith("_smoke/free_gen_eval_supplement.jsonl")
    assert sup_smoke[1][sup_smoke[1].index("--audit-dir") + 1].endswith("_smoke")

    # 3. AR main keeps separate out dir and passes frozen A0 discovery path
    ar_cmd = nc.build_stage_commands("ar_main", cfg)[0]
    assert ar_cmd[ar_cmd.index("--out") + 1] == nc.DEFAULT_AR_MAIN_OUT
    assert "--include-paraphrase" in ar_cmd
    assert ar_cmd[ar_cmd.index("--mode") + 1] == "forced"
    assert str(tmp_path / nc.DEFAULT_AR_DISCOVERY) in ar_cmd

    # 4. AT screen exposes --batch-size 16 and --prose-batch-size 4
    at_cmd = nc.build_stage_commands("at_screen", cfg)[0]
    assert at_cmd[at_cmd.index("--batch-size") + 1] == "16"
    assert at_cmd[at_cmd.index("--prose-batch-size") + 1] == "4"
    assert at_cmd[at_cmd.index("--out") + 1] == nc.DEFAULT_AT_OUT
    at_smoke = nc.build_stage_commands("at_screen", smoke_cfg)[0]
    assert at_smoke[at_smoke.index("--out") + 1].endswith("_smoke")

    # 5. AU primary smoke pins --ks 16 and uses _smoke dir
    au_smoke = nc.build_stage_commands("au_primary_eval", smoke_cfg)[0]
    assert au_smoke[au_smoke.index("--ks") + 1] == "16"
    assert au_smoke[au_smoke.index("--out") + 1].endswith("_smoke")


def test_run_stages_resumable_and_dry_run(tmp_path: Path):
    for rel in (
        "runs/as_timing/frozen_config.json",
        "runs/as_timing/thresholds_l8.pt",
        "runs/ar/main/discovery_reflect_arg_s0_splitA.json",
    ):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('{"selection":{"ranking":"omp"},"n_perm_draws":10}')

    dry_state = nc.run_stages(["as_confirm", "ar_main"], nc.RunnerConfig(repo_root=tmp_path, dry_run=True))
    assert dry_state["stages"]["as_confirm"]["status"] == "dry_run"

    executed: list[str] = []

    def flaky_exec(cmd: list[str], cwd: Path, log_path: Path) -> int:
        mod = cmd[2]
        executed.append(mod)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(f"ran {mod}\n")
        return 1 if mod == "scripts.exp_ar_evidence" and executed.count(mod) == 1 else 0

    cfg = nc.RunnerConfig(repo_root=tmp_path)
    with pytest.raises(RuntimeError, match="exit code 1"):
        nc.run_stages(["as_confirm", "ar_main"], cfg, executor=flaky_exec)

    state_after_fail = json.loads((tmp_path / nc.DEFAULT_STATE_DIR / "run_state.json").read_text())
    assert state_after_fail["stages"]["as_confirm"]["status"] == "completed"
    assert state_after_fail["stages"]["ar_main"]["status"] == "failed"

    state_resumed = nc.run_stages(["as_confirm", "ar_main"], cfg, executor=flaky_exec)
    assert state_resumed["stages"]["ar_main"]["status"] == "completed"
    assert executed == ["scripts.exp_as_timing", "scripts.exp_ar_evidence", "scripts.exp_ar_evidence"]


def test_pack_compact_outputs_excludes_pt_and_smoke(tmp_path: Path):
    cfg = nc.RunnerConfig(repo_root=tmp_path, smoke=False)
    for rel, body in (
        ("runs/as_timing_cuda/confirm_gen.jsonl", '{"name":"baseline"}\n'),
        ("runs/as_timing_cuda/thresholds_l8.pt", "big_tensor"),
        ("runs/as_timing_cuda_smoke/confirm_gen.jsonl", '{"name":"smoke"}\n'),
        ("runs/neuron-audit/AQ_colab_supplement/eval_packet.json", "[]"),
        ("runs/neuron-audit/AQ_colab_supplement_smoke/eval_packet.json", "[]"),
        ("runs/colab_runner/logs/as_confirm.log", "ok\n"),
    ):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(body)

    out_zip = tmp_path / "compact.zip"
    nc.pack_compact_outputs(cfg, out_zip, include_pt=False)
    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
        assert "runs/as_timing_cuda/confirm_gen.jsonl" in names
        assert "runs/neuron-audit/AQ_colab_supplement/eval_packet.json" in names
        assert "runs/colab_runner/logs/as_confirm.log" in names
        assert "runs/as_timing_cuda/thresholds_l8.pt" not in names
        assert "runs/as_timing_cuda_smoke/confirm_gen.jsonl" not in names
        assert "runs/neuron-audit/AQ_colab_supplement_smoke/eval_packet.json" not in names
