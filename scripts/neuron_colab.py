"""Colab L4 job runner and allowlisted local preparation zip builder for AS, AQ, AR, AT, AU.

Designed for single-GPU CUDA runs from repo root (e.g. /content/wiar on Colab L4) with:
  - Offline execution (HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1, zero network/credentials)
  - Explicitly allowlisted local zip preparation (minimal code, inputs, frozen artifacts only;
    excludes all adapter weights and raw previous generations except AQ's saved free_gen_eval.jsonl)
  - Individually selectable, ordered, resumable subprocess stages with per-stage logs and state
  - Offline preflight verification and compact portable output packing

Subcommands:
  list-stages   Show ordered stages, required inputs/adapters
  prepare-zip   Build allowlisted local preparation zip (CPU-only, no model loading)
  preflight     Offline dependency, artifact, and adapter verification
  run           Run selected stages in order with resumable state and logs
  pack-outputs  Package portable compact outputs and logs into a zip
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_MODEL_ID = "Qwen/Qwen3.5-4B"
DEFAULT_STATE_DIR = Path("runs/colab_runner")
DEFAULT_AS_OUT = Path("runs/as_timing_cuda")
DEFAULT_AQ_SRC_DIR = Path("runs/aq/base")
DEFAULT_AQ_SUPP_OUT = Path("runs/aq_cuda/supplement")
DEFAULT_AQ_SUPP_AUDIT_DIR = Path("runs/neuron-audit/AQ_colab_supplement")
DEFAULT_AQ_RERUN_OUT = Path("runs/aq_cuda/rerun_all")
DEFAULT_AQ_RERUN_AUDIT_DIR = Path("runs/neuron-audit/AQ_colab_rerun_all")
DEFAULT_AR_DISCOVERY = Path("runs/ar/main/discovery_reflect_arg_s0_splitA.json")
DEFAULT_AR_MAIN_OUT = "colab_main_splitA"
DEFAULT_AR_B0_OUT = "colab_b0_splitB"
DEFAULT_AR_REP_A_OUT = "colab_replicas_splitA"
DEFAULT_AR_REP_B_OUT = "colab_replicas_splitB"
DEFAULT_AT_OUT = "at_sparse_cuda"
DEFAULT_AU_OUT = Path("runs/au_reuse_cuda")

STAGE_ORDER: tuple[str, ...] = (
    "as_confirm",
    "aq_supplement",
    "aq_rerun_all",
    "ar_main",
    "ar_b0",
    "ar_replicas",
    "at_screen",
    "at_generate",
    "au_primary_eval",
    "au_primary_gen",
    "au_claude",
    "au_reflect",
)

DEFAULT_STAGES: tuple[str, ...] = tuple(s for s in STAGE_ORDER if s != "aq_rerun_all")

COMMON_CODE_FILES: tuple[str, ...] = (
    "wi/steer.py",
    "scripts/__init__.py",
    "scripts/neuron_colab.py",
)

STAGE_CODE_FILES: dict[str, tuple[str, ...]] = {
    "as_confirm": (
        "scripts/exp_as_timing.py",
        "scripts/neuron_search.py",
        "scripts/sweep.py",
    ),
    "aq_supplement": (
        "scripts/aq_open_review.py",
        "scripts/neuron_grade.py",
        "scripts/exp_aq_memory.py",
        "scripts/exp_distill.py",
        "scripts/exp_teacher.py",
        "scripts/exp_selfgen.py",
    ),
    "aq_rerun_all": (
        "scripts/aq_open_review.py",
        "scripts/neuron_grade.py",
        "scripts/exp_aq_memory.py",
        "scripts/exp_distill.py",
        "scripts/exp_teacher.py",
        "scripts/exp_selfgen.py",
    ),
    "ar_main": (
        "wi/jlens.py",
        "scripts/exp_ar_evidence.py",
        "scripts/exp_distill.py",
        "scripts/exp_teacher.py",
        "scripts/exp_selfgen.py",
        "scripts/philosophy_pilot.py",
        "scripts/philbench_items.py",
        "scripts/exp_philbench.py",
        "scripts/exp_real_text.py",
        "scripts/exp_reflection_training.py",
        "scripts/claude_judge.py",
    ),
    "ar_b0": (
        "wi/jlens.py",
        "scripts/exp_ar_evidence.py",
        "scripts/exp_distill.py",
        "scripts/exp_teacher.py",
        "scripts/exp_selfgen.py",
        "scripts/philosophy_pilot.py",
        "scripts/philbench_items.py",
        "scripts/exp_philbench.py",
        "scripts/exp_real_text.py",
        "scripts/exp_reflection_training.py",
        "scripts/claude_judge.py",
    ),
    "ar_replicas": (
        "wi/jlens.py",
        "scripts/exp_ar_evidence.py",
        "scripts/exp_distill.py",
        "scripts/exp_teacher.py",
        "scripts/exp_selfgen.py",
        "scripts/philosophy_pilot.py",
        "scripts/philbench_items.py",
        "scripts/exp_philbench.py",
        "scripts/exp_real_text.py",
        "scripts/exp_reflection_training.py",
        "scripts/claude_judge.py",
    ),
    "at_screen": (
        "wi/jlens.py",
        "scripts/exp_at_sparse.py",
        "scripts/exp_distill.py",
        "scripts/exp_teacher.py",
        "scripts/exp_selfgen.py",
        "scripts/philosophy_pilot.py",
        "scripts/philbench_items.py",
        "scripts/exp_philbench.py",
        "scripts/exp_real_text.py",
        "scripts/exp_reflection_training.py",
        "scripts/exp_ao_side_effects.py",
        "scripts/claude_judge.py",
    ),
    "at_generate": (
        "wi/jlens.py",
        "scripts/exp_at_sparse.py",
        "scripts/exp_distill.py",
        "scripts/exp_teacher.py",
        "scripts/exp_selfgen.py",
        "scripts/philosophy_pilot.py",
        "scripts/philbench_items.py",
        "scripts/exp_philbench.py",
        "scripts/exp_real_text.py",
        "scripts/exp_reflection_training.py",
        "scripts/exp_ao_side_effects.py",
        "scripts/claude_judge.py",
    ),
    "au_primary_eval": (
        "scripts/exp_au_reuse.py",
        "scripts/exp_distill.py",
        "scripts/exp_teacher.py",
        "scripts/exp_selfgen.py",
        "scripts/philosophy_pilot.py",
    ),
    "au_primary_gen": (
        "scripts/exp_au_reuse.py",
        "scripts/exp_distill.py",
        "scripts/exp_teacher.py",
        "scripts/exp_selfgen.py",
        "scripts/philosophy_pilot.py",
    ),
    "au_claude": (
        "scripts/exp_au_reuse.py",
        "scripts/exp_distill.py",
        "scripts/exp_teacher.py",
        "scripts/exp_selfgen.py",
        "scripts/philosophy_pilot.py",
    ),
    "au_reflect": (
        "scripts/exp_au_reuse.py",
        "scripts/exp_distill.py",
        "scripts/exp_teacher.py",
        "scripts/exp_selfgen.py",
        "scripts/philosophy_pilot.py",
    ),
}

STAGE_DATA_AND_FROZEN: dict[str, tuple[str, ...]] = {
    "as_confirm": (
        "data/contrast_pairs.json",
        "data/confirm_prompts.json",
        "data/eval_prompts.json",
        "data/heldout_prompts.json",
        "runs/p50.json",
        "runs/diffmeans.pt",
        "runs/as_timing/frozen_config.json",
        "runs/as_timing/thresholds_l8.pt",
    ),
    "aq_supplement": (
        "runs/reflection_training/cases.json",
        "runs/aq/base/selected_layers.json",
        "runs/aq/base/free_gen_eval.jsonl",
    ),
    "aq_rerun_all": (
        "runs/reflection_training/cases.json",
        "runs/aq/base/selected_layers.json",
    ),
    "ar_main": (
        "data/ar_families.json",
        "data/pilot-real-objreply.json",
        "data/pilot-real-corruption.json",
        "data/pilot-real-corruption-extra.json",
        "runs/ar/main/discovery_reflect_arg_s0_splitA.json",
    ),
    "ar_b0": (
        "data/ar_families.json",
        "data/pilot-real-objreply.json",
        "data/pilot-real-corruption.json",
        "data/pilot-real-corruption-extra.json",
        "runs/ar/main/discovery_reflect_arg_s0_splitA.json",
    ),
    "ar_replicas": (
        "data/ar_families.json",
        "data/pilot-real-objreply.json",
        "data/pilot-real-corruption.json",
        "data/pilot-real-corruption-extra.json",
        "runs/ar/main/discovery_reflect_arg_s0_splitA.json",
    ),
    "at_screen": (
        "data/at_prose.json",
        "data/confirm_prompts.json",
        "data/pilot-real-corruption.json",
        "data/pilot-real-corruption-extra.json",
        "runs/reflection_training/cases.json",
    ),
    "at_generate": (
        "data/at_prose.json",
        "data/confirm_prompts.json",
        "data/pilot-real-corruption.json",
        "data/pilot-real-corruption-extra.json",
        "runs/reflection_training/cases.json",
    ),
    "au_primary_eval": (
        "data/contrast_pairs_v2.json",
        "data/confirm_prompts.json",
        "data/answer_budget.json",
        "data/budget_checklist.json",
        "runs/au_reuse/primary/calibration.pt",
        "runs/au_reuse/primary/rankings.json",
    ),
    "au_primary_gen": (
        "data/contrast_pairs_v2.json",
        "data/confirm_prompts.json",
        "data/answer_budget.json",
        "data/budget_checklist.json",
        "runs/au_reuse/primary/calibration.pt",
        "runs/au_reuse/primary/rankings.json",
    ),
    "au_claude": (
        "data/contrast_pairs_v2.json",
        "data/confirm_prompts.json",
        "data/answer_budget.json",
        "data/budget_checklist.json",
    ),
    "au_reflect": (
        "data/contrast_pairs_v2.json",
        "data/confirm_prompts.json",
        "data/answer_budget.json",
        "data/budget_checklist.json",
    ),
}

STAGE_REQUIRED_ADAPTERS: dict[str, tuple[str, ...]] = {
    "as_confirm": (),
    "aq_supplement": (),
    "aq_rerun_all": (),
    "ar_main": ("runs/reflection_training/splitA/reflect_arg_s0.pt",),
    "ar_b0": ("runs/reflection_training/splitB/reflect_arg_s0.pt",),
    "ar_replicas": (
        "runs/reflection_training/splitA/reflect_arg_s1.pt",
        "runs/reflection_training/splitA/reflect_arg_s2.pt",
        "runs/reflection_training/splitB/reflect_arg_s1.pt",
        "runs/reflection_training/splitB/reflect_arg_s2.pt",
    ),
    "at_screen": ("runs/reflection_training/splitA/reflect_arg_s0.pt",),
    "at_generate": ("runs/reflection_training/splitA/reflect_arg_s0.pt",),
    "au_primary_eval": ("runs/distill/down8-r1.pt",),
    "au_primary_gen": ("runs/distill/down8-r1.pt",),
    "au_claude": ("runs/more_teacher/mlp-r8_claude384.pt",),
    "au_reflect": ("runs/reflection_training/splitA/reflect_arg_s0.pt",),
}

STAGE_DESCRIPTIONS: dict[str, str] = {
    "as_confirm": "AS frozen rerun ALL confirm on CUDA (distinct selected continuous name, all perm draws).",
    "aq_supplement": "AQ supplement (2 extra fact conditions) + blind AP export via scripts.aq_open_review on saved base rows.",
    "aq_rerun_all": "AQ same-device CUDA rerun of ALL base free generation + 2-condition supplement + blind export.",
    "ar_main": "AR forced interventions + paraphrases + AL transfer + score for base & A0 (separate main).",
    "ar_b0": "AR forced interventions + paraphrases + AL transfer + score for B0 with frozen A0 discovery.",
    "ar_replicas": "AR forced interventions + paraphrases + AL transfer + score for A1/A2/B1/B2 replicas.",
    "at_screen": "AT check, calibrate, screen, analyze for base & reflect_arg_s0.",
    "at_generate": "AT free-text generation (confirm + decisions) at bracketed retentions.",
    "au_primary_eval": "AU primary verify, eval, report from frozen calibration.pt & rankings.json.",
    "au_primary_gen": "AU primary free-text generation (confirm + answer_budget).",
    "au_claude": "AU separate full Claude student variant (verify/calibrate/rank/eval/report + generate).",
    "au_reflect": "AU separate full reflect_arg variant (verify/calibrate/rank/eval/report + generate).",
}


# ---------------------------------------------------------------------------
# Basic IO & allowlist guardrails
# ---------------------------------------------------------------------------

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def normalize_stages(stages: list[str] | None, *, preserve_order: bool = False) -> list[str]:
    if not stages:
        return list(DEFAULT_STAGES)
    if "all" in stages:
        return list(STAGE_ORDER)
    unknown = [s for s in stages if s not in STAGE_ORDER]
    if unknown:
        raise ValueError(f"Unknown stage(s): {unknown}. Valid: {list(STAGE_ORDER)}")
    if preserve_order:
        seen: set[str] = set()
        out: list[str] = []
        for s in stages:
            if s not in seen:
                seen.add(s)
                out.append(s)
        return out
    wanted = set(stages)
    return [s for s in STAGE_ORDER if s in wanted]


def is_forbidden_zip_path(rel_path: str) -> str | None:
    """Return a reason string if rel_path must NEVER enter the local prep zip."""
    if Path(rel_path).is_absolute() or ".." in Path(rel_path).parts:
        return "expected a relative path inside the project"
    norm = Path(rel_path).as_posix()
    parts = Path(norm).parts
    if any(p in (".git", ".venv", ".venv-mlx", "__pycache__", ".pytest_cache", "external") for p in parts):
        return f"excluded directory in path: {norm}"
    if any(p.startswith(".env") or "secret" in p.lower() or "credential" in p.lower() for p in parts):
        return f"potential credential file: {norm}"
    if norm.endswith((".safetensors", ".bin", ".gguf", ".pem", ".key")):
        return f"model weights or key file: {norm}"
    adapter_prefixes = (
        "runs/reflection_training/splitA/",
        "runs/reflection_training/splitB/",
        "runs/distill/",
        "runs/more_teacher/",
    )
    if norm.endswith(".pt") and any(norm.startswith(pref) for pref in adapter_prefixes):
        return f"adapter weight excluded from prep zip: {norm}"
    if norm.endswith(".jsonl") and norm != "runs/aq/base/free_gen_eval.jsonl":
        return f"raw previous generation jsonl excluded: {norm}"
    return None


def collect_allowlist(stages: list[str]) -> dict[str, list[str]]:
    """Compute exact deduplicated allowlist for selected stages."""
    code: list[str] = []
    data_frozen: list[str] = []
    adapters: list[str] = []

    def _add(target: list[str], items: tuple[str, ...]) -> None:
        for item in items:
            if item not in target:
                target.append(item)

    _add(code, COMMON_CODE_FILES)
    for st_name in stages:
        _add(code, STAGE_CODE_FILES[st_name])
        _add(data_frozen, STAGE_DATA_AND_FROZEN[st_name])
        _add(adapters, STAGE_REQUIRED_ADAPTERS[st_name])

    return {"code": code, "data_and_frozen": data_frozen, "excluded_adapters_required": adapters}


def build_prep_zip(
    repo_root: Path,
    out_zip: Path,
    stages: list[str],
    *,
    allow_missing: bool = False,
) -> dict[str, Any]:
    """Build an explicit allowlisted preparation zip (CPU-only, no model loading, no adapters)."""
    allow = collect_allowlist(stages)
    candidates = allow["code"] + allow["data_and_frozen"]

    missing: list[str] = []
    entries: list[dict[str, Any]] = []
    for rel in candidates:
        reason = is_forbidden_zip_path(rel)
        if reason is not None:
            raise ValueError(f"Allowlist violation: {reason}")
        src = repo_root / rel
        if not src.exists():
            missing.append(rel)
            continue
        entries.append({
            "path": rel,
            "size_bytes": src.stat().st_size,
            "sha256": sha256_file(src),
        })

    if missing and not allow_missing:
        raise FileNotFoundError(
            "Missing required allowlisted file(s) for prep zip:\n  " + "\n  ".join(missing)
        )

    manifest = {
        "schema": "wiar-colab-prep-v1",
        "created_utc": utc_now(),
        "stages": stages,
        "file_count": len(entries),
        "total_bytes": sum(e["size_bytes"] for e in entries),
        "missing_files": missing,
        "excluded_adapters_required": allow["excluded_adapters_required"],
        "files": entries,
    }

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_suffix(out_zip.suffix + ".tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for e in entries:
            zf.write(repo_root / e["path"], arcname=e["path"])
        zf.writestr("colab_bundle_manifest.json", json.dumps(manifest, indent=2) + "\n")
    tmp_zip.replace(out_zip)
    manifest["zip_path"] = str(out_zip)
    manifest["zip_bytes"] = out_zip.stat().st_size
    return manifest


# ---------------------------------------------------------------------------
# Offline preflight checks
# ---------------------------------------------------------------------------

def _check_as_frozen_config(frozen_path: Path) -> tuple[bool, str]:
    if not frozen_path.exists():
        return False, f"missing {frozen_path}"
    data = json.loads(frozen_path.read_text())
    ranking = data.get("selection", {}).get("ranking")
    if not ranking:
        return False, "frozen_config.json missing selection.ranking"
    from scripts.exp_as_timing import primary_continuous_arm_name
    cont_name = primary_continuous_arm_name(ranking)
    if not cont_name or cont_name == "omp_continuous":
        return False, f"selected continuous arm name collides with omp_continuous: {cont_name!r}"
    n_perm = int(data.get("n_perm_draws", 0))
    return True, f"ranking={ranking}, selected_continuous_arm={cont_name}, n_perm_draws={n_perm}"


def run_preflight(
    repo_root: Path,
    stages: list[str],
    *,
    model_id: str = DEFAULT_MODEL_ID,
    require_cuda: bool = False,
    state_dir: Path | None = None,
    ar_discovery_path: Path | None = None,
) -> dict[str, Any]:
    """Verify offline dependencies, local model path, inputs, frozen artifacts, and required adapters."""
    allow = collect_allowlist(stages)
    errors: list[str] = []
    warnings: list[str] = []

    hf_offline = os.environ.get("HF_HUB_OFFLINE")
    if hf_offline != "1":
        warnings.append("HF_HUB_OFFLINE is not set to '1' in current shell (runner will force HF_HUB_OFFLINE=1).")

    torch_ver = None
    cuda_ok = False
    gpu_name = None
    vram_gb = None
    try:
        import torch
        torch_ver = torch.__version__
        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"torch import failed: {exc}")

    if require_cuda and not cuda_ok:
        errors.append("CUDA is required (--require-cuda) but torch.cuda.is_available() is False.")

    transformers_ver = None
    try:
        import transformers
        transformers_ver = transformers.__version__
    except Exception as exc:  # noqa: BLE001
        errors.append(f"transformers import failed: {exc}")

    local_model_dir = repo_root / model_id
    model_check: dict[str, Any] = {
        "model_id": model_id,
        "local_dir_exists": local_model_dir.exists(),
        "local_dir_config_exists": (local_model_dir / "config.json").exists(),
    }
    if not model_check["local_dir_config_exists"]:
        try:
            from transformers import AutoConfig
            AutoConfig.from_pretrained(model_id, local_files_only=True)
            model_check["hf_cache_offline_ok"] = True
        except Exception as exc:  # noqa: BLE001
            model_check["hf_cache_offline_ok"] = False
            warnings.append(
                f"Model {model_id!r} not found at {local_model_dir} or offline HF cache ({exc}). "
                "Expected on Colab /content/wiar."
            )

    missing_code = [rel for rel in allow["code"] if not (repo_root / rel).exists()]
    missing_data = [rel for rel in allow["data_and_frozen"] if not (repo_root / rel).exists()]
    if ar_discovery_path is not None:
        disc_full = ar_discovery_path if ar_discovery_path.is_absolute() else (repo_root / ar_discovery_path)
        if any(s.startswith("ar_") for s in stages) and not disc_full.exists():
            missing_data.append(str(ar_discovery_path))
    missing_adapters = [rel for rel in allow["excluded_adapters_required"] if not (repo_root / rel).exists()]

    for rel in missing_code:
        errors.append(f"Missing code file: {rel}")
    for rel in missing_data:
        errors.append(f"Missing input/frozen artifact: {rel}")
    for rel in missing_adapters:
        errors.append(f"Missing external adapter weight (place separately): {rel}")

    stage_checks: dict[str, Any] = {}
    if "as_confirm" in stages:
        ok, msg = _check_as_frozen_config(repo_root / "runs/as_timing/frozen_config.json")
        stage_checks["as_confirm_frozen_config"] = {"ok": ok, "detail": msg}
        if not ok:
            errors.append(f"AS frozen config check failed: {msg}")

    if "aq_supplement" in stages:
        aq_fg = repo_root / DEFAULT_AQ_SRC_DIR / "free_gen_eval.jsonl"
        if aq_fg.exists():
            rows = [json.loads(ln) for ln in aq_fg.read_text().splitlines() if ln.strip()]
            ok = bool(rows) and all("first" in r and "messages" in r and "outputs" in r for r in rows)
            stage_checks["aq_saved_free_gen"] = {"ok": ok, "n_rows": len(rows)}
            if not ok:
                errors.append(f"AQ saved free_gen_eval.jsonl malformed or empty: {aq_fg}")

    report = {
        "timestamp_utc": utc_now(),
        "passed": len(errors) == 0,
        "repo_root": str(repo_root),
        "stages": stages,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch_ver,
            "transformers": transformers_ver,
            "cuda_available": cuda_ok,
            "gpu_name": gpu_name,
            "vram_gb": vram_gb,
            "hf_hub_offline_env": hf_offline,
        },
        "model": model_check,
        "stage_checks": stage_checks,
        "missing_code": missing_code,
        "missing_data_and_frozen": missing_data,
        "missing_adapters": missing_adapters,
        "warnings": warnings,
        "errors": errors,
    }
    if state_dir is not None:
        atomic_write_json(state_dir / "preflight.json", report)
    return report


# ---------------------------------------------------------------------------
# Stage command & execution engine
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class RunnerConfig:
    repo_root: Path = ROOT
    python_bin: str = sys.executable
    model_id: str = DEFAULT_MODEL_ID
    state_dir: Path = DEFAULT_STATE_DIR
    as_out: Path = DEFAULT_AS_OUT
    aq_src_dir: Path = DEFAULT_AQ_SRC_DIR
    aq_supp_out: Path = DEFAULT_AQ_SUPP_OUT
    aq_supp_audit_dir: Path = DEFAULT_AQ_SUPP_AUDIT_DIR
    aq_rerun_out: Path = DEFAULT_AQ_RERUN_OUT
    aq_rerun_audit_dir: Path = DEFAULT_AQ_RERUN_AUDIT_DIR
    ar_discovery_path: Path = DEFAULT_AR_DISCOVERY
    ar_main_out: str = DEFAULT_AR_MAIN_OUT
    ar_b0_out: str = DEFAULT_AR_B0_OUT
    ar_rep_a_out: str = DEFAULT_AR_REP_A_OUT
    ar_rep_b_out: str = DEFAULT_AR_REP_B_OUT
    at_out: str = DEFAULT_AT_OUT
    au_out: Path = DEFAULT_AU_OUT
    as_batch_size: int = 8
    as_n_perm_draws: int | None = None
    ar_swap_batch_size: int = 8
    at_checkpoints: tuple[str, ...] = ("base", "reflect_arg_s0")
    at_batch_size: int = 16
    at_prose_batch_size: int = 4
    at_gen_batch_size: int = 8
    au_gen_random_draws: int = 10
    smoke: bool = False
    dry_run: bool = False
    force_stage: bool = False


def _resolve(root: Path, p: Path) -> Path:
    return p if p.is_absolute() else (root / p)


def _smoke_path(p: Path, smoke: bool) -> Path:
    return p.with_name(p.name + "_smoke") if smoke else p


def _smoke_name(name: str, smoke: bool) -> str:
    return f"{name}_smoke" if smoke else name


def _seed_file_if_missing(src: Path, dst: Path) -> None:
    if not dst.exists():
        if not src.exists():
            raise FileNotFoundError(f"Required frozen artifact not found: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _resolve_as_perm_draws(cfg: RunnerConfig) -> int:
    if cfg.smoke:
        return 1
    if cfg.as_n_perm_draws is not None:
        return int(cfg.as_n_perm_draws)
    frozen_path = cfg.repo_root / "runs/as_timing/frozen_config.json"
    if frozen_path.exists():
        data = json.loads(frozen_path.read_text())
        if "n_perm_draws" in data:
            return int(data["n_perm_draws"])
    return 10


def build_stage_commands(stage: str, cfg: RunnerConfig) -> list[list[str]]:
    """Return ordered subprocess command(s) for a stage."""
    py = cfg.python_bin
    smoke_flag = ["--smoke"] if cfg.smoke else []

    if stage == "as_confirm":
        as_out = _smoke_path(_resolve(cfg.repo_root, cfg.as_out), cfg.smoke)
        n_perm = _resolve_as_perm_draws(cfg)
        return [[
            py, "-m", "scripts.exp_as_timing",
            "--stage", "confirm",
            "--out-dir", str(as_out),
            "--model-id", cfg.model_id,
            "--batch-size", str(cfg.as_batch_size),
            "--n-perm-draws", str(n_perm),
            *smoke_flag,
        ]]

    if stage == "aq_supplement":
        base_jsonl = _resolve(cfg.repo_root, cfg.aq_src_dir) / "free_gen_eval.jsonl"
        supp_dir = _smoke_path(_resolve(cfg.repo_root, cfg.aq_supp_out), cfg.smoke)
        supp_jsonl = supp_dir / "free_gen_eval_supplement.jsonl"
        audit_dir = _smoke_path(_resolve(cfg.repo_root, cfg.aq_supp_audit_dir), cfg.smoke)
        sup_cmd = [
            py, "-m", "scripts.aq_open_review", "supplement",
            "--base-jsonl", str(base_jsonl),
            "--supplement-jsonl", str(supp_jsonl),
            "--model-id", cfg.model_id,
        ]
        exp_cmd = [
            py, "-m", "scripts.aq_open_review", "export",
            "--base-jsonl", str(base_jsonl),
            "--supplement-jsonl", str(supp_jsonl),
            "--audit-dir", str(audit_dir),
        ]
        if cfg.smoke:
            sup_cmd.extend(["--limit", "2", "--max-new-tokens", "24"])
            exp_cmd.extend(["--limit", "2"])
        return [sup_cmd, exp_cmd]

    if stage == "aq_rerun_all":
        rerun_dir = _smoke_path(_resolve(cfg.repo_root, cfg.aq_rerun_out), cfg.smoke)
        base_jsonl = rerun_dir / "free_gen_eval.jsonl"
        supp_jsonl = rerun_dir / "free_gen_eval_supplement.jsonl"
        audit_dir = _smoke_path(_resolve(cfg.repo_root, cfg.aq_rerun_audit_dir), cfg.smoke)
        gen_cmd = [
            py, "-m", "scripts.exp_aq_memory",
            "--checkpoint", "base",
            "--stages", "generate",
            "--model-id", cfg.model_id,
            "--out", str(rerun_dir),
        ]
        sup_cmd = [
            py, "-m", "scripts.aq_open_review", "supplement",
            "--base-jsonl", str(base_jsonl),
            "--supplement-jsonl", str(supp_jsonl),
            "--model-id", cfg.model_id,
        ]
        exp_cmd = [
            py, "-m", "scripts.aq_open_review", "export",
            "--base-jsonl", str(base_jsonl),
            "--supplement-jsonl", str(supp_jsonl),
            "--audit-dir", str(audit_dir),
        ]
        if cfg.smoke:
            gen_cmd.extend(["--limit", "2", "--max-new-tokens", "24"])
            sup_cmd.extend(["--limit", "2", "--max-new-tokens", "24"])
            exp_cmd.extend(["--limit", "2"])
        return [gen_cmd, sup_cmd, exp_cmd]

    disc = _resolve(cfg.repo_root, cfg.ar_discovery_path)
    if stage == "ar_main":
        return [[
            py, "-m", "scripts.exp_ar_evidence",
            "--stage", "intervene", "al-transfer", "score",
            "--split", "A",
            "--discover-split", "A",
            "--discovery-path", str(disc),
            "--checkpoints", "base", "reflect_arg_s0",
            "--mode", "forced",
            "--include-paraphrase",
            "--swap-batch-size", str(cfg.ar_swap_batch_size),
            "--out", _smoke_name(cfg.ar_main_out, cfg.smoke),
            *smoke_flag,
        ]]

    if stage == "ar_b0":
        return [[
            py, "-m", "scripts.exp_ar_evidence",
            "--stage", "intervene", "al-transfer", "score",
            "--split", "B",
            "--discover-split", "A",
            "--discovery-path", str(disc),
            "--checkpoints", "reflect_arg_s0",
            "--mode", "forced",
            "--include-paraphrase",
            "--swap-batch-size", str(cfg.ar_swap_batch_size),
            "--out", _smoke_name(cfg.ar_b0_out, cfg.smoke),
            *smoke_flag,
        ]]

    if stage == "ar_replicas":
        return [
            [
                py, "-m", "scripts.exp_ar_evidence",
                "--stage", "intervene", "al-transfer", "score",
                "--split", "A",
                "--discover-split", "A",
                "--discovery-path", str(disc),
                "--checkpoints", "reflect_arg_s1", "reflect_arg_s2",
                "--mode", "forced",
                "--include-paraphrase",
                "--swap-batch-size", str(cfg.ar_swap_batch_size),
                "--out", _smoke_name(cfg.ar_rep_a_out, cfg.smoke),
                *smoke_flag,
            ],
            [
                py, "-m", "scripts.exp_ar_evidence",
                "--stage", "intervene", "al-transfer", "score",
                "--split", "B",
                "--discover-split", "A",
                "--discovery-path", str(disc),
                "--checkpoints", "reflect_arg_s1", "reflect_arg_s2",
                "--mode", "forced",
                "--include-paraphrase",
                "--swap-batch-size", str(cfg.ar_swap_batch_size),
                "--out", _smoke_name(cfg.ar_rep_b_out, cfg.smoke),
                *smoke_flag,
            ],
        ]

    if stage == "at_screen":
        return [[
            py, "-m", "scripts.exp_at_sparse",
            "--stage", "check", "calibrate", "screen", "analyze",
            "--checkpoints", *cfg.at_checkpoints,
            "--split", "A",
            "--model-id", cfg.model_id,
            "--batch-size", str(cfg.at_batch_size),
            "--prose-batch-size", str(cfg.at_prose_batch_size),
            "--out", _smoke_name(cfg.at_out, cfg.smoke),
            *smoke_flag,
        ]]

    if stage == "at_generate":
        return [[
            py, "-m", "scripts.exp_at_sparse",
            "--stage", "generate",
            "--checkpoints", *cfg.at_checkpoints,
            "--split", "A",
            "--model-id", cfg.model_id,
            "--gen-batch-size", str(cfg.at_gen_batch_size),
            "--out", _smoke_name(cfg.at_out, cfg.smoke),
            *smoke_flag,
        ]]

    au_out = _smoke_path(_resolve(cfg.repo_root, cfg.au_out), cfg.smoke)
    if stage == "au_primary_eval":
        cmd = [
            py, "-m", "scripts.exp_au_reuse",
            "--comparison", "primary",
            "--stage", "verify", "eval", "report",
            "--model-id", cfg.model_id,
            "--out", str(au_out),
            *smoke_flag,
        ]
        if cfg.smoke:
            cmd.extend(["--ks", "16"])
        return [cmd]

    if stage == "au_primary_gen":
        cmd = [
            py, "-m", "scripts.exp_au_reuse",
            "--comparison", "primary",
            "--stage", "generate",
            "--model-id", cfg.model_id,
            "--gen-random-draws", str(cfg.au_gen_random_draws),
            "--out", str(au_out),
            *smoke_flag,
        ]
        if cfg.smoke:
            cmd.extend(["--ks", "16"])
        return [cmd]

    if stage == "au_claude":
        return [
            [
                py, "-m", "scripts.exp_au_reuse",
                "--comparison", "claude",
                "--stage", "verify", "calibrate", "rank", "eval", "report",
                "--model-id", cfg.model_id,
                "--out", str(au_out),
                *smoke_flag,
            ],
            [
                py, "-m", "scripts.exp_au_reuse",
                "--comparison", "claude",
                "--stage", "generate",
                "--model-id", cfg.model_id,
                "--gen-random-draws", str(cfg.au_gen_random_draws),
                "--out", str(au_out),
                *smoke_flag,
            ],
        ]

    if stage == "au_reflect":
        return [
            [
                py, "-m", "scripts.exp_au_reuse",
                "--comparison", "reflect_arg",
                "--stage", "verify", "calibrate", "rank", "eval", "report",
                "--model-id", cfg.model_id,
                "--out", str(au_out),
                *smoke_flag,
            ],
            [
                py, "-m", "scripts.exp_au_reuse",
                "--comparison", "reflect_arg",
                "--stage", "generate",
                "--model-id", cfg.model_id,
                "--gen-random-draws", str(cfg.au_gen_random_draws),
                "--out", str(au_out),
                *smoke_flag,
            ],
        ]

    raise ValueError(f"Unknown stage: {stage!r}")


def _prepare_stage_seeds(stage: str, cfg: RunnerConfig) -> None:
    """Copy frozen artifacts into clean CUDA output dirs without touching source runs."""
    if stage == "as_confirm":
        as_out = _smoke_path(_resolve(cfg.repo_root, cfg.as_out), cfg.smoke)
        src_dir = cfg.repo_root / "runs/as_timing"
        _seed_file_if_missing(src_dir / "frozen_config.json", as_out / "frozen_config.json")
        _seed_file_if_missing(src_dir / "thresholds_l8.pt", as_out / "thresholds_l8.pt")
    elif stage == "aq_rerun_all":
        rerun_dir = _smoke_path(_resolve(cfg.repo_root, cfg.aq_rerun_out), cfg.smoke)
        aq_src = _resolve(cfg.repo_root, cfg.aq_src_dir)
        _seed_file_if_missing(aq_src / "selected_layers.json", rerun_dir / "selected_layers.json")
    elif stage in ("au_primary_eval", "au_primary_gen"):
        au_out = _smoke_path(_resolve(cfg.repo_root, cfg.au_out), cfg.smoke)
        src_dir = cfg.repo_root / "runs/au_reuse/primary"
        _seed_file_if_missing(src_dir / "calibration.pt", au_out / "primary/calibration.pt")
        _seed_file_if_missing(src_dir / "rankings.json", au_out / "primary/rankings.json")


def _run_subprocess_logged(cmd: list[str], cwd: Path, log_path: Path) -> int:
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"\n[{utc_now()}] CMD: {' '.join(cmd)}\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
        rc = proc.wait()
        lf.write(f"[{utc_now()}] EXIT: {rc}\n")
        return rc


def run_stages(
    stages: list[str],
    cfg: RunnerConfig,
    *,
    executor: Any = None,
) -> dict[str, Any]:
    """Run selected stages in order with resumable run_state.json and per-stage logs."""
    state_dir = _smoke_path(_resolve(cfg.repo_root, cfg.state_dir), cfg.smoke)
    state_path = state_dir / "run_state.json"
    logs_dir = state_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    state: dict[str, Any] = json.loads(state_path.read_text()) if state_path.exists() else {
        "schema": "wiar-colab-run-state-v1",
        "created_utc": utc_now(),
        "smoke": cfg.smoke,
        "stages": {},
    }
    state["updated_utc"] = utc_now()
    state["selected_stages"] = list(stages)

    for stage in stages:
        prev = state["stages"].get(stage, {})
        if prev.get("status") == "completed" and not cfg.force_stage:
            print(f"[runner] SKIP {stage} (already completed at {prev.get('finished_utc')})", flush=True)
            continue

        cmds = build_stage_commands(stage, cfg)
        log_path = logs_dir / f"{stage}.log"
        if cfg.dry_run:
            print(f"[dry-run] stage={stage}", flush=True)
            for cmd in cmds:
                print(f"  CMD: {' '.join(cmd)}", flush=True)
            state["stages"][stage] = {"status": "dry_run", "commands": cmds, "updated_utc": utc_now()}
            atomic_write_json(state_path, state)
            continue

        t0 = time.perf_counter()
        state["stages"][stage] = {
            "status": "running",
            "started_utc": utc_now(),
            "commands": cmds,
            "log": str(log_path),
        }
        atomic_write_json(state_path, state)

        try:
            _prepare_stage_seeds(stage, cfg)
            run_fn = executor or _run_subprocess_logged
            for cmd in cmds:
                rc = run_fn(cmd, cfg.repo_root, log_path)
                if rc != 0:
                    raise RuntimeError(f"Stage {stage} command failed with exit code {rc}: {' '.join(cmd)}")
            elapsed = round(time.perf_counter() - t0, 2)
            state["stages"][stage].update({
                "status": "completed",
                "finished_utc": utc_now(),
                "elapsed_seconds": elapsed,
            })
            state["updated_utc"] = utc_now()
            atomic_write_json(state_path, state)
            print(f"[runner] DONE {stage} ({elapsed:.1f}s)", flush=True)
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 2)
            state["stages"][stage].update({
                "status": "failed",
                "failed_utc": utc_now(),
                "elapsed_seconds": elapsed,
                "error": str(exc),
            })
            state["updated_utc"] = utc_now()
            atomic_write_json(state_path, state)
            raise

    return state


# ---------------------------------------------------------------------------
# Compact portable output packer
# ---------------------------------------------------------------------------

def pack_compact_outputs(
    cfg: RunnerConfig,
    out_zip: Path,
    *,
    include_pt: bool = False,
) -> dict[str, Any]:
    """Pack compact portable results (json/jsonl/md/log) from Colab output dirs into a single zip.

    Strictly excludes smoke paths when cfg.smoke is False.
    """
    roots = [
        _smoke_path(_resolve(cfg.repo_root, cfg.state_dir), cfg.smoke),
        _smoke_path(_resolve(cfg.repo_root, cfg.as_out), cfg.smoke),
        _smoke_path(_resolve(cfg.repo_root, cfg.aq_supp_out), cfg.smoke),
        _smoke_path(_resolve(cfg.repo_root, cfg.aq_supp_audit_dir), cfg.smoke),
        _smoke_path(_resolve(cfg.repo_root, cfg.aq_rerun_out), cfg.smoke),
        _smoke_path(_resolve(cfg.repo_root, cfg.aq_rerun_audit_dir), cfg.smoke),
        cfg.repo_root / "runs/ar" / _smoke_name(cfg.ar_main_out, cfg.smoke),
        cfg.repo_root / "runs/ar" / _smoke_name(cfg.ar_b0_out, cfg.smoke),
        cfg.repo_root / "runs/ar" / _smoke_name(cfg.ar_rep_a_out, cfg.smoke),
        cfg.repo_root / "runs/ar" / _smoke_name(cfg.ar_rep_b_out, cfg.smoke),
        cfg.repo_root / "runs" / _smoke_name(cfg.at_out, cfg.smoke),
        _smoke_path(_resolve(cfg.repo_root, cfg.au_out), cfg.smoke),
    ]
    allowed_exts = {".json", ".jsonl", ".md", ".log"}
    if include_pt:
        allowed_exts.add(".pt")

    collected: list[tuple[Path, str]] = []
    seen_arc: set[str] = set()
    for base in roots:
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.suffix not in allowed_exts:
                continue
            try:
                arc = p.relative_to(cfg.repo_root).as_posix()
            except ValueError:
                arc = p.name
            if not cfg.smoke and any("_smoke" in part for part in Path(arc).parts):
                continue
            if arc in seen_arc:
                continue
            seen_arc.add(arc)
            collected.append((p, arc))

    manifest = {
        "schema": "wiar-colab-outputs-v1",
        "created_utc": utc_now(),
        "smoke": cfg.smoke,
        "include_pt": include_pt,
        "file_count": len(collected),
        "files": [
            {"path": arc, "size_bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p, arc in collected
        ],
    }
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_suffix(out_zip.suffix + ".tmp")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p, arc in collected:
            zf.write(p, arcname=arc)
        zf.writestr("colab_outputs_manifest.json", json.dumps(manifest, indent=2) + "\n")
    tmp_zip.replace(out_zip)
    manifest["zip_path"] = str(out_zip)
    manifest["zip_bytes"] = out_zip.stat().st_size
    return manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _add_common_path_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--repo-root", type=Path, default=ROOT)
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    p.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)
    p.add_argument("--as-out", type=Path, default=DEFAULT_AS_OUT)
    p.add_argument("--aq-src-dir", type=Path, default=DEFAULT_AQ_SRC_DIR)
    p.add_argument("--aq-supp-out", type=Path, default=DEFAULT_AQ_SUPP_OUT)
    p.add_argument("--aq-supp-audit-dir", type=Path, default=DEFAULT_AQ_SUPP_AUDIT_DIR)
    p.add_argument("--aq-rerun-out", type=Path, default=DEFAULT_AQ_RERUN_OUT)
    p.add_argument("--aq-rerun-audit-dir", type=Path, default=DEFAULT_AQ_RERUN_AUDIT_DIR)
    p.add_argument("--ar-discovery-path", type=Path, default=DEFAULT_AR_DISCOVERY)
    p.add_argument("--ar-main-out", default=DEFAULT_AR_MAIN_OUT)
    p.add_argument("--ar-b0-out", default=DEFAULT_AR_B0_OUT)
    p.add_argument("--ar-rep-a-out", default=DEFAULT_AR_REP_A_OUT)
    p.add_argument("--ar-rep-b-out", default=DEFAULT_AR_REP_B_OUT)
    p.add_argument("--at-out", default=DEFAULT_AT_OUT)
    p.add_argument("--au-out", type=Path, default=DEFAULT_AU_OUT)
    p.add_argument("--smoke", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    sub.add_parser("list-stages", help="List ordered stages and required adapters.")

    p_zip = sub.add_parser("prepare-zip", help="Build explicit allowlisted local prep zip (no adapters, no model load).")
    p_zip.add_argument("--repo-root", type=Path, default=ROOT)
    p_zip.add_argument("--out", type=Path, default=Path("runs/colab_runner/wiar_colab_prep.zip"))
    p_zip.add_argument("--stages", nargs="+", default=None)
    p_zip.add_argument("--allow-missing", action="store_true")

    p_pre = sub.add_parser("preflight", help="Verify offline dependencies, artifacts, and adapters.")
    _add_common_path_args(p_pre)
    p_pre.add_argument("--stages", nargs="+", default=None)
    p_pre.add_argument("--require-cuda", action="store_true")

    p_run = sub.add_parser("run", help="Run selected stages in order with resumable logs and state.")
    _add_common_path_args(p_run)
    p_run.add_argument("--stages", nargs="+", default=None)
    p_run.add_argument("--preserve-arg-order", action="store_true")
    p_run.add_argument("--as-batch-size", type=int, default=8)
    p_run.add_argument("--as-n-perm-draws", type=int, default=None)
    p_run.add_argument("--ar-swap-batch-size", type=int, default=8)
    p_run.add_argument("--at-checkpoints", nargs="+", default=["base", "reflect_arg_s0"])
    p_run.add_argument("--at-batch-size", type=int, default=16)
    p_run.add_argument("--at-prose-batch-size", type=int, default=4)
    p_run.add_argument("--at-gen-batch-size", type=int, default=8)
    p_run.add_argument("--au-gen-random-draws", type=int, default=10)
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("--force-stage", action="store_true")
    p_run.add_argument("--skip-preflight", action="store_true")
    p_run.add_argument("--require-cuda", action="store_true")

    p_pack = sub.add_parser("pack-outputs", help="Pack compact portable outputs and logs into a zip.")
    _add_common_path_args(p_pack)
    p_pack.add_argument("--out", type=Path, default=Path("runs/colab_runner/wiar_colab_outputs_compact.zip"))
    p_pack.add_argument("--include-pt", action="store_true")

    return ap


def _cfg_from_args(args: argparse.Namespace) -> RunnerConfig:
    return RunnerConfig(
        repo_root=args.repo_root.resolve(),
        model_id=args.model_id,
        state_dir=args.state_dir,
        as_out=args.as_out,
        aq_src_dir=args.aq_src_dir,
        aq_supp_out=args.aq_supp_out,
        aq_supp_audit_dir=args.aq_supp_audit_dir,
        aq_rerun_out=args.aq_rerun_out,
        aq_rerun_audit_dir=args.aq_rerun_audit_dir,
        ar_discovery_path=args.ar_discovery_path,
        ar_main_out=args.ar_main_out,
        ar_b0_out=args.ar_b0_out,
        ar_rep_a_out=args.ar_rep_a_out,
        ar_rep_b_out=args.ar_rep_b_out,
        at_out=args.at_out,
        au_out=args.au_out,
        as_batch_size=getattr(args, "as_batch_size", 8),
        as_n_perm_draws=getattr(args, "as_n_perm_draws", None),
        ar_swap_batch_size=getattr(args, "ar_swap_batch_size", 8),
        at_checkpoints=tuple(getattr(args, "at_checkpoints", ("base", "reflect_arg_s0"))),
        at_batch_size=getattr(args, "at_batch_size", 16),
        at_prose_batch_size=getattr(args, "at_prose_batch_size", 4),
        at_gen_batch_size=getattr(args, "at_gen_batch_size", 8),
        au_gen_random_draws=getattr(args, "au_gen_random_draws", 10),
        smoke=bool(getattr(args, "smoke", False)),
        dry_run=bool(getattr(args, "dry_run", False)),
        force_stage=bool(getattr(args, "force_stage", False)),
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "list-stages":
        for i, st_name in enumerate(STAGE_ORDER, 1):
            default_tag = "" if st_name in DEFAULT_STAGES else " [optional]"
            adapters = ", ".join(STAGE_REQUIRED_ADAPTERS[st_name]) or "none (base only)"
            print(f"{i:2d}. {st_name:16s}{default_tag}  {STAGE_DESCRIPTIONS[st_name]}")
            print(f"    adapters: {adapters}")
        return 0

    if args.command == "prepare-zip":
        stages = normalize_stages(args.stages)
        out_zip = args.out if args.out.is_absolute() else (args.repo_root.resolve() / args.out)
        manifest = build_prep_zip(args.repo_root.resolve(), out_zip, stages, allow_missing=args.allow_missing)
        print(
            f"[prepare-zip] wrote {manifest['zip_path']} ({manifest['file_count']} files, "
            f"{manifest['zip_bytes'] / (1024 ** 2):.2f} MB)"
        )
        if manifest["excluded_adapters_required"]:
            print("Place these excluded adapters separately on Colab:")
            for a in manifest["excluded_adapters_required"]:
                print(f"  - {a}")
        return 0

    cfg = _cfg_from_args(args)
    if args.command == "preflight":
        stages = normalize_stages(args.stages)
        state_dir = _smoke_path(_resolve(cfg.repo_root, cfg.state_dir), cfg.smoke)
        report = run_preflight(
            cfg.repo_root,
            stages,
            model_id=cfg.model_id,
            require_cuda=args.require_cuda,
            state_dir=state_dir,
            ar_discovery_path=cfg.ar_discovery_path,
        )
        print(json.dumps(report, indent=2))
        return 0 if report["passed"] else 1

    if args.command == "run":
        stages = normalize_stages(args.stages, preserve_order=args.preserve_arg_order)
        if not args.skip_preflight and not args.dry_run:
            state_dir = _smoke_path(_resolve(cfg.repo_root, cfg.state_dir), cfg.smoke)
            report = run_preflight(
                cfg.repo_root,
                stages,
                model_id=cfg.model_id,
                require_cuda=args.require_cuda,
                state_dir=state_dir,
                ar_discovery_path=cfg.ar_discovery_path,
            )
            if not report["passed"]:
                print("[preflight] FAILED:\n  " + "\n  ".join(report["errors"]), file=sys.stderr)
                return 1
        run_stages(stages, cfg)
        return 0

    if args.command == "pack-outputs":
        out_zip = args.out if args.out.is_absolute() else (cfg.repo_root / args.out)
        manifest = pack_compact_outputs(cfg, out_zip, include_pt=args.include_pt)
        print(
            f"[pack-outputs] wrote {manifest['zip_path']} ({manifest['file_count']} files, "
            f"{manifest['zip_bytes'] / (1024 ** 2):.2f} MB)"
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
