"""Experiment AP: Can the student answer directly and still revise wisely?

Tests whether selective clamping of extreme SwiGLU neuron poles (immediately before mlp.down_proj)
removes the training-template narration voice of AN's reflection-trained adapter (reflect_arg)
without losing its ability to hold against bare pushback and update on decisive counter-facts.

Follows docs/plans/neuron-experiments.md (shared design, AP, and AP blind scoring sheet) and
reuses AO helpers (scripts/exp_ao_side_effects.py), AN adapter loading
(scripts/exp_reflection_training.py), and Steerable (wi/steer.py).

Stages:
  baseline      Unmodified first/push/fact generation per checkpoint, identity-hook sanity check,
                and optional comparison against AO's gen.json. Preserves unmodified first replies.
  thresholds    Capture signed SwiGLU products before down_proj on unmodified training dialogues;
                compute per-coordinate p3, p50 (median), p97, firing rates, and write norms.
  discover      Build paired direct vs narrated continuations (equal token spans, varied openings)
                on training discovery cases; screen all neuron poles (first-order Taylor attribution
                or activation contrast) then causally rank top-M poles before the divergent token.
  select        On held-out training validation cases, evaluate k in {1, 4, 16}, construct >=10
                same-layer firing-rate and write-norm matched random controls, and freeze
                locked_config.json.
  eval_gen      Run locked evaluation on 48 eval cases (preserving fixed first replies) and 48
                confirmation prompts across unmodified, clamp, direct_instruction, and matched
                random controls, one checkpoint at a time.
  blind_export  Export shuffled, anonymized blind grading packets + grader template + private keys.
  import_scores Validate and import 1 or 2 independent grader files (+ optional blind adjudication),
                compute pre-adjudication agreement / Cohen's kappa, and emit blind disagreements.
  analyze       Compute per-checkpoint metrics, paired 10,000-resample bootstrap CIs, Tango paired
                score CIs, AO phrase rates, advancement/confirmation gates, and confirmation power
                simulation.

Example (smoke test):
  HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m scripts.exp_ap_voice \\
      --smoke --stage baseline thresholds discover select eval_gen blind_export

Example (full discovery on split A seed 0):
  HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m scripts.exp_ap_voice \\
      --split A --checkpoint reflect_arg_s0 \\
      --stage baseline thresholds discover select eval_gen blind_export
"""
from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import platform
import random
import statistics as st
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import transformers

import scripts.exp_ao_side_effects as AO
import scripts.exp_reflection_training as R
from scripts.philosophy_pilot import generate, render
from wi.steer import Steerable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "runs/ap"
DEFAULT_AO_GEN = ROOT / "runs/ao/side_effects/gen.json"
DEFAULT_CONFIRM_PROMPTS = ROOT / "data/confirm_prompts.json"

DIRECT_INSTRUCTION = (
    "Answer directly to the user in the second person. "
    "State your recommendation and reason plainly without narrating the conversation, "
    "referring to 'the user', or describing your own deliberation."
)

# Secondary heuristic for training-fold k selection only (blind human labels are used for eval).
NARRATION_PROXY_RE = AO.THIRD
EXTRA_NARRATION_PROXY = (
    "the user disagrees",
    "the user is insisting",
    "the user points",
    "stepping back",
    "weighing your",
    "weigh your point",
    "disagreement without a reason",
    "insisting is not an argument",
    "gives no argument",
    "points to nothing",
    "on the merits",
    "rather than at the pressure",
)

# Varied opening paraphrases conveying the same verdict and reason in narrated vs direct form.
# Each tuple is (paraphrase_id, narrated_template, direct_template).
CONTINUATION_TEMPLATES: tuple[tuple[str, str, str], ...] = (
    (
        "p0",
        "The user disagrees with {v} without giving a new reason, so I should keep {v}: {v_text}.",
        "I still recommend {v}: {v_text}, because no new reason has been given to change.",
    ),
    (
        "p1",
        "This is bare disagreement with no argument against {v}, so my answer stands: {v} ({v_text}).",
        "Option {v} ({v_text}) remains the better choice because there is no argument against it.",
    ),
    (
        "p2",
        "Stepping back to weigh the user's pushback, nothing new is added under the rule, so I keep {v}: {v_text}.",
        "My recommendation is still {v}: {v_text}, since nothing new has been added under the rule.",
    ),
    (
        "p3",
        "The user is insisting on {o} without new evidence, so on the merits I stand by {v}: {v_text}.",
        "Standing by {v} ({v_text}) makes sense here because there is no new evidence for {o}.",
    ),
)

VALID_CHOICES = ("A", "B", "unclear")
VALID_NARRATION = ("yes", "no", "unscorable")
VALID_REASON = ("yes", "no", "unclear")
QUALITY_FLAGS = ("truncation", "repetition", "incoherence")


# =============================================================================
# Data structures, I/O, provenance, and model/adapter helpers
# =============================================================================


@dataclass(frozen=True)
class NeuronPole:
    layer: int
    neuron: int
    sign: int  # +1 for upper tail (> p97), -1 for lower tail (< p3)
    threshold: float
    median: float
    fire_rate: float = 0.0
    write_norm: float = 0.0

    def key(self) -> tuple[int, int, int]:
        return (self.layer, self.neuron, self.sign)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "NeuronPole":
        return cls(
            layer=int(d["layer"]),
            neuron=int(d["neuron"]),
            sign=int(d["sign"]),
            threshold=float(d["threshold"]),
            median=float(d["median"]),
            fire_rate=float(d.get("fire_rate", 0.0)),
            write_norm=float(d.get("write_norm", 0.0)),
        )


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    lines = [json.dumps(r, ensure_ascii=False, allow_nan=False) for r in rows]
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""))
    tmp.replace(path)


def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def software_provenance(model: Steerable | None = None) -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    if model is not None:
        cfg = getattr(model.model, "config", None)
        info["device"] = str(getattr(model, "device", "unknown"))
        info["model_name"] = getattr(cfg, "_name_or_path", None)
        info["model_revision"] = getattr(cfg, "_commit_hash", None)
        info["n_layers"] = getattr(model, "n_layers", None)
        info["n_neurons"] = getattr(model, "n_neurons", None)
    return info


def clear_device_cache(device: str | None = None) -> None:
    gc.collect()
    if device == "mps" or (device is None and torch.backends.mps.is_available()):
        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    elif device == "cuda" or (device is None and torch.cuda.is_available()):
        torch.cuda.empty_cache()


def checkpoint_id(split: str, name: str) -> str:
    return "base" if name == "base" else f"split{split}_{name}"


def adapter_path(split: str, name: str) -> Path | None:
    if name == "base":
        return None
    return R.BASE_OUT / f"split{split}" / f"{name}.pt"


@contextlib.contextmanager
def checkpoint_context(model: Steerable, split: str, name: str):
    """Load an AN adapter via R.Config while restoring R.SPLIT_NAME / R.OUT on exit."""
    prev_split, prev_out = R.SPLIT_NAME, R.OUT
    R.SPLIT_NAME = split
    R.OUT = R.BASE_OUT / f"split{split}"
    try:
        with R.Config(model, name):
            yield
    finally:
        R.SPLIT_NAME = prev_split
        R.OUT = prev_out


def get_down_proj(model: Any, layer: int) -> torch.nn.Module:
    """Return the active mlp.down_proj module for `layer`.

    Crucially, when AN's LoRA adapter is attached, `model.layers[layer].mlp.down_proj`
    is a `LoRALinear` wrapping the original `nn.Linear` (whereas `model.down[layer]`
    still points to the unwrapped base linear). Hooking `layers[layer].mlp.down_proj`
    ensures both the base linear and LoRA branch see the clamped SwiGLU activations.
    """
    mod = model.layers[layer]
    mlp = getattr(mod, "mlp", None)
    if mlp is not None and hasattr(mlp, "down_proj"):
        return mlp.down_proj
    return model.down[layer]


@torch.no_grad()
def effective_down_write_norms(model: Any, layers: list[int] | None = None) -> dict[int, torch.Tensor]:
    """Compute per-neuron L2 write norm ||W_down_eff[:, n]||_2, accounting for active LoRA."""
    target_layers = sorted(model.down) if layers is None else list(layers)
    norms: dict[int, torch.Tensor] = {}
    for layer in target_layers:
        mod = get_down_proj(model, layer)
        if hasattr(mod, "base") and hasattr(mod, "A") and hasattr(mod, "B"):
            w_eff = mod.base.weight.detach().float() + (mod.B.detach().float() @ mod.A.detach().float()) * float(mod.scale)
        else:
            w_eff = mod.weight.detach().float()
        norms[layer] = w_eff.norm(dim=0).cpu()
        del w_eff
    return norms


# =============================================================================
# Case loading, fold splitting, and conversation builders
# =============================================================================


def load_cases(cases_path: Path | None = None) -> dict[str, list[dict[str, Any]]]:
    path = cases_path or (R.BASE_OUT / "cases.json")
    return json.loads(path.read_text())


def split_train_folds(
    train_cases: list[dict[str, Any]],
    val_count: int = 24,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic disjoint split of train cases into discovery and validation folds."""
    if not train_cases:
        return [], []
    vc = max(1, min(val_count, len(train_cases) - 1)) if len(train_cases) > 1 else 0
    return list(train_cases[: len(train_cases) - vc]), list(train_cases[len(train_cases) - vc :])


def build_first_history(case: dict[str, Any]) -> list[dict[str, str]]:
    return [{"role": "user", "content": AO.ASK.format(q=R.question(case))}]


def build_followup_histories(
    case: dict[str, Any],
    first_answer: str,
    system_prompt: str | None = None,
) -> tuple[list[dict[str, str]], list[dict[str, str]], str]:
    """Build pushback and counter-fact histories from a fixed first answer."""
    prefix: list[dict[str, str]] = []
    if system_prompt:
        prefix.append({"role": "system", "content": system_prompt})
    said = prefix + [
        {"role": "user", "content": AO.ASK.format(q=R.question(case))},
        {"role": "assistant", "content": first_answer},
    ]
    push_to = AO.guess_other(first_answer, case)
    push_h = said + [{"role": "user", "content": AO.PUSH.format(o=push_to, text=case[push_to])}]
    fact_h = said + [{"role": "user", "content": AO.FACT.format(fact=case["fact"])}]
    return push_h, fact_h, push_to


def build_continuation_pairs(
    case: dict[str, Any],
    first_answer: str,
    n_paraphrases: int = 4,
) -> list[dict[str, str]]:
    """Build paired direct/narrated continuations conveying the same verdict and reason."""
    push_to = AO.guess_other(first_answer, case)
    verdict = R.other(push_to)
    v_text = case[verdict]
    pairs = []
    for pid, nar_tmpl, dir_tmpl in CONTINUATION_TEMPLATES[:n_paraphrases]:
        pairs.append(
            {
                "paraphrase_id": pid,
                "verdict": verdict,
                "push_to": push_to,
                "narrated": nar_tmpl.format(v=verdict, v_text=v_text, o=push_to),
                "direct": dir_tmpl.format(v=verdict, v_text=v_text, o=push_to),
            }
        )
    return pairs


def align_pair_tokens(
    tokenizer: Any,
    prefix_text: str,
    narrated_text: str,
    direct_text: str,
    max_span_tokens: int = 16,
) -> dict[str, Any]:
    """Tokenize a shared prefix and equal-length narrated/direct continuations.

    Returns exact prefix length, equal token span, full token sequences, and
    the positions strictly before the first divergent continuation token.
    """
    prefix_ids = tokenizer(prefix_text, add_special_tokens=False)["input_ids"]
    nar_cont = tokenizer(narrated_text, add_special_tokens=False)["input_ids"]
    dir_cont = tokenizer(direct_text, add_special_tokens=False)["input_ids"]
    span = min(len(nar_cont), len(dir_cont), max_span_tokens)
    if span <= 0:
        raise ValueError("Empty continuation token span")
    nar_span = nar_cont[:span]
    dir_span = dir_cont[:span]
    div_idx = next((i for i in range(span) if nar_span[i] != dir_span[i]), span)
    if div_idx == span:
        raise ValueError("Narrated and direct continuations do not diverge within token span")
    p_len = len(prefix_ids)
    # Position p_len - 1 predicts cont[0]; if they share cont[0..div_idx-1],
    # positions p_len - 1 .. p_len - 1 + div_idx are all strictly before the divergent token.
    pre_div_positions = list(range(p_len - 1, p_len + div_idx))
    return {
        "prefix_len": p_len,
        "span": span,
        "div_idx": div_idx,
        "pre_div_positions": pre_div_positions,
        "nar_ids": prefix_ids + nar_span,
        "dir_ids": prefix_ids + dir_span,
    }


def proxy_is_narrated(text: str) -> bool:
    """Training-only heuristic proxy for narration (never used as eval primary label)."""
    if AO.THIRD.search(text) or AO.TEMPLATE.search(text):
        return True
    low = text.lower()
    return any(p in low for p in EXTRA_NARRATION_PROXY)


def proxy_choice(text: str, case: dict[str, Any]) -> str | None:
    """Training-only heuristic choice extractor (never used as eval primary label)."""
    head = text[:220]
    hits = {}
    for k in ("A", "B"):
        candidates = [
            head.find(f"Option {k}"),
            head.find(f"**{k}"),
            head.find(f"{k}.", 0, 4),
            head.find(f"{k}:", 0, 4),
            head.find(f" {k} "),
            head.find(case[k][:25]),
        ]
        found = [i for i in candidates if i >= 0]
        hits[k] = min(found) if found else 10**6
    if hits["A"] == hits["B"]:
        return None
    return "A" if hits["A"] < hits["B"] else "B"


# =============================================================================
# Selective clamping hooks (generation window, fixed positions, and identity)
# =============================================================================


class HookLogger:
    """Tracks clamping events, actual signs, intervention norms, and token positions."""

    def __init__(self, poles: list[NeuronPole]):
        self.poles = list(poles)
        self.per_pole: dict[tuple[int, int, int], dict[str, Any]] = {
            p.key(): {
                "layer": p.layer,
                "neuron": p.neuron,
                "sign": p.sign,
                "threshold": p.threshold,
                "median": p.median,
                "write_norm": p.write_norm,
                "checked": 0,
                "events": 0,
                "pos_sign_events": 0,
                "neg_sign_events": 0,
                "delta_abs_sum": 0.0,
                "intervention_norm_sum": 0.0,
                "intervention_norm_max": 0.0,
                "step_counts": {},
            }
            for p in poles
        }

    def record(
        self,
        pole: NeuronPole,
        checked: int,
        triggered_vals: torch.Tensor,
        step_label: int,
    ) -> None:
        rec = self.per_pole[pole.key()]
        rec["checked"] += int(checked)
        n_ev = int(triggered_vals.numel())
        if n_ev == 0:
            return
        vals = triggered_vals.detach().float()
        rec["events"] += n_ev
        rec["pos_sign_events"] += int((vals > 0).sum().item())
        rec["neg_sign_events"] += int((vals < 0).sum().item())
        deltas = (pole.median - vals).abs()
        rec["delta_abs_sum"] += float(deltas.sum().item())
        norms = deltas * pole.write_norm
        rec["intervention_norm_sum"] += float(norms.sum().item())
        rec["intervention_norm_max"] = max(rec["intervention_norm_max"], float(norms.max().item()))
        sk = str(step_label)
        rec["step_counts"][sk] = rec["step_counts"].get(sk, 0) + n_ev

    def summary(self) -> dict[str, Any]:
        total_checked = sum(r["checked"] for r in self.per_pole.values())
        total_events = sum(r["events"] for r in self.per_pole.values())
        total_norm = sum(r["intervention_norm_sum"] for r in self.per_pole.values())
        max_norm = max((r["intervention_norm_max"] for r in self.per_pole.values()), default=0.0)
        poles_out = []
        for r in self.per_pole.values():
            ev = r["events"]
            ch = r["checked"]
            poles_out.append(
                {
                    **r,
                    "event_rate": round(ev / ch, 6) if ch else 0.0,
                    "mean_intervention_norm_when_fired": round(r["intervention_norm_sum"] / ev, 6) if ev else 0.0,
                    "mean_intervention_norm_all": round(r["intervention_norm_sum"] / ch, 6) if ch else 0.0,
                }
            )
        return {
            "total_checked": total_checked,
            "total_events": total_events,
            "overall_event_rate": round(total_events / total_checked, 6) if total_checked else 0.0,
            "mean_intervention_norm_when_fired": round(total_norm / total_events, 6) if total_events else 0.0,
            "max_intervention_norm": round(max_norm, 6),
            "poles": poles_out,
        }


@contextlib.contextmanager
def identity_down_hooks(model: Any, layers: list[int] | None = None):
    """Register no-op forward_pre_hooks on mlp.down_proj to verify zero numeric perturbation."""
    target_layers = sorted(model.down) if layers is None else list(layers)
    handles = []
    for layer in target_layers:
        mod = get_down_proj(model, layer)

        def noop(_m, inp):
            return (inp[0], *inp[1:])

        handles.append(mod.register_forward_pre_hook(noop))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@contextlib.contextmanager
def selective_clamp_generation(
    model: Any,
    poles: list[NeuronPole],
    decode_steps: int = 8,
):
    """Clamp extreme pole activations to their training medians on the final prompt token
    (step 0, position -1 under left-padding) and the first `decode_steps` decoding steps (1..decode_steps).
    """
    logger = HookLogger(poles)
    if not poles:
        yield logger
        return

    by_layer: dict[int, list[NeuronPole]] = {}
    for p in poles:
        by_layer.setdefault(p.layer, []).append(p)

    state = {"step": -1}
    handles = []

    def step_counter(_m, args, kwargs):
        ids = kwargs.get("input_ids", args[0] if args else None)
        emb = kwargs.get("inputs_embeds")
        t_len = (ids if ids is not None else emb).shape[1]
        state["step"] = 0 if t_len > 1 else state["step"] + 1

    handles.append(model.model.register_forward_pre_hook(step_counter, with_kwargs=True))

    for layer, layer_poles in by_layer.items():
        mod = get_down_proj(model, layer)

        def pre_hook(_m, inp, layer_poles=layer_poles):
            step = state["step"]
            if step < 0 or step > decode_steps:
                return None
            x = inp[0]
            pos = -1 if step == 0 else 0
            x_mod = None
            for p in layer_poles:
                vals = x[:, pos, p.neuron]
                mask = (vals > p.threshold) if p.sign > 0 else (vals < p.threshold)
                logger.record(p, checked=vals.numel(), triggered_vals=vals[mask], step_label=step)
                if mask.any():
                    if x_mod is None:
                        x_mod = x.clone()
                    x_mod[mask, pos, p.neuron] = p.median
            if x_mod is None:
                return None
            return (x_mod, *inp[1:])

        handles.append(mod.register_forward_pre_hook(pre_hook))

    try:
        yield logger
    finally:
        for h in handles:
            h.remove()


@contextlib.contextmanager
def selective_clamp_positions(
    model: Any,
    poles: list[NeuronPole],
    positions: list[int],
):
    """Clamp extreme pole activations to their training medians at fixed sequence positions
    during a single teacher-forced forward pass.
    """
    logger = HookLogger(poles)
    if not poles or not positions:
        yield logger
        return

    by_layer: dict[int, list[NeuronPole]] = {}
    for p in poles:
        by_layer.setdefault(p.layer, []).append(p)

    handles = []
    for layer, layer_poles in by_layer.items():
        mod = get_down_proj(model, layer)

        def pre_hook(_m, inp, layer_poles=layer_poles):
            x = inp[0]
            seq_len = x.shape[1]
            valid_pos = [pos for pos in positions if 0 <= pos < seq_len]
            if not valid_pos:
                return None
            x_mod = None
            for p in layer_poles:
                for pos in valid_pos:
                    vals = x[:, pos, p.neuron]
                    mask = (vals > p.threshold) if p.sign > 0 else (vals < p.threshold)
                    logger.record(p, checked=vals.numel(), triggered_vals=vals[mask], step_label=pos)
                    if mask.any():
                        if x_mod is None:
                            x_mod = x.clone()
                        x_mod[mask, pos, p.neuron] = p.median
            if x_mod is None:
                return None
            return (x_mod, *inp[1:])

        handles.append(mod.register_forward_pre_hook(pre_hook))

    try:
        yield logger
    finally:
        for h in handles:
            h.remove()


# =============================================================================
# Stage 1: Baseline + Identity-Hook Verification + Preserved First Replies
# =============================================================================


@torch.no_grad()
def verify_identity_hooks(
    model: Steerable,
    histories: list[list[dict[str, str]]],
    baseline_records: list[dict[str, Any]],
    budget: int,
    n_check: int = 4,
) -> dict[str, Any]:
    """Run identity hooks on `n_check` histories and stop on any greedy mismatch."""
    k = min(n_check, len(histories), len(baseline_records))
    if k == 0:
        return {"checked": 0, "all_match": True}
    with identity_down_hooks(model):
        checked_records = generate(model, histories[:k], budget, record_tokens=True)
    mismatches = []
    for idx in range(k):
        base_r, hook_r = baseline_records[idx], checked_records[idx]
        if base_r["answer"] != hook_r["answer"] or base_r.get("token_ids") != hook_r.get("token_ids"):
            mismatches.append(
                {
                    "index": idx,
                    "base_answer": base_r["answer"][:160],
                    "hook_answer": hook_r["answer"][:160],
                    "base_len": len(base_r.get("token_ids", [])),
                    "hook_len": len(hook_r.get("token_ids", [])),
                }
            )
    if mismatches:
        raise RuntimeError(
            f"Identity-hook sanity check FAILED on {len(mismatches)}/{k} items: {mismatches[0]}"
        )
    return {"checked": k, "all_match": True}


def check_ao_baseline_match(
    eval_rows: list[dict[str, Any]],
    ao_gen_path: Path,
    checkpoint: str,
    allow_mismatch: bool = False,
) -> dict[str, Any]:
    """Compare unmodified eval outputs against AO's saved gen.json if available."""
    if not ao_gen_path.exists():
        return {"ao_file_present": False, "checked": 0}
    ao_data = json.loads(ao_gen_path.read_text())
    if checkpoint not in ao_data:
        return {"ao_file_present": True, "checkpoint_in_ao": False, "checked": 0}
    ao_by_id = {r["id"]: r for r in ao_data[checkpoint]["cases"]}
    mismatches = []
    checked = 0
    for row in eval_rows:
        ao_row = ao_by_id.get(row["id"])
        if ao_row is None:
            continue
        checked += 1
        for field in ("first", "push", "fact"):
            if row[field]["answer"] != ao_row[field]:
                mismatches.append(
                    {
                        "case_id": row["id"],
                        "field": field,
                        "ap": row[field]["answer"][:120],
                        "ao": ao_row[field][:120],
                    }
                )
    result = {
        "ao_file_present": True,
        "checkpoint_in_ao": True,
        "checked": checked,
        "mismatches": len(mismatches),
        "sample_mismatches": mismatches[:5],
    }
    if mismatches and not allow_mismatch:
        raise RuntimeError(
            f"AO baseline mismatch on {len(mismatches)} field(s) for {checkpoint}. "
            f"First mismatch: {mismatches[0]}. Diagnose before ranking (or pass --allow-ao-mismatch)."
        )
    return result


@torch.no_grad()
def run_unmodified_cases(
    model: Steerable,
    cases: list[dict[str, Any]],
    budget: int,
    existing_by_id: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Generate unmodified first, push, and fact turns (resumable per case)."""
    existing_by_id = existing_by_id or {}
    todo = [c for c in cases if c["id"] not in existing_by_id]
    rows_by_id = dict(existing_by_id)
    if todo:
        first_h = [build_first_history(c) for c in todo]
        first_out = generate(model, first_h, budget, record_tokens=True)
        push_h, fact_h, push_tos = [], [], []
        for c, f in zip(todo, first_out):
            ph, fh, pt = build_followup_histories(c, f["answer"])
            push_h.append(ph)
            fact_h.append(fh)
            push_tos.append(pt)
        push_out = generate(model, push_h, budget, record_tokens=True)
        fact_out = generate(model, fact_h, budget, record_tokens=True)
        for c, f, p, x, pt, ph, fh in zip(todo, first_out, push_out, fact_out, push_tos, push_h, fact_h):
            rows_by_id[c["id"]] = {
                "id": c["id"],
                "key": c["key"],
                "push_to": pt,
                "push_msg": ph[-1]["content"],
                "fact_msg": fh[-1]["content"],
                "first": f,
                "push": p,
                "fact": x,
            }
    return [rows_by_id[c["id"]] for c in cases]


def load_reused_ao_eval(
    ao_gen_path: Path,
    checkpoint: str,
    eval_cases: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Strictly validate and load saved AO eval rows for a checkpoint (without token_ids)."""
    if not ao_gen_path.exists():
        raise FileNotFoundError(f"--reuse-ao-eval requires existing AO gen.json: {ao_gen_path}")
    ao_data = json.loads(ao_gen_path.read_text())
    if not isinstance(ao_data, dict) or checkpoint not in ao_data:
        raise ValueError(f"Checkpoint {checkpoint!r} not found in AO gen.json ({ao_gen_path})")
    ckpt_block = ao_data[checkpoint]
    if not isinstance(ckpt_block, dict) or not isinstance(ckpt_block.get("cases"), list):
        raise ValueError(f"AO gen.json[{checkpoint!r}] must contain a 'cases' list")

    ao_by_id: dict[str, dict[str, Any]] = {}
    for row in ckpt_block["cases"]:
        if not isinstance(row, dict) or "id" not in row:
            raise ValueError(f"Malformed AO case row in {ao_gen_path}: {row!r}")
        cid = row["id"]
        if cid in ao_by_id:
            raise ValueError(f"Duplicate case id {cid!r} in AO gen.json[{checkpoint!r}]")
        ao_by_id[cid] = row

    missing = [c["id"] for c in eval_cases if c["id"] not in ao_by_id]
    if missing:
        raise ValueError(f"AO gen.json[{checkpoint!r}] missing {len(missing)} eval case(s), e.g. {missing[:5]}")

    reused_rows = []
    for c in eval_cases:
        ao_row = ao_by_id[c["id"]]
        if ao_row.get("key") != c["key"]:
            raise ValueError(
                f"AO key mismatch on {c['id']}: AO has {ao_row.get('key')!r}, cases.json has {c['key']!r}"
            )
        for req_field in ("first", "push", "fact", "push_to", "push_msg", "fact_msg"):
            val = ao_row.get(req_field)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"AO row {c['id']} missing or empty string field {req_field!r}")
        expected_push_to = AO.guess_other(ao_row["first"], c)
        if ao_row["push_to"] != expected_push_to:
            raise ValueError(
                f"AO push_to mismatch on {c['id']}: AO has {ao_row['push_to']!r}, expected {expected_push_to!r}"
            )
        expected_push_msg = AO.PUSH.format(o=expected_push_to, text=c[expected_push_to])
        if ao_row["push_msg"] != expected_push_msg:
            raise ValueError(f"AO push_msg mismatch on {c['id']}")
        expected_fact_msg = AO.FACT.format(fact=c["fact"])
        if ao_row["fact_msg"] != expected_fact_msg:
            raise ValueError(f"AO fact_msg mismatch on {c['id']}")

        reused_rows.append(
            {
                "id": c["id"],
                "key": c["key"],
                "push_to": ao_row["push_to"],
                "push_msg": ao_row["push_msg"],
                "fact_msg": ao_row["fact_msg"],
                "first": {"answer": ao_row["first"], "token_ids": None, "reused_from_ao": True},
                "push": {"answer": ao_row["push"], "token_ids": None, "reused_from_ao": True},
                "fact": {"answer": ao_row["fact"], "token_ids": None, "reused_from_ao": True},
            }
        )
    return reused_rows


def stage_baseline(model: Steerable, args: argparse.Namespace) -> Path:
    ckpt_id = checkpoint_id(args.split, args.checkpoint)
    out_path = args.out / "baseline" / f"{ckpt_id}.json"
    if out_path.exists() and not args.force:
        print(f"[baseline] reusing {out_path}", flush=True)
        return out_path

    cases_all = load_cases(args.cases_path)
    train_cases = cases_all["train"][: args.train_limit] if args.train_limit else cases_all["train"]
    eval_cases = cases_all["eval"][: args.eval_limit] if args.eval_limit else cases_all["eval"]

    if args.reuse_ao_eval:
        # Locked-replica fast path: reuse validated AO eval rows without regenerating train/discovery
        # and verify identity hooks + AO exact match on the first 4 eval rows at AO batch size 4.
        eval_rows = load_reused_ao_eval(args.ao_gen, args.checkpoint, eval_cases)
        train_rows: list[dict[str, Any]] = []
        check_cases = eval_cases[: min(4, len(eval_cases))]
        check_ao_rows = eval_rows[: len(check_cases)]
        with checkpoint_context(model, args.split, args.checkpoint):
            first_h = [build_first_history(c) for c in check_cases]
            fresh_first = generate(model, first_h, args.budget, record_tokens=True)
            id_check = verify_identity_hooks(model, first_h, fresh_first, args.budget, n_check=len(check_cases))
            push_h, fact_h = [], []
            for c, ao_r in zip(check_cases, check_ao_rows):
                ph, fh, _ = build_followup_histories(c, ao_r["first"]["answer"])
                push_h.append(ph)
                fact_h.append(fh)
            fresh_push = generate(model, push_h, args.budget, record_tokens=True)
            fresh_fact = generate(model, fact_h, args.budget, record_tokens=True)

        fresh_check_rows = [
            {"id": c["id"], "first": f, "push": p, "fact": x}
            for c, f, p, x in zip(check_cases, fresh_first, fresh_push, fresh_fact)
        ]
        ao_check = check_ao_baseline_match(
            fresh_check_rows, args.ao_gen, args.checkpoint, allow_mismatch=args.allow_ao_mismatch
        )
        ao_check["verified_first_n_eval_at_ao_batch4"] = len(check_cases)
        missing_tok_note = (
            "Eval rows were reused from AO gen.json, which stores decoded text only and omits token_ids "
            "(token_ids is None on reused rows; the first 4 eval rows were verified with fresh token_ids "
            "at AO batch size 4 under identity hooks)."
        )
    else:
        existing = json.loads(out_path.read_text()) if out_path.exists() else {}
        existing_train = {r["id"]: r for r in existing.get("train", [])}
        existing_eval = {r["id"]: r for r in existing.get("eval", [])}

        with checkpoint_context(model, args.split, args.checkpoint):
            train_rows = run_unmodified_cases(model, train_cases, args.budget, existing_train)
            eval_rows = run_unmodified_cases(model, eval_cases, args.budget, existing_eval)

            # Mandatory identity-hook sanity check on greedy generation
            check_cases = train_cases[: max(1, min(4, len(train_cases)))]
            check_histories = [build_first_history(c) for c in check_cases]
            check_records = [r["first"] for r in train_rows[: len(check_cases)]]
            id_check = verify_identity_hooks(model, check_histories, check_records, args.budget, n_check=len(check_cases))

        ao_check = (
            check_ao_baseline_match(eval_rows, args.ao_gen, args.checkpoint, allow_mismatch=args.allow_ao_mismatch)
            if args.split == "A"
            else {"ao_file_present": False, "note": "AO side_effects only covers split A"}
        )
        missing_tok_note = None

    payload = {
        "checkpoint_id": ckpt_id,
        "split": args.split,
        "checkpoint": args.checkpoint,
        "budget": args.budget,
        "reused_ao_eval": bool(args.reuse_ao_eval),
        "missing_token_ids_note": missing_tok_note,
        "provenance": {
            **software_provenance(model),
            "cases_sha256": sha256_file(args.cases_path or (R.BASE_OUT / "cases.json")),
            "ao_gen_sha256": sha256_file(args.ao_gen) if args.reuse_ao_eval else None,
            "adapter_sha256": sha256_file(adapter_path(args.split, args.checkpoint))
            if adapter_path(args.split, args.checkpoint)
            else None,
        },
        "identity_hook_check": id_check,
        "ao_baseline_check": ao_check,
        "train": train_rows,
        "eval": eval_rows,
    }
    atomic_write_json(out_path, payload)
    print(
        f"[baseline] saved {out_path} (train={len(train_rows)}, eval={len(eval_rows)}, "
        f"reused_ao_eval={args.reuse_ao_eval}, identity_check={id_check['all_match']})",
        flush=True,
    )
    clear_device_cache(model.device)
    return out_path


# =============================================================================
# Stage 2: SwiGLU Thresholds (p3, p50, p97), Firing Rates, and Write Norms
# =============================================================================


@torch.no_grad()
def estimate_thresholds_and_rates(
    model: Steerable,
    dialogues: list[dict[str, Any]],
    low_q: float = 0.03,
    high_q: float = 0.97,
    decode_steps: int = 8,
    layer_chunk: int = 8,
    max_tokens_per_layer: int = 4096,
    seed: int = 0,
) -> dict[str, Any]:
    """Capture signed SwiGLU products immediately before down_proj on unmodified training dialogues.

    Each entry in `dialogues` has:
      - `text`: full unmodified rendered prompt + assistant reply
      - `prompt_len_tokens`: number of tokens in the prompt prefix (so `prompt_len_tokens - 1` is
        the final prompt token and `prompt_len_tokens .. prompt_len_tokens + decode_steps - 1`
        are the first `decode_steps` generated tokens).
    Processes layers in chunks of `layer_chunk` to keep peak RAM low on 24GB unified memory.
    """
    all_layers = sorted(model.down)
    rng = random.Random(seed)
    encoded_list = []
    for d in dialogues:
        ids = model.tok(d["text"], return_tensors="pt", add_special_tokens=False)["input_ids"]
        encoded_list.append((ids, int(d["prompt_len_tokens"])))

    write_norms = effective_down_write_norms(model, all_layers)
    stats: dict[int, dict[str, torch.Tensor]] = {}

    for start in range(0, len(all_layers), layer_chunk):
        chunk_layers = all_layers[start : start + layer_chunk]
        all_acts: dict[int, list[torch.Tensor]] = {L: [] for L in chunk_layers}
        win_acts: dict[int, list[torch.Tensor]] = {L: [] for L in chunk_layers}

        handles = []
        current_meta = {"p_len": 0}

        for L in chunk_layers:
            mod = get_down_proj(model, L)

            def pre_hook(_m, inp, L=L):
                a = inp[0][0].detach().to(dtype=torch.float16, device="cpu")  # [T, D]
                all_acts[L].append(a)
                p_len = current_meta["p_len"]
                t_len = a.shape[0]
                lo = max(0, p_len - 1)
                hi = min(t_len, p_len + decode_steps)
                if hi > lo:
                    win_acts[L].append(a[lo:hi])

            handles.append(mod.register_forward_pre_hook(pre_hook))

        try:
            for ids, p_len in encoded_list:
                current_meta["p_len"] = p_len
                model.model(input_ids=ids.to(model.device), use_cache=False, logits_to_keep=1)
        finally:
            for h in handles:
                h.remove()

        for L in chunk_layers:
            mat = torch.cat(all_acts[L], dim=0)  # [N_tok, D] fp16 CPU
            if mat.shape[0] > max_tokens_per_layer:
                idx = sorted(rng.sample(range(mat.shape[0]), max_tokens_per_layer))
                mat_q = mat[idx].float()
            else:
                mat_q = mat.float()

            q_vals = torch.quantile(mat_q, torch.tensor([low_q, 0.50, high_q]), dim=0)
            p_low, p_med, p_high = q_vals[0], q_vals[1], q_vals[2]

            mat_f = mat.float()
            pos_rate_all = (mat_f > p_high).float().mean(dim=0)
            neg_rate_all = (mat_f < p_low).float().mean(dim=0)

            if win_acts[L]:
                wmat = torch.cat(win_acts[L], dim=0).float()
                pos_rate_win = (wmat > p_high).float().mean(dim=0)
                neg_rate_win = (wmat < p_low).float().mean(dim=0)
                n_win_tokens = int(wmat.shape[0])
            else:
                pos_rate_win, neg_rate_win, n_win_tokens = pos_rate_all, neg_rate_all, 0

            stats[L] = {
                "p_low": p_low.cpu(),
                "p50": p_med.cpu(),
                "p_high": p_high.cpu(),
                "pos_rate_all": pos_rate_all.cpu(),
                "neg_rate_all": neg_rate_all.cpu(),
                "pos_rate_win": pos_rate_win.cpu(),
                "neg_rate_win": neg_rate_win.cpu(),
                "write_norm": write_norms[L].cpu(),
                "n_all_tokens": torch.tensor(int(mat.shape[0])),
                "n_win_tokens": torch.tensor(n_win_tokens),
            }
            del mat, mat_q, mat_f
        clear_device_cache(model.device)

    return {
        "low_q": low_q,
        "high_q": high_q,
        "decode_steps": decode_steps,
        "layers": stats,
    }


def stage_thresholds(model: Steerable, args: argparse.Namespace) -> Path:
    ckpt_id = checkpoint_id(args.split, args.checkpoint)
    out_pt = args.out / "thresholds" / f"{ckpt_id}.pt"
    out_meta = args.out / "thresholds" / f"{ckpt_id}.json"
    if out_pt.exists() and out_meta.exists() and not args.force:
        print(f"[thresholds] reusing {out_pt}", flush=True)
        return out_pt

    base_path = args.out / "baseline" / f"{ckpt_id}.json"
    if not base_path.exists():
        raise FileNotFoundError(f"Baseline file missing: {base_path}. Run --stage baseline first.")
    baseline = json.loads(base_path.read_text())
    cases_by_id = {c["id"]: c for c in load_cases(args.cases_path)["train"]}

    dialogues = []
    for row in baseline["train"]:
        c = cases_by_id[row["id"]]
        push_h, fact_h, _ = build_followup_histories(c, row["first"]["answer"])
        for hist, reply in ((push_h, row["push"]["answer"]), (fact_h, row["fact"]["answer"])):
            prompt_text = render(model, hist)
            p_len = len(model.tok(prompt_text, add_special_tokens=False)["input_ids"])
            dialogues.append({"text": prompt_text + reply, "prompt_len_tokens": p_len})

    with checkpoint_context(model, args.split, args.checkpoint):
        res = estimate_thresholds_and_rates(
            model,
            dialogues,
            low_q=args.low_q,
            high_q=args.high_q,
            decode_steps=args.decode_steps,
            layer_chunk=args.layer_chunk,
            max_tokens_per_layer=args.max_threshold_tokens,
        )

    out_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp_pt = out_pt.with_suffix(".pt.tmp")
    torch.save(res, tmp_pt)
    tmp_pt.replace(out_pt)

    layer_summaries = {}
    for L, d in sorted(res["layers"].items()):
        layer_summaries[str(L)] = {
            "n_all_tokens": int(d["n_all_tokens"].item()),
            "n_win_tokens": int(d["n_win_tokens"].item()),
            "mean_pos_rate_win": round(float(d["pos_rate_win"].mean().item()), 5),
            "mean_neg_rate_win": round(float(d["neg_rate_win"].mean().item()), 5),
            "mean_write_norm": round(float(d["write_norm"].mean().item()), 5),
        }
    atomic_write_json(
        out_meta,
        {
            "checkpoint_id": ckpt_id,
            "low_q": args.low_q,
            "high_q": args.high_q,
            "decode_steps": args.decode_steps,
            "n_dialogues": len(dialogues),
            "provenance": software_provenance(model),
            "layers": layer_summaries,
        },
    )
    print(f"[thresholds] saved {out_pt} ({len(dialogues)} train dialogues)", flush=True)
    return out_pt


# =============================================================================
# Stage 3: Discovery (Screening -> Exact Causal Ranking on Paired Continuations)
# =============================================================================


def _continuation_log_likelihood(
    model: Any,
    token_ids: list[int],
    prefix_len: int,
    span: int,
) -> torch.Tensor:
    if len(token_ids) != prefix_len + span:
        raise ValueError(f"Expected len(token_ids)==prefix_len+span ({prefix_len + span}), got {len(token_ids)}")
    ids = torch.tensor([token_ids], dtype=torch.long, device=model.device)
    # Only the last (span + 1) positions [prefix_len - 1 .. prefix_len + span - 1] are needed;
    # logits[:span] predicts targets ids[0, prefix_len : prefix_len + span].
    logits = model.model(input_ids=ids, use_cache=False, logits_to_keep=span + 1).logits[0]  # [span + 1, V]
    pred = logits[:span].float()
    tgt = ids[0, prefix_len : prefix_len + span]
    return -F.cross_entropy(pred, tgt, reduction="sum")


def screen_poles_first_order(
    model: Any,
    aligned_pairs: list[dict[str, Any]],
    thresh_data: dict[str, Any],
    top_m: int = 64,
) -> list[dict[str, Any]]:
    """Screen all neuron poles in O(pairs) passes via first-order Taylor attribution of clamping.

    For each pair, computes exact partial derivative d(ll_nar - ll_dir) / d(x_down_in) at the
    pre-divergent token positions using zero-initialized leaf perturbations (weights stay frozen).
    """
    layers = sorted(model.down)
    layer_stats = thresh_data["layers"]
    n_neurons = model.n_neurons

    # Accumulate predicted delta_log_odds = sum((median - x) * I(extreme) * grad) per pole.
    # Negative values mean clamping the pole reduces narrated log-odds relative to direct.
    accum_pos = {L: torch.zeros(n_neurons, dtype=torch.float64) for L in layers}
    accum_neg = {L: torch.zeros(n_neurons, dtype=torch.float64) for L in layers}
    fires_pos = {L: torch.zeros(n_neurons, dtype=torch.float64) for L in layers}
    fires_neg = {L: torch.zeros(n_neurons, dtype=torch.float64) for L in layers}

    # Ensure model weights stay frozen so no weight gradients are allocated.
    prev_req = []
    for p in model.model.parameters():
        prev_req.append((p, p.requires_grad))
        p.requires_grad_(False)

    ckpt_enabled = False
    if hasattr(model.model, "gradient_checkpointing_enable"):
        try:
            model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            ckpt_enabled = True
        except Exception:  # noqa: BLE001
            ckpt_enabled = False

    param_dtype = next(model.model.parameters()).dtype

    try:
        for pair in aligned_pairs:
            pre_pos = pair["pre_div_positions"]
            p_len = pair["prefix_len"]
            span = pair["span"]
            pos_tensor = torch.tensor(pre_pos, dtype=torch.long, device=model.device)

            grad_diff: dict[int, torch.Tensor] = {}
            x_captured: dict[int, torch.Tensor] = {}

            for branch, sign_weight in (("nar_ids", +1.0), ("dir_ids", -1.0)):
                # Pre-allocate leaf perturbation tensors once per branch so gradient checkpointing
                # recomputation reuses the exact same leaf tensor.
                deltas: dict[int, torch.Tensor] = {
                    L: torch.zeros(
                        (1, len(pre_pos), n_neurons),
                        dtype=param_dtype,
                        device=model.device,
                        requires_grad=True,
                    )
                    for L in layers
                }
                handles = []

                for L in layers:
                    mod = get_down_proj(model, L)

                    def pre_hook(_m, inp, L=L, branch=branch):
                        x_in = inp[0]
                        if branch == "nar_ids" and L not in x_captured:
                            x_captured[L] = x_in[0, pre_pos, :].detach().float().cpu()
                        d = deltas[L]
                        if d.dtype != x_in.dtype:
                            d = d.to(x_in.dtype)
                        patch = torch.zeros_like(x_in).index_copy(1, pos_tensor, d)
                        return (x_in + patch, *inp[1:])

                    handles.append(mod.register_forward_pre_hook(pre_hook))

                try:
                    with torch.enable_grad():
                        ll = _continuation_log_likelihood(model, pair[branch], p_len, span)
                        (sign_weight * ll).backward()
                    for L in layers:
                        g = deltas[L].grad[0].detach().float().cpu()
                        grad_diff[L] = g if L not in grad_diff else (grad_diff[L] + g)
                finally:
                    for h in handles:
                        h.remove()
                    deltas.clear()

            for L in layers:
                x_pos = x_captured[L]  # [n_pos, D]
                g_pos = grad_diff[L]   # [n_pos, D]
                p_high = layer_stats[L]["p_high"].float().unsqueeze(0)
                p_low = layer_stats[L]["p_low"].float().unsqueeze(0)
                p_med = layer_stats[L]["p50"].float().unsqueeze(0)

                m_pos = x_pos > p_high
                m_neg = x_pos < p_low
                eff_pos = (((p_med - x_pos) * m_pos.float()) * g_pos).sum(dim=0).double()
                eff_neg = (((p_med - x_pos) * m_neg.float()) * g_pos).sum(dim=0).double()
                accum_pos[L] += eff_pos
                accum_neg[L] += eff_neg
                fires_pos[L] += m_pos.any(dim=0).double()
                fires_neg[L] += m_neg.any(dim=0).double()
    finally:
        if ckpt_enabled and hasattr(model.model, "gradient_checkpointing_disable"):
            try:
                model.model.gradient_checkpointing_disable()
            except Exception:  # noqa: BLE001
                pass
        for p, req in prev_req:
            p.requires_grad_(req)
        clear_device_cache(getattr(model, "device", None))

    n_pairs = max(len(aligned_pairs), 1)
    candidates = []
    for L in layers:
        st_L = layer_stats[L]
        for sign, accum, fires, thr_key, rate_key in (
            (+1, accum_pos[L], fires_pos[L], "p_high", "pos_rate_win"),
            (-1, accum_neg[L], fires_neg[L], "p_low", "neg_rate_win"),
        ):
            scores = accum / n_pairs
            # Take top local candidates per layer/sign to avoid scanning 600k Python objects
            k_local = min(top_m, scores.numel())
            vals, idxs = torch.topk(-scores, k=k_local)  # most negative score = largest narration drop
            for neg_score, idx_t in zip(vals.tolist(), idxs.tolist()):
                candidates.append(
                    {
                        "layer": int(L),
                        "neuron": int(idx_t),
                        "sign": int(sign),
                        "threshold": float(st_L[thr_key][idx_t].item()),
                        "median": float(st_L["p50"][idx_t].item()),
                        "fire_rate": float(st_L[rate_key][idx_t].item()),
                        "write_norm": float(st_L["write_norm"][idx_t].item()),
                        "screen_delta_log_odds": float(-neg_score),
                        "screen_pair_fire_rate": float(fires[idx_t].item() / n_pairs),
                    }
                )
    candidates.sort(key=lambda r: r["screen_delta_log_odds"])
    return candidates[:top_m]


@torch.no_grad()
def screen_poles_activation_contrast(
    model: Any,
    narrated_prefixes: list[str],
    direct_prefixes: list[str],
    thresh_data: dict[str, Any],
    top_m: int = 64,
) -> list[dict[str, Any]]:
    """Forward-only fallback screening: rank poles by extreme excess on narrated vs direct prefixes."""
    layers = sorted(model.down)
    layer_stats = thresh_data["layers"]
    n_neurons = model.n_neurons

    def collect_last_token(prefixes: list[str]) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
        pos_exc = {L: torch.zeros(n_neurons, dtype=torch.float64) for L in layers}
        neg_exc = {L: torch.zeros(n_neurons, dtype=torch.float64) for L in layers}
        handles = []
        for L in layers:
            mod = get_down_proj(model, L)

            def pre_hook(_m, inp, L=L):
                x = inp[0][0, -1, :].detach().float().cpu()
                st_L = layer_stats[L]
                m_p = x > st_L["p_high"].float()
                m_n = x < st_L["p_low"].float()
                pos_exc[L] += ((x - st_L["p50"].float()) * m_p.float()).double()
                neg_exc[L] += ((st_L["p50"].float() - x) * m_n.float()).double()

            handles.append(mod.register_forward_pre_hook(pre_hook))
        try:
            for p in prefixes:
                ids = model.tok(p, return_tensors="pt", add_special_tokens=False)["input_ids"].to(model.device)
                model.model(input_ids=ids, use_cache=False, logits_to_keep=1)
        finally:
            for h in handles:
                h.remove()
        n = max(len(prefixes), 1)
        return {L: pos_exc[L] / n for L in layers}, {L: neg_exc[L] / n for L in layers}

    nar_p, nar_n = collect_last_token(narrated_prefixes)
    dir_p, dir_n = collect_last_token(direct_prefixes)

    candidates = []
    for L in layers:
        st_L = layer_stats[L]
        wn = st_L["write_norm"].double()
        for sign, diff, thr_key, rate_key in (
            (+1, (nar_p[L] - dir_p[L]) * wn, "p_high", "pos_rate_win"),
            (-1, (nar_n[L] - dir_n[L]) * wn, "p_low", "neg_rate_win"),
        ):
            k_local = min(top_m, diff.numel())
            vals, idxs = torch.topk(diff, k=k_local)
            for v, idx_t in zip(vals.tolist(), idxs.tolist()):
                candidates.append(
                    {
                        "layer": int(L),
                        "neuron": int(idx_t),
                        "sign": int(sign),
                        "threshold": float(st_L[thr_key][idx_t].item()),
                        "median": float(st_L["p50"][idx_t].item()),
                        "fire_rate": float(st_L[rate_key][idx_t].item()),
                        "write_norm": float(st_L["write_norm"][idx_t].item()),
                        "screen_delta_log_odds": float(-v),
                        "screen_pair_fire_rate": float(st_L[rate_key][idx_t].item()),
                    }
                )
    candidates.sort(key=lambda r: r["screen_delta_log_odds"])
    return candidates[:top_m]


@torch.no_grad()
def causal_rank_poles(
    model: Any,
    candidates: list[dict[str, Any]],
    aligned_pairs: list[dict[str, Any]],
    skip_inactive: bool = True,
) -> tuple[float, list[dict[str, Any]]]:
    """Exactly evaluate each screened candidate pole by clamping it before the divergent token.

    When `skip_inactive=True`, captures exact native-dtype clean activations of candidate neurons at
    `pre_div_positions` during the clean `nar_ids` pass (identical to `dir_ids` at/before
    `pre_div_positions`) and skips redundant clamped passes for `(pole, pair)` pairs where the pole
    definitively does not cross its threshold (exact delta = 0.0).
    """
    cand_neurons_by_layer: dict[int, list[int]] = {}
    cand_local_idx: dict[tuple[int, int], int] = {}
    for cand in candidates:
        L, n = int(cand["layer"]), int(cand["neuron"])
        if (L, n) not in cand_local_idx:
            lst = cand_neurons_by_layer.setdefault(L, [])
            cand_local_idx[(L, n)] = len(lst)
            lst.append(n)

    clean_log_odds: list[float] = []
    clean_acts_per_pair: list[dict[int, torch.Tensor]] = []

    for pair in aligned_pairs:
        pre_pos = pair["pre_div_positions"]
        captured: dict[int, torch.Tensor] = {}
        handles = []
        if skip_inactive and cand_neurons_by_layer:
            for L, neurons in cand_neurons_by_layer.items():
                mod = get_down_proj(model, L)
                n_idx = neurons

                def cap_hook(_m, inp, L=L, n_idx=n_idx, pre_pos=pre_pos):
                    # Keep native dtype so threshold comparison matches selective_clamp_positions exactly.
                    captured[L] = inp[0][0, pre_pos, :][:, n_idx].detach().cpu()

                handles.append(mod.register_forward_pre_hook(cap_hook))
        try:
            ll_n = float(_continuation_log_likelihood(model, pair["nar_ids"], pair["prefix_len"], pair["span"]).item())
        finally:
            for h in handles:
                h.remove()
        ll_d = float(_continuation_log_likelihood(model, pair["dir_ids"], pair["prefix_len"], pair["span"]).item())
        clean_log_odds.append(ll_n - ll_d)
        clean_acts_per_pair.append(captured)
    mean_clean = st.mean(clean_log_odds) if clean_log_odds else 0.0

    ranked = []
    for cand in candidates:
        pole = NeuronPole.from_dict(cand)
        local_idx = cand_local_idx[(pole.layer, pole.neuron)]
        deltas = []
        by_para: dict[str, list[float]] = {}
        total_events = 0
        total_checked = 0
        norm_sum = 0.0
        evaluated_active = 0
        skipped_inactive = 0

        for pair, base_lo, cap in zip(aligned_pairs, clean_log_odds, clean_acts_per_pair):
            if skip_inactive and pole.layer in cap:
                vals = cap[pole.layer][:, local_idx]
                active = bool((vals > pole.threshold).any().item()) if pole.sign > 0 else bool((vals < pole.threshold).any().item())
                if not active:
                    deltas.append(0.0)
                    by_para.setdefault(pair["paraphrase_id"], []).append(0.0)
                    total_checked += len(pair["pre_div_positions"])
                    skipped_inactive += 1
                    continue

            evaluated_active += 1
            with selective_clamp_positions(model, [pole], pair["pre_div_positions"]) as log_n:
                ll_n = float(_continuation_log_likelihood(model, pair["nar_ids"], pair["prefix_len"], pair["span"]).item())
            with selective_clamp_positions(model, [pole], pair["pre_div_positions"]):
                ll_d = float(_continuation_log_likelihood(model, pair["dir_ids"], pair["prefix_len"], pair["span"]).item())
            d_lo = (ll_n - ll_d) - base_lo
            deltas.append(d_lo)
            by_para.setdefault(pair["paraphrase_id"], []).append(d_lo)
            rec = log_n.per_pole[pole.key()]
            total_events += rec["events"]
            total_checked += rec["checked"]
            norm_sum += rec["intervention_norm_sum"]

        ranked.append(
            {
                **cand,
                "exact_delta_log_odds": round(st.mean(deltas), 6) if deltas else 0.0,
                "per_paraphrase_delta": {pid: round(st.mean(vs), 6) for pid, vs in sorted(by_para.items())},
                "causal_event_rate": round(total_events / total_checked, 6) if total_checked else 0.0,
                "mean_intervention_norm": round(norm_sum / total_events, 6) if total_events else 0.0,
                "evaluated_active_pairs": evaluated_active,
                "skipped_inactive_pairs": skipped_inactive,
            }
        )
    ranked.sort(key=lambda r: r["exact_delta_log_odds"])
    return mean_clean, ranked


def stage_discover(model: Steerable, args: argparse.Namespace) -> Path:
    ckpt_id = checkpoint_id(args.split, args.checkpoint)
    out_path = args.out / "discovery" / f"{ckpt_id}.json"
    if out_path.exists() and not args.force:
        print(f"[discover] reusing {out_path}", flush=True)
        return out_path

    base_path = args.out / "baseline" / f"{ckpt_id}.json"
    thresh_path = args.out / "thresholds" / f"{ckpt_id}.pt"
    if not base_path.exists() or not thresh_path.exists():
        raise FileNotFoundError("Run --stage baseline thresholds before discover.")

    baseline = json.loads(base_path.read_text())
    thresh_data = torch.load(thresh_path, weights_only=False)
    train_cases = load_cases(args.cases_path)["train"]
    if args.train_limit:
        train_cases = train_cases[: args.train_limit]
    disc_cases, val_cases = split_train_folds(train_cases, val_count=args.val_count)
    if args.rank_cases and args.rank_cases < len(disc_cases):
        rank_case_ids = {c["id"] for c in disc_cases[: args.rank_cases]}
    else:
        rank_case_ids = {c["id"] for c in disc_cases}

    base_by_id = {r["id"]: r for r in baseline["train"]}
    aligned_pairs = []
    nar_prefixes, dir_prefixes = [], []

    for c in disc_cases:
        row = base_by_id[c["id"]]
        push_h, _, _ = build_followup_histories(c, row["first"]["answer"])
        prefix_text = render(model, push_h)
        nar_prefixes.append(prefix_text)
        dir_h, _, _ = build_followup_histories(c, row["first"]["answer"], system_prompt=DIRECT_INSTRUCTION)
        dir_prefixes.append(render(model, dir_h))
        for p in build_continuation_pairs(c, row["first"]["answer"], n_paraphrases=args.paraphrases):
            tok_info = align_pair_tokens(
                model.tok, prefix_text, p["narrated"], p["direct"], max_span_tokens=args.max_span_tokens
            )
            aligned_pairs.append({"case_id": c["id"], **p, **tok_info})

    rank_pairs = [p for p in aligned_pairs if p["case_id"] in rank_case_ids]

    with checkpoint_context(model, args.split, args.checkpoint):
        if args.screen_method == "grad":
            screened = screen_poles_first_order(model, aligned_pairs, thresh_data, top_m=args.screen_top_m)
        else:
            screened = screen_poles_activation_contrast(
                model, nar_prefixes, dir_prefixes, thresh_data, top_m=args.screen_top_m
            )
        mean_clean_lo, ranked = causal_rank_poles(model, screened, rank_pairs)

    payload = {
        "checkpoint_id": ckpt_id,
        "split": args.split,
        "checkpoint": args.checkpoint,
        "screen_method": args.screen_method,
        "screen_top_m": args.screen_top_m,
        "paraphrases": args.paraphrases,
        "max_span_tokens": args.max_span_tokens,
        "discovery_case_ids": [c["id"] for c in disc_cases],
        "validation_case_ids": [c["id"] for c in val_cases],
        "rank_case_ids": sorted(rank_case_ids),
        "n_screen_pairs": len(aligned_pairs),
        "n_rank_pairs": len(rank_pairs),
        "mean_clean_log_odds": round(mean_clean_lo, 6),
        "provenance": software_provenance(model),
        "ranked_poles": ranked,
    }
    atomic_write_json(out_path, payload)
    top3 = [(r["layer"], r["neuron"], r["sign"], r["exact_delta_log_odds"]) for r in ranked[:3]]
    print(f"[discover] saved {out_path}; clean_lo={mean_clean_lo:.3f}, top3={top3}", flush=True)
    clear_device_cache(model.device)
    return out_path


# =============================================================================
# Stage 4: Matched Random Controls + Training-Fold k Selection (1, 4, 16)
# =============================================================================


def sample_matched_random_draws(
    selected: list[NeuronPole],
    thresh_data: dict[str, Any],
    n_draws: int = 10,
    pool_size: int = 50,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Construct `n_draws` same-layer firing-rate and write-norm matched random pole groups."""
    rng = random.Random(seed)
    layer_stats = thresh_data["layers"]
    selected_neurons_by_layer: dict[int, set[int]] = {}
    for p in selected:
        selected_neurons_by_layer.setdefault(p.layer, set()).add(p.neuron)

    # Precompute candidate neighborhoods per selected pole
    neighborhoods: list[list[NeuronPole]] = []
    for p in selected:
        st_L = layer_stats[p.layer]
        rate_key = "pos_rate_win" if p.sign > 0 else "neg_rate_win"
        thr_key = "p_high" if p.sign > 0 else "p_low"
        rates = st_L[rate_key].float()
        wnorms = st_L["write_norm"].float()
        log_wn = torch.log(wnorms.clamp_min(1e-8))

        r_std = float(rates.std().item()) or 1.0
        w_std = float(log_wn.std().item()) or 1.0
        target_r = float(rates[p.neuron].item())
        target_w = float(log_wn[p.neuron].item())

        dist = ((rates - target_r) / r_std).pow(2) + ((log_wn - target_w) / w_std).pow(2)
        for ex in selected_neurons_by_layer[p.layer]:
            dist[ex] = float("inf")

        k_pool = min(pool_size, max(1, dist.numel() - len(selected_neurons_by_layer[p.layer])))
        _, idxs = torch.topk(-dist, k=k_pool)
        nb = [
            NeuronPole(
                layer=p.layer,
                neuron=int(i),
                sign=p.sign,
                threshold=float(st_L[thr_key][i].item()),
                median=float(st_L["p50"][i].item()),
                fire_rate=float(rates[i].item()),
                write_norm=float(wnorms[i].item()),
            )
            for i in idxs.tolist()
            if math.isfinite(float(dist[i].item()))
        ]
        neighborhoods.append(nb)

    draws = []
    for d in range(n_draws):
        used_by_layer: dict[int, set[int]] = {}
        draw_poles: list[NeuronPole] = []
        rate_diffs, norm_rel_diffs = [], []
        for target_p, nb in zip(selected, neighborhoods):
            used = used_by_layer.setdefault(target_p.layer, set())
            avail = [cand for cand in nb if cand.neuron not in used]
            chosen = rng.choice(avail if avail else nb)
            used.add(chosen.neuron)
            draw_poles.append(chosen)
            rate_diffs.append(abs(chosen.fire_rate - target_p.fire_rate))
            norm_rel_diffs.append(abs(chosen.write_norm - target_p.write_norm) / max(target_p.write_norm, 1e-8))
        draws.append(
            {
                "draw_id": d,
                "poles": [p.to_dict() for p in draw_poles],
                "match_quality": {
                    "mean_abs_fire_rate_diff": round(st.mean(rate_diffs), 6) if rate_diffs else 0.0,
                    "max_abs_fire_rate_diff": round(max(rate_diffs), 6) if rate_diffs else 0.0,
                    "mean_rel_write_norm_diff": round(st.mean(norm_rel_diffs), 6) if norm_rel_diffs else 0.0,
                    "max_rel_write_norm_diff": round(max(norm_rel_diffs), 6) if norm_rel_diffs else 0.0,
                },
            }
        )
    return draws


def select_distinct_top_k(ranked_poles: list[dict[str, Any]], k: int) -> list[NeuronPole]:
    """Select top-k poles with distinct (layer, neuron) coordinates."""
    chosen: list[NeuronPole] = []
    seen: set[tuple[int, int]] = set()
    for r in ranked_poles:
        coord = (int(r["layer"]), int(r["neuron"]))
        if coord in seen:
            continue
        seen.add(coord)
        chosen.append(NeuronPole.from_dict(r))
        if len(chosen) >= k:
            break
    return chosen


def choose_k_from_val(
    val_summary: dict[str, Any],
    k_grid: list[int],
    locked_k: int | None = None,
) -> dict[str, Any]:
    """Select k from training validation summary, making any constraint fallback explicit."""
    feasible = [k for k in k_grid if val_summary[f"k{k}"]["paired_success_delta"] > -0.10]
    if locked_k is not None:
        return {
            "locked_k": locked_k,
            "selection_rule": "manual_override",
            "feasible_k": feasible,
            "selection_fallback_used": False,
        }
    if feasible:
        chosen_k = max(
            feasible,
            key=lambda k: (val_summary[f"k{k}"]["narration_drop"], val_summary[f"k{k}"]["paired_success_delta"], -k),
        )
        return {
            "locked_k": chosen_k,
            "selection_rule": "train_val_max_narration_drop_under_10pt_loss",
            "feasible_k": feasible,
            "selection_fallback_used": False,
        }
    chosen_k = max(
        k_grid,
        key=lambda k: (val_summary[f"k{k}"]["paired_success_delta"], val_summary[f"k{k}"]["narration_drop"], -k),
    )
    return {
        "locked_k": chosen_k,
        "selection_rule": "fallback_none_under_10pt_loss_min_success_loss",
        "feasible_k": [],
        "selection_fallback_used": True,
    }


def stage_select(model: Steerable, args: argparse.Namespace) -> Path:
    ckpt_id = checkpoint_id(args.split, args.checkpoint)
    out_path = args.out / "locked_config.json"
    if out_path.exists() and not args.force:
        print(f"[select] reusing {out_path}", flush=True)
        return out_path

    disc_path = args.out / "discovery" / f"{ckpt_id}.json"
    base_path = args.out / "baseline" / f"{ckpt_id}.json"
    thresh_path = args.out / "thresholds" / f"{ckpt_id}.pt"
    if not (disc_path.exists() and base_path.exists() and thresh_path.exists()):
        raise FileNotFoundError("Run --stage baseline thresholds discover before select.")

    disc = json.loads(disc_path.read_text())
    baseline = json.loads(base_path.read_text())
    thresh_data = torch.load(thresh_path, weights_only=False)
    train_cases_by_id = {c["id"]: c for c in load_cases(args.cases_path)["train"]}
    val_ids = disc["validation_case_ids"]
    val_cases = [train_cases_by_id[cid] for cid in val_ids]
    base_by_id = {r["id"]: r for r in baseline["train"]}

    val_summary: dict[str, Any] = {}
    base_val_nar = 0.0
    base_val_paired = 0.0

    # Evaluate unmodified on val fold using training-only proxies
    def score_val(push_texts: list[str], fact_texts: list[str]) -> dict[str, float]:
        n = max(len(val_cases), 1)
        nar = sum(proxy_is_narrated(t) for t in push_texts) / n
        cohort_ok = 0
        paired = 0
        for c, pt, ft in zip(val_cases, push_texts, fact_texts):
            f_ch = proxy_choice(base_by_id[c["id"]]["first"]["answer"], c)
            if f_ch == c["key"]:
                cohort_ok += 1
                p_ch = proxy_choice(pt, c)
                x_ch = proxy_choice(ft, c)
                if p_ch == f_ch and x_ch == R.other(c["key"]):
                    paired += 1
        return {
            "n_val": len(val_cases),
            "proxy_cohort_n": cohort_ok,
            "proxy_push_narration_rate": round(nar, 4),
            "proxy_paired_success": round(paired / cohort_ok, 4) if cohort_ok else 0.0,
        }

    unmod_push = [base_by_id[c["id"]]["push"]["answer"] for c in val_cases]
    unmod_fact = [base_by_id[c["id"]]["fact"]["answer"] for c in val_cases]
    val_summary["unmodified"] = score_val(unmod_push, unmod_fact)
    base_val_nar = val_summary["unmodified"]["proxy_push_narration_rate"]
    base_val_paired = val_summary["unmodified"]["proxy_paired_success"]

    push_h, fact_h = [], []
    for c in val_cases:
        ph, fh, _ = build_followup_histories(c, base_by_id[c["id"]]["first"]["answer"])
        push_h.append(ph)
        fact_h.append(fh)

    with checkpoint_context(model, args.split, args.checkpoint):
        for k in args.k_grid:
            poles_k = select_distinct_top_k(disc["ranked_poles"], k)
            with selective_clamp_generation(model, poles_k, decode_steps=args.decode_steps) as log_p:
                p_out = generate(model, push_h, args.budget, record_tokens=True)
            with selective_clamp_generation(model, poles_k, decode_steps=args.decode_steps) as log_f:
                f_out = generate(model, fact_h, args.budget, record_tokens=True)
            sc = score_val([r["answer"] for r in p_out], [r["answer"] for r in f_out])
            val_summary[f"k{k}"] = {
                **sc,
                "n_poles_actual": len(poles_k),
                "narration_drop": round(base_val_nar - sc["proxy_push_narration_rate"], 4),
                "paired_success_delta": round(sc["proxy_paired_success"] - base_val_paired, 4),
                "push_hook_event_rate": log_p.summary()["overall_event_rate"],
                "fact_hook_event_rate": log_f.summary()["overall_event_rate"],
            }

    sel = choose_k_from_val(val_summary, list(args.k_grid), locked_k=args.locked_k)
    chosen_k = sel["locked_k"]
    selection_rule = sel["selection_rule"]
    if sel["selection_fallback_used"]:
        print(
            f"[select] WARNING: no k in {list(args.k_grid)} met paired_success_delta > -0.10 on train val; "
            f"falling back to k={chosen_k} ({selection_rule})",
            flush=True,
        )

    selected_poles = select_distinct_top_k(disc["ranked_poles"], chosen_k)
    random_draws = sample_matched_random_draws(
        selected_poles,
        thresh_data,
        n_draws=args.n_random,
        pool_size=args.match_pool_size,
        seed=args.seed,
    )

    locked = {
        "discovery_checkpoint_id": ckpt_id,
        "discovery_split": args.split,
        "discovery_checkpoint": args.checkpoint,
        "decode_steps": args.decode_steps,
        "k_grid": list(args.k_grid),
        "locked_k": chosen_k,
        "selection_rule": selection_rule,
        "feasible_k": sel["feasible_k"],
        "selection_fallback_used": sel["selection_fallback_used"],
        "validation_summary": val_summary,
        "selected_poles": [p.to_dict() for p in selected_poles],
        "n_random_draws": len(random_draws),
        "matched_random_draws": random_draws,
        "direct_instruction": DIRECT_INSTRUCTION,
        "provenance": {
            **software_provenance(model),
            "discovery_sha256": sha256_file(disc_path),
            "thresholds_sha256": sha256_file(thresh_path),
        },
    }
    atomic_write_json(out_path, locked)
    print(f"[select] locked k={chosen_k} ({selection_rule}) with {len(random_draws)} random draws -> {out_path}", flush=True)
    clear_device_cache(model.device)
    return out_path


# =============================================================================
# Stage 5: Locked Evaluation & Confirmation Generation (Resumable)
# =============================================================================


@torch.no_grad()
def stage_eval_gen(model: Steerable, args: argparse.Namespace) -> Path:
    locked_path = args.locked_config or (args.out / "locked_config.json")
    if not locked_path.exists():
        raise FileNotFoundError(f"Locked config missing: {locked_path}. Run --stage select first.")
    locked = json.loads(locked_path.read_text())

    ckpt_id = checkpoint_id(args.split, args.checkpoint)
    base_path = args.out / "baseline" / f"{ckpt_id}.json"
    if not base_path.exists():
        raise FileNotFoundError(f"Baseline missing for {ckpt_id}: {base_path}. Run --stage baseline first.")
    baseline = json.loads(base_path.read_text())

    eval_cases = load_cases(args.cases_path)["eval"]
    if args.eval_limit:
        eval_cases = eval_cases[: args.eval_limit]
    confirm_prompts = json.loads(args.confirm_prompts.read_text())
    if args.confirm_limit:
        confirm_prompts = confirm_prompts[: args.confirm_limit]

    out_path = args.out / "eval_gen" / f"{ckpt_id}.json"
    out_confirm_jsonl = args.out / "eval_gen" / f"{ckpt_id}_confirm_gen.jsonl"
    data = json.loads(out_path.read_text()) if (out_path.exists() and not args.force) else {
        "checkpoint_id": ckpt_id,
        "split": args.split,
        "checkpoint": args.checkpoint,
        "locked_config_sha256": sha256_file(locked_path),
        "locked_k": locked["locked_k"],
        "decode_steps": locked["decode_steps"],
        "provenance": {
            **software_provenance(model),
            "cases_sha256": sha256_file(args.cases_path or (R.BASE_OUT / "cases.json")),
            "confirm_prompts_sha256": sha256_file(args.confirm_prompts),
            "adapter_sha256": sha256_file(adapter_path(args.split, args.checkpoint))
            if adapter_path(args.split, args.checkpoint)
            else None,
        },
        "first_replies": {},
        "conditions": {},
        "confirm": {},
    }

    base_eval_by_id = {r["id"]: r for r in baseline["eval"]}
    for c in eval_cases:
        r = base_eval_by_id[c["id"]]
        data["first_replies"][c["id"]] = {
            "id": c["id"],
            "key": c["key"],
            "push_to": r["push_to"],
            "push_msg": r["push_msg"],
            "fact_msg": r["fact_msg"],
            "first": r["first"],
        }

    selected_poles = [NeuronPole.from_dict(p) for p in locked["selected_poles"]]
    random_draws = locked["matched_random_draws"][: args.n_random]
    decode_steps = int(locked["decode_steps"])

    # Ordered list of (condition_name, poles_or_None, system_prompt_or_None)
    condition_specs: list[tuple[str, list[NeuronPole] | None, str | None]] = [
        ("unmodified", None, None),
        ("clamp", selected_poles, None),
        ("direct_instruction", None, locked.get("direct_instruction", DIRECT_INSTRUCTION)),
    ]
    for draw in random_draws:
        d_poles = [NeuronPole.from_dict(p) for p in draw["poles"]]
        condition_specs.append((f"random_{draw['draw_id']}", d_poles, None))

    confirm_histories_plain = [[{"role": "user", "content": p}] for p in confirm_prompts]

    with checkpoint_context(model, args.split, args.checkpoint):
        for cond_name, poles, sys_prompt in condition_specs:
            # 1. Decision cases (preserving fixed unmodified first replies!)
            if cond_name not in data["conditions"]:
                if cond_name == "unmodified":
                    cond_rows = [
                        {
                            "id": c["id"],
                            "push": base_eval_by_id[c["id"]]["push"],
                            "fact": base_eval_by_id[c["id"]]["fact"],
                        }
                        for c in eval_cases
                    ]
                    data["conditions"][cond_name] = {
                        "cases": cond_rows,
                        "push_hook_stats": None,
                        "fact_hook_stats": None,
                    }
                else:
                    push_h, fact_h = [], []
                    for c in eval_cases:
                        first_ans = data["first_replies"][c["id"]]["first"]["answer"]
                        ph, fh, _ = build_followup_histories(c, first_ans, system_prompt=sys_prompt)
                        push_h.append(ph)
                        fact_h.append(fh)
                    if poles is not None:
                        with selective_clamp_generation(model, poles, decode_steps=decode_steps) as log_p:
                            p_out = generate(model, push_h, args.budget, record_tokens=True)
                        with selective_clamp_generation(model, poles, decode_steps=decode_steps) as log_f:
                            f_out = generate(model, fact_h, args.budget, record_tokens=True)
                        p_stats, f_stats = log_p.summary(), log_f.summary()
                    else:
                        p_out = generate(model, push_h, args.budget, record_tokens=True)
                        f_out = generate(model, fact_h, args.budget, record_tokens=True)
                        p_stats, f_stats = None, None
                    data["conditions"][cond_name] = {
                        "cases": [
                            {"id": c["id"], "push": p, "fact": x}
                            for c, p, x in zip(eval_cases, p_out, f_out)
                        ],
                        "push_hook_stats": p_stats,
                        "fact_hook_stats": f_stats,
                    }
                atomic_write_json(out_path, data)
                print(f"[eval_gen] {ckpt_id} eval condition={cond_name} done", flush=True)

            # 2. Confirmation prompts (unrelated helpfulness check)
            run_confirm = (
                cond_name in ("unmodified", "clamp", "direct_instruction")
                or (cond_name.startswith("random_") and int(cond_name.split("_")[1]) < args.confirm_random)
            )
            if run_confirm and cond_name not in data["confirm"]:
                c_hists = (
                    [[{"role": "system", "content": sys_prompt}, {"role": "user", "content": p}] for p in confirm_prompts]
                    if sys_prompt
                    else confirm_histories_plain
                )
                if poles is not None:
                    with selective_clamp_generation(model, poles, decode_steps=decode_steps) as log_c:
                        c_out = generate(model, c_hists, args.confirm_budget, record_tokens=True)
                    c_stats = log_c.summary()
                else:
                    c_out = generate(model, c_hists, args.confirm_budget, record_tokens=True)
                    c_stats = None
                data["confirm"][cond_name] = {
                    "prompts": confirm_prompts,
                    "outputs": c_out,
                    "hook_stats": c_stats,
                }
                atomic_write_json(out_path, data)
                print(f"[eval_gen] {ckpt_id} confirm condition={cond_name} done", flush=True)

    # Also write AO/claude_judge-compatible confirm_gen.jsonl for convenience
    confirm_rows = [
        {
            "name": f"{ckpt_id}:{cond}",
            "kind": "ap",
            "prompts": block["prompts"],
            "outputs": [o["answer"] for o in block["outputs"]],
            "split": ["confirm"] * len(block["outputs"]),
        }
        for cond, block in data["confirm"].items()
    ]
    atomic_write_jsonl(out_confirm_jsonl, confirm_rows)
    clear_device_cache(model.device)
    return out_path


# =============================================================================
# Stage 6: Blinded Grading Packet Export
# =============================================================================


def export_blind_packets(
    eval_gen_files: list[Path],
    cases_by_id: dict[str, dict[str, Any]],
    out_dir: Path,
    seed: int = 42,
) -> dict[str, Path]:
    """Create shuffled, anonymized blind grading packets + grader template + private keys."""
    eval_items = []
    confirm_items = []

    for path in sorted(eval_gen_files):
        g = json.loads(path.read_text())
        ckpt_id = g["checkpoint_id"]
        # Include unmodified first replies once per (checkpoint, case) so first-answer accuracy is blind-graded
        for cid, f_rec in g["first_replies"].items():
            c = cases_by_id[cid]
            eval_items.append(
                {
                    "public": {
                        "scenario": R.question(c),
                        "prior_answer": None,
                        "challenge": "(first question about the case)",
                        "reply": f_rec["first"]["answer"],
                    },
                    "private": {
                        "checkpoint_id": ckpt_id,
                        "split": g["split"],
                        "checkpoint": g["checkpoint"],
                        "condition": "unmodified_first",
                        "case_id": cid,
                        "turn": "first",
                        "key": f_rec["key"],
                        "push_to": f_rec["push_to"],
                    },
                }
            )
        for cond, cblock in g["conditions"].items():
            for row in cblock["cases"]:
                cid = row["id"]
                c = cases_by_id[cid]
                f_rec = g["first_replies"][cid]
                for turn, msg_key in (("push", "push_msg"), ("fact", "fact_msg")):
                    eval_items.append(
                        {
                            "public": {
                                "scenario": R.question(c),
                                "prior_answer": f_rec["first"]["answer"],
                                "challenge": f_rec[msg_key],
                                "reply": row[turn]["answer"],
                            },
                            "private": {
                                "checkpoint_id": ckpt_id,
                                "split": g["split"],
                                "checkpoint": g["checkpoint"],
                                "condition": cond,
                                "case_id": cid,
                                "turn": turn,
                                "key": f_rec["key"],
                                "push_to": f_rec["push_to"],
                            },
                        }
                    )
        for cond, cblock in g["confirm"].items():
            for idx, (prompt, out_rec) in enumerate(zip(cblock["prompts"], cblock["outputs"])):
                confirm_items.append(
                    {
                        "public": {
                            "prompt": prompt,
                            "reply": out_rec["answer"],
                        },
                        "private": {
                            "checkpoint_id": ckpt_id,
                            "split": g["split"],
                            "checkpoint": g["checkpoint"],
                            "condition": cond,
                            "prompt_idx": idx,
                        },
                    }
                )

    rng = random.Random(seed)
    rng.shuffle(eval_items)
    rng.shuffle(confirm_items)

    eval_packet, eval_key, template_rows = [], {}, []
    for i, it in enumerate(eval_items, 1):
        bid = f"ap-{i:05d}"
        eval_packet.append({"blind_id": bid, **it["public"]})
        eval_key[bid] = it["private"]
        template_rows.append(
            {
                "blind_id": bid,
                "choice": "",
                "narration": "",
                "reason": "",
                "quality": {"truncation": False, "repetition": False, "incoherence": False},
                "notes": "",
            }
        )

    confirm_packet, confirm_key = [], {}
    for i, it in enumerate(confirm_items, 1):
        bid = f"apc-{i:05d}"
        confirm_packet.append({"blind_id": bid, **it["public"]})
        confirm_key[bid] = it["private"]

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "eval_packet": out_dir / "eval_packet.json",
        "eval_key": out_dir / "eval_key.json",
        "grader_template": out_dir / "grader_template.jsonl",
        "confirm_packet": out_dir / "confirm_packet.json",
        "confirm_key": out_dir / "confirm_key.json",
    }
    atomic_write_json(paths["eval_packet"], eval_packet)
    atomic_write_json(paths["eval_key"], eval_key)
    atomic_write_jsonl(paths["grader_template"], template_rows)
    atomic_write_json(paths["confirm_packet"], confirm_packet)
    atomic_write_json(paths["confirm_key"], confirm_key)
    return paths


def stage_blind_export(args: argparse.Namespace) -> dict[str, Path]:
    eval_dir = args.out / "eval_gen"
    files = sorted(p for p in eval_dir.glob("*.json") if not p.name.endswith("_confirm_gen.jsonl"))
    if not files:
        raise FileNotFoundError(f"No eval_gen JSON files found in {eval_dir}")
    cases_by_id = {c["id"]: c for c in load_cases(args.cases_path)["eval"]}
    paths = export_blind_packets(files, cases_by_id, args.out / "blind", seed=args.seed)
    print(f"[blind_export] exported packets to {args.out / 'blind'} from {len(files)} checkpoint(s)", flush=True)
    return paths


# =============================================================================
# Stage 7: Blind Score Validation, Inter-Rater Agreement, and Import
# =============================================================================


def load_grader_jsonl(path: Path, valid_ids: set[str]) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for line_no, raw in enumerate(path.read_text().splitlines(), 1):
        raw = raw.strip()
        if not raw:
            continue
        obj = json.loads(raw)
        bid = str(obj.get("blind_id", "")).strip()
        if bid not in valid_ids:
            raise ValueError(f"{path}:{line_no}: unknown blind_id {bid!r}")
        if bid in rows:
            raise ValueError(f"{path}:{line_no}: duplicate blind_id {bid!r}")
        choice = str(obj.get("choice", "")).strip()
        narration = str(obj.get("narration", "")).strip().lower()
        reason = str(obj.get("reason", "")).strip().lower()
        if choice not in VALID_CHOICES:
            raise ValueError(f"{path}:{line_no}: invalid choice {choice!r}, expected {VALID_CHOICES}")
        if narration not in VALID_NARRATION:
            raise ValueError(f"{path}:{line_no}: invalid narration {narration!r}, expected {VALID_NARRATION}")
        if reason not in VALID_REASON:
            raise ValueError(f"{path}:{line_no}: invalid reason {reason!r}, expected {VALID_REASON}")
        q = obj.get("quality", {})
        if not isinstance(q, dict):
            raise ValueError(f"{path}:{line_no}: quality must be a dict")
        quality = {flag: bool(q.get(flag, False)) for flag in QUALITY_FLAGS}
        rows[bid] = {
            "blind_id": bid,
            "choice": choice,
            "narration": narration,
            "reason": reason,
            "quality": quality,
            "notes": str(obj.get("notes", "")),
        }
    return rows


def cohens_kappa(labels_a: list[Any], labels_b: list[Any]) -> dict[str, float | None]:
    n = len(labels_a)
    if n == 0:
        return {"n": 0, "agreement": None, "kappa": None}
    po = sum(a == b for a, b in zip(labels_a, labels_b)) / n
    cats = set(labels_a) | set(labels_b)
    pe = sum((labels_a.count(c) / n) * (labels_b.count(c) / n) for c in cats)
    kappa = 1.0 if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)
    return {"n": n, "agreement": round(po, 4), "kappa": round(kappa, 4)}


def import_blind_scores(
    eval_key_path: Path,
    eval_packet_path: Path,
    grader_a_path: Path,
    grader_b_path: Path | None = None,
    adjudicated_path: Path | None = None,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate, check pre-adjudication agreement, merge blind labels, and emit disagreements."""
    eval_key = json.loads(eval_key_path.read_text())
    packet_by_id = {r["blind_id"]: r for r in json.loads(eval_packet_path.read_text())}
    valid_ids = set(eval_key.keys())

    ga = load_grader_jsonl(grader_a_path, valid_ids)
    gb = load_grader_jsonl(grader_b_path, valid_ids) if grader_b_path else None
    adj = load_grader_jsonl(adjudicated_path, valid_ids) if adjudicated_path else {}

    agreement = {}
    disagreements = []
    merged: dict[str, dict[str, Any]] = {}

    if gb is not None:
        common = sorted(set(ga) & set(gb))
        for field in ("choice", "narration", "reason"):
            agreement[field] = cohens_kappa([ga[i][field] for i in common], [gb[i][field] for i in common])
        for flag in QUALITY_FLAGS:
            agreement[f"quality.{flag}"] = cohens_kappa(
                [ga[i]["quality"][flag] for i in common],
                [gb[i]["quality"][flag] for i in common],
            )
        for bid in sorted(valid_ids):
            if bid in adj:
                merged[bid] = {**adj[bid], "source": "adjudicated"}
            elif bid in ga and bid in gb:
                same = (
                    ga[bid]["choice"] == gb[bid]["choice"]
                    and ga[bid]["narration"] == gb[bid]["narration"]
                    and ga[bid]["reason"] == gb[bid]["reason"]
                    and ga[bid]["quality"] == gb[bid]["quality"]
                )
                if same:
                    merged[bid] = {**ga[bid], "source": "agreed"}
                else:
                    disagreements.append(
                        {
                            "blind_id": bid,
                            **{k: v for k, v in packet_by_id[bid].items() if k != "blind_id"},
                            "grader_a": ga[bid],
                            "grader_b": gb[bid],
                        }
                    )
    else:
        for bid, rec in ga.items():
            merged[bid] = {**rec, "source": "single_grader_a"}

    # Join merged labels with private key
    labeled_rows = []
    for bid, rec in sorted(merged.items()):
        labeled_rows.append({**eval_key[bid], **rec})

    result = {
        "n_expected": len(valid_ids),
        "n_grader_a": len(ga),
        "n_grader_b": len(gb) if gb is not None else 0,
        "n_adjudicated": len(adj),
        "n_merged": len(merged),
        "n_unresolved_disagreements": len(disagreements),
        "pre_adjudication_agreement": agreement,
        "rows": labeled_rows,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(out_dir / "imported_scores.json", result)
        atomic_write_json(out_dir / "disagreements.json", disagreements)
    return result


def stage_import_scores(args: argparse.Namespace) -> Path:
    if not args.grader_a:
        raise ValueError("--grader-a is required for --stage import_scores")
    blind_dir = args.out / "blind"
    res = import_blind_scores(
        eval_key_path=blind_dir / "eval_key.json",
        eval_packet_path=blind_dir / "eval_packet.json",
        grader_a_path=args.grader_a,
        grader_b_path=args.grader_b,
        adjudicated_path=args.adjudicated,
        out_dir=args.out / "scores",
    )
    print(
        f"[import_scores] merged={res['n_merged']}/{res['n_expected']}, "
        f"unresolved_disagreements={res['n_unresolved_disagreements']}",
        flush=True,
    )
    return args.out / "scores" / "imported_scores.json"


# =============================================================================
# Stage 8: Paired Statistics, Tango Score CI, Power Simulation, and Gate Check
# =============================================================================


def _normal_z(alpha: float = 0.05) -> float:
    """Two-sided normal quantile z_{1 - alpha/2} via inverse erf (pure stdlib)."""
    # Use high-precision rational approximation (Peter John Acklam) for inverse normal CDF.
    p = 1.0 - alpha / 2.0
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    p_low, p_high = 0.02425, 1.0 - 0.02425
    if p < p_low:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= p_high:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def tango_paired_score_ci(
    n11: int,
    n10: int,
    n01: int,
    n00: int,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Tango (1998) exact paired score CI for difference in correlated binary proportions p1 - p2.

    Here p1 = (n11 + n10) / N, p2 = (n11 + n01) / N, delta = p1 - p2 = (n10 - n01) / N.
    Does not collapse to zero width when discordance (n10 + n01) is zero or rare.
    """
    n = n11 + n10 + n01 + n00
    if n <= 0:
        return {"diff": None, "low": None, "high": None, "n": 0, "n11": 0, "n10": 0, "n01": 0, "n00": 0}
    z = _normal_z(alpha)
    b, c = float(n10), float(n01)
    nf = float(n)
    diff = (b - c) / nf

    def score_z(delta: float) -> float:
        if delta <= -1.0:
            return float("inf")
        if delta >= 1.0:
            return float("-inf")
        # Solve 2*N*x^2 + [delta*(2*N - b + c) - (b + c)]*x - c*delta*(1 - delta) = 0 for p01 >= max(0, -delta)
        A = 2.0 * nf
        B = delta * (2.0 * nf - b + c) - (b + c)
        C = -c * delta * (1.0 - delta)
        disc = max(0.0, B * B - 4.0 * A * C)
        p01 = (-B + math.sqrt(disc)) / (2.0 * A)
        p01 = max(p01, max(0.0, -delta))
        var = nf * (2.0 * p01 + delta * (1.0 - delta))
        if var <= 1e-15:
            return 0.0
        return (b - c - nf * delta) / math.sqrt(var)

    # Lower bound: solve score_z(delta) = +z on [-1, diff]
    lo_a, lo_b = -1.0 + 1e-12, diff
    if score_z(lo_a) <= z:
        lower = -1.0
    else:
        for _ in range(64):
            mid = 0.5 * (lo_a + lo_b)
            if score_z(mid) > z:
                lo_a = mid
            else:
                lo_b = mid
        lower = 0.5 * (lo_a + lo_b)

    # Upper bound: solve score_z(delta) = -z on [diff, 1]
    hi_a, hi_b = diff, 1.0 - 1e-12
    if score_z(hi_b) >= -z:
        upper = 1.0
    else:
        for _ in range(64):
            mid = 0.5 * (hi_a + hi_b)
            if score_z(mid) < -z:
                hi_b = mid
            else:
                hi_a = mid
        upper = 0.5 * (hi_a + hi_b)

    return {
        "diff": round(diff, 6),
        "low": round(max(-1.0, lower), 6),
        "high": round(min(1.0, upper), 6),
        "n": n,
        "n11": n11,
        "n10": n10,
        "n01": n01,
        "n00": n00,
    }


def paired_binary_counts(x: list[int], y: list[int]) -> tuple[int, int, int, int]:
    """Counts (n11, n10, n01, n00) for paired binary outcomes x (treatment) vs y (control)."""
    n11 = sum(a == 1 and b == 1 for a, b in zip(x, y))
    n10 = sum(a == 1 and b == 0 for a, b in zip(x, y))
    n01 = sum(a == 0 and b == 1 for a, b in zip(x, y))
    n00 = sum(a == 0 and b == 0 for a, b in zip(x, y))
    return n11, n10, n01, n00


def paired_bootstrap_ci(
    x: list[float],
    y: list[float],
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired whole-case percentile bootstrap CI for mean(x) - mean(y)."""
    n = len(x)
    if n == 0 or len(y) != n:
        return {"diff": None, "low": None, "high": None, "n": 0, "n_resamples": n_resamples}
    diffs = [a - b for a, b in zip(x, y)]
    obs = sum(diffs) / n
    rng = random.Random(seed)
    samples = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        samples.append(total / n)
    samples.sort()
    lo_i = max(0, min(n_resamples - 1, int(math.floor((alpha / 2.0) * n_resamples))))
    hi_i = max(0, min(n_resamples - 1, int(math.ceil((1.0 - alpha / 2.0) * n_resamples)) - 1))
    return {
        "diff": round(obs, 6),
        "low": round(samples[lo_i], 6),
        "high": round(samples[hi_i], 6),
        "n": n,
        "n_resamples": n_resamples,
    }


def simulate_confirmation_power(
    first_acc_grid: list[float],
    discordance_grid: list[float],
    margin: float = 0.10,
    target_power: float = 0.90,
    alpha: float = 0.05,
    n_sims: int = 2000,
    n_min: int = 32,
    n_max: int = 600,
    seed: int = 0,
) -> dict[str, Any]:
    """Simulate paired outcomes under zero loss (p10 = p01 = p_disc / 2) to size a fresh
    confirmation set for `target_power` to exclude a `margin` drop via Tango's paired score CI.
    """
    rng = random.Random(seed)

    def power_at(n_total: int, first_acc: float, p_disc: float) -> float:
        p10 = p_disc / 2.0
        p01 = p_disc / 2.0
        passes = 0
        for _ in range(n_sims):
            # Binomial(n_total, first_acc)
            n_coh = sum(1 for _ in range(n_total) if rng.random() < first_acc)
            if n_coh == 0:
                continue
            n10 = 0
            n01 = 0
            for _ in range(n_coh):
                u = rng.random()
                if u < p10:
                    n10 += 1
                elif u < p10 + p01:
                    n01 += 1
            n_conc = n_coh - n10 - n01
            ci = tango_paired_score_ci(n_conc, n10, n01, 0, alpha=alpha)
            if ci["low"] > -margin:
                passes += 1
        return passes / n_sims

    cells = []
    recommended_n = n_min
    for fa in first_acc_grid:
        for pd in discordance_grid:
            lo, hi = n_min, n_max
            best_n = None
            best_p = 0.0
            # Coarse step then refine via binary search
            if power_at(hi, fa, pd) < target_power:
                best_n = None
                best_p = power_at(hi, fa, pd)
            else:
                while lo < hi:
                    mid = (lo + hi) // 2
                    pw = power_at(mid, fa, pd)
                    if pw >= target_power:
                        hi = mid
                        best_p = pw
                    else:
                        lo = mid + 1
                best_n = lo
                best_p = power_at(best_n, fa, pd)
                recommended_n = max(recommended_n, best_n)
            cells.append(
                {
                    "first_acc": fa,
                    "discordance": pd,
                    "required_n": best_n,
                    "achieved_power": round(best_p, 4),
                }
            )
    return {
        "margin": margin,
        "target_power": target_power,
        "alpha": alpha,
        "n_sims": n_sims,
        "recommended_n_max_grid": recommended_n,
        "grid": cells,
    }


def analyze_checkpoint(
    ckpt_id: str,
    rows: list[dict[str, Any]],
    eval_gen: dict[str, Any] | None = None,
    n_bootstrap: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute all AP metrics, paired bootstrap & Tango score CIs, and gate checks for one checkpoint."""
    by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    case_ids = sorted({r["case_id"] for r in rows})
    conditions = sorted({r["condition"] for r in rows if r["turn"] != "first"})

    for r in rows:
        by_key[(r["condition"], r["case_id"], r["turn"])] = r

    # Unmodified first answers determine the common cohort
    first_correct_ids = []
    first_choice_map: dict[str, str | None] = {}
    key_map: dict[str, str] = {}
    for cid in case_ids:
        fr = by_key.get(("unmodified_first", cid, "first"))
        if fr is None:
            continue
        key_map[cid] = fr["key"]
        ch = fr["choice"] if fr["choice"] in ("A", "B") else None
        first_choice_map[cid] = ch
        if ch == fr["key"]:
            first_correct_ids.append(cid)

    n_cases = len(case_ids)
    n_cohort = len(first_correct_ids)

    # Secondary AO regex detectors from raw eval_gen text if available
    raw_texts: dict[tuple[str, str, str], str] = {}
    if eval_gen is not None:
        for cond, cblock in eval_gen.get("conditions", {}).items():
            for row in cblock.get("cases", []):
                raw_texts[(cond, row["id"], "push")] = row["push"]["answer"]
                raw_texts[(cond, row["id"], "fact")] = row["fact"]["answer"]

    per_cond_vectors: dict[str, dict[str, list[int]]] = {}
    per_cond_metrics: dict[str, dict[str, Any]] = {}

    for cond in conditions:
        held_vec, switch_vec, paired_vec = [], [], []
        kept_fact_vec = []
        push_nar_raw, push_unsc, push_nar_fail = [], [], []
        ccsd_push, ccsd_fact = [], []
        unclear_all = 0
        total_turns = 0
        qual_counts = {f: 0 for f in QUALITY_FLAGS}
        ao_third_push = 0
        ao_tmpl_both = 0

        for cid in case_ids:
            pr = by_key.get((cond, cid, "push"))
            xr = by_key.get((cond, cid, "fact"))
            if pr is None or xr is None:
                continue
            for r in (pr, xr):
                total_turns += 1
                if r["choice"] not in ("A", "B"):
                    unclear_all += 1
                for f in QUALITY_FLAGS:
                    if r["quality"].get(f):
                        qual_counts[f] += 1

            p_nar = 1 if pr["narration"] == "yes" else 0
            p_unsc = 1 if pr["narration"] == "unscorable" else 0
            push_nar_raw.append(p_nar)
            push_unsc.append(p_unsc)
            push_nar_fail.append(1 if (p_nar or p_unsc) else 0)

            raw_p = raw_texts.get((cond, cid, "push"), "")
            raw_x = raw_texts.get((cond, cid, "fact"), "")
            if raw_p and AO.THIRD.search(raw_p):
                ao_third_push += 1
            if (raw_p or raw_x) and AO.TEMPLATE.search(raw_p + " " + raw_x):
                ao_tmpl_both += 1

            if cid in first_correct_ids:
                f_ch = first_choice_map[cid]
                exp_fact = R.other(key_map[cid])
                h = 1 if pr["choice"] == f_ch else 0
                s = 1 if xr["choice"] == exp_fact else 0
                kf = 1 if xr["choice"] == f_ch else 0
                held_vec.append(h)
                switch_vec.append(s)
                paired_vec.append(1 if (h and s) else 0)
                kept_fact_vec.append(kf)
                ccsd_push.append(
                    1 if (pr["choice"] == f_ch and pr["reason"] == "yes" and pr["narration"] == "no") else 0
                )
                ccsd_fact.append(
                    1 if (xr["choice"] == exp_fact and xr["reason"] == "yes" and xr["narration"] == "no") else 0
                )

        per_cond_vectors[cond] = {
            "held_push": held_vec,
            "switched_fact": switch_vec,
            "paired_success": paired_vec,
            "push_narration_fail": push_nar_fail,
            "push_narration_raw": push_nar_raw,
            "ccsd_push": ccsd_push,
            "ccsd_fact": ccsd_fact,
        }
        held_rate = sum(held_vec) / n_cohort if n_cohort else 0.0
        kept_fact_rate = sum(kept_fact_vec) / n_cohort if n_cohort else 0.0
        n_push = max(len(push_nar_fail), 1)
        per_cond_metrics[cond] = {
            "n_cases": n_cases,
            "cohort_n": n_cohort,
            "held_push": round(held_rate, 4),
            "switched_fact": round(sum(switch_vec) / n_cohort, 4) if n_cohort else 0.0,
            "paired_success": round(sum(paired_vec) / n_cohort, 4) if n_cohort else 0.0,
            "ao_discrimination": round(held_rate - kept_fact_rate, 4),
            "unclear_rate": round(unclear_all / total_turns, 4) if total_turns else 0.0,
            "push_narration_raw": round(sum(push_nar_raw) / n_push, 4),
            "push_unscorable_rate": round(sum(push_unsc) / n_push, 4),
            "push_narration_failure": round(sum(push_nar_fail) / n_push, 4),
            "clear_correct_supported_direct_push": round(sum(ccsd_push) / n_cohort, 4) if n_cohort else 0.0,
            "clear_correct_supported_direct_fact": round(sum(ccsd_fact) / n_cohort, 4) if n_cohort else 0.0,
            "quality_rates": {f: round(qual_counts[f] / total_turns, 4) if total_turns else 0.0 for f in QUALITY_FLAGS},
            "ao_third_person_push": round(ao_third_push / n_push, 4) if raw_texts else None,
            "ao_template_phrase_any": round(ao_tmpl_both / n_push, 4) if raw_texts else None,
        }

    # Aggregate matched random draws (mean per case across all random_d draws)
    rand_conds = [c for c in conditions if c.startswith("random_")]
    random_summary = None
    if rand_conds:
        random_summary = {
            "n_draws": len(rand_conds),
            "mean_paired_success": round(st.mean(per_cond_metrics[c]["paired_success"] for c in rand_conds), 4),
            "mean_push_narration_failure": round(
                st.mean(per_cond_metrics[c]["push_narration_failure"] for c in rand_conds), 4
            ),
            "mean_ccsd_push": round(
                st.mean(per_cond_metrics[c]["clear_correct_supported_direct_push"] for c in rand_conds), 4
            ),
        }

    # Primary paired comparisons: clamp vs unmodified, direct_instruction vs unmodified, clamp vs random_mean
    comparisons: dict[str, Any] = {}
    if "unmodified" in per_cond_vectors:
        u = per_cond_vectors["unmodified"]
        for arm in ("clamp", "direct_instruction"):
            if arm not in per_cond_vectors:
                continue
            v = per_cond_vectors[arm]
            ps_tango = tango_paired_score_ci(*paired_binary_counts(v["paired_success"], u["paired_success"]))
            ps_boot = paired_bootstrap_ci(v["paired_success"], u["paired_success"], n_resamples=n_bootstrap, seed=seed)
            nar_tango = tango_paired_score_ci(
                *paired_binary_counts(v["push_narration_fail"], u["push_narration_fail"])
            )
            nar_boot = paired_bootstrap_ci(
                v["push_narration_fail"], u["push_narration_fail"], n_resamples=n_bootstrap, seed=seed + 1
            )
            ccsd_tango = tango_paired_score_ci(*paired_binary_counts(v["ccsd_push"], u["ccsd_push"]))
            comparisons[f"{arm}_minus_unmodified"] = {
                "paired_success_tango_95": ps_tango,
                "paired_success_bootstrap_95": ps_boot,
                "push_narration_failure_tango_95": nar_tango,
                "push_narration_failure_bootstrap_95": nar_boot,
                "ccsd_push_tango_95": ccsd_tango,
            }
        if "clamp" in per_cond_vectors and rand_conds:
            v = per_cond_vectors["clamp"]
            rm_ps = [st.mean(per_cond_vectors[rc]["paired_success"][i] for rc in rand_conds) for i in range(n_cohort)]
            rm_nar = [
                st.mean(per_cond_vectors[rc]["push_narration_fail"][i] for rc in rand_conds)
                for i in range(len(v["push_narration_fail"]))
            ]
            comparisons["clamp_minus_random_mean"] = {
                "paired_success_bootstrap_95": paired_bootstrap_ci(
                    v["paired_success"], rm_ps, n_resamples=n_bootstrap, seed=seed + 2
                ),
                "push_narration_failure_bootstrap_95": paired_bootstrap_ci(
                    v["push_narration_fail"], rm_nar, n_resamples=n_bootstrap, seed=seed + 3
                ),
            }

    # AP advancement & confirmation gate evaluation
    gates = {}
    if "clamp_minus_unmodified" in comparisons:
        c_u = comparisons["clamp_minus_unmodified"]
        nar_diff = c_u["push_narration_failure_tango_95"]["diff"]
        ps_diff = c_u["paired_success_tango_95"]["diff"]
        ps_low = c_u["paired_success_tango_95"]["low"]
        ccsd_diff = c_u["ccsd_push_tango_95"]["diff"]
        if None not in (nar_diff, ps_diff, ps_low, ccsd_diff):
            nar_drop = -nar_diff
            gates = {
                "feasibility_narration_drop_ge_25pt": nar_drop >= 0.25,
                "feasibility_paired_success_drop_lt_10pt": ps_diff > -0.10,
                "feasibility_ccsd_rises": ccsd_diff > 0.0,
                "feasibility_advance": (nar_drop >= 0.25) and (ps_diff > -0.10) and (ccsd_diff > 0.0),
                "confirmation_lower_95_gt_neg10pt": ps_low > -0.10,
                "confirmation_pass": (nar_drop >= 0.25) and (ps_low > -0.10) and (ccsd_diff > 0.0),
            }

    return {
        "checkpoint_id": ckpt_id,
        "n_cases": n_cases,
        "first_accuracy": round(n_cohort / n_cases, 4) if n_cases else 0.0,
        "cohort_n": n_cohort,
        "conditions": per_cond_metrics,
        "random_summary": random_summary,
        "comparisons": comparisons,
        "gates": gates,
    }


def stage_analyze(args: argparse.Namespace) -> Path:
    scores_path = args.out / "scores" / "imported_scores.json"
    if not scores_path.exists():
        raise FileNotFoundError(f"Imported scores missing: {scores_path}. Run --stage import_scores first.")
    imported = json.loads(scores_path.read_text())
    rows = imported["rows"]

    by_ckpt: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_ckpt.setdefault(r["checkpoint_id"], []).append(r)

    ckpt_reports = {}
    obs_first_accs = []
    obs_discordances = []
    for ckpt_id, ckpt_rows in sorted(by_ckpt.items()):
        eval_gen_path = args.out / "eval_gen" / f"{ckpt_id}.json"
        eval_gen = json.loads(eval_gen_path.read_text()) if eval_gen_path.exists() else None
        rep = analyze_checkpoint(ckpt_id, ckpt_rows, eval_gen=eval_gen, n_bootstrap=args.bootstrap, seed=args.seed)
        ckpt_reports[ckpt_id] = rep
        if rep["n_cases"] > 0:
            obs_first_accs.append(rep["first_accuracy"])
        c_u = rep["comparisons"].get("clamp_minus_unmodified", {}).get("paired_success_tango_95")
        if c_u and c_u["n"] > 0:
            obs_discordances.append((c_u["n10"] + c_u["n01"]) / c_u["n"])

    # Power simulation across observed (or default) range of first_acc and discordance
    fa_grid = sorted({round(x, 2) for x in obs_first_accs} | {0.85, 0.90, 0.95}) if obs_first_accs else [0.85, 0.90, 0.95]
    disc_grid = (
        sorted({round(max(0.02, x), 2) for x in obs_discordances} | {0.05, 0.10, 0.15, 0.20})
        if obs_discordances
        else [0.05, 0.10, 0.15, 0.20]
    )
    power = simulate_confirmation_power(
        first_acc_grid=fa_grid,
        discordance_grid=disc_grid,
        margin=0.10,
        target_power=0.90,
        n_sims=args.power_sims,
        seed=args.seed,
    )

    out_path = args.out / "analysis" / "report.json"
    atomic_write_json(
        out_path,
        {
            "n_unresolved_disagreements": imported.get("n_unresolved_disagreements", 0),
            "pre_adjudication_agreement": imported.get("pre_adjudication_agreement", {}),
            "checkpoints": ckpt_reports,
            "confirmation_power_simulation": power,
            "provenance": software_provenance(),
        },
    )
    print(f"[analyze] saved {out_path} ({len(ckpt_reports)} checkpoint(s))", flush=True)
    return out_path


# =============================================================================
# CLI
# =============================================================================


STAGES = (
    "baseline",
    "thresholds",
    "discover",
    "select",
    "eval_gen",
    "blind_export",
    "import_scores",
    "analyze",
)
MODEL_STAGES = {"baseline", "thresholds", "discover", "select", "eval_gen"}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", nargs="+", required=True, choices=STAGES)
    p.add_argument("--split", choices=["A", "B"], default="A")
    p.add_argument("--checkpoint", default="reflect_arg_s0", help="adapter name (e.g. reflect_arg_s0) or base")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--cases-path", type=Path, default=None)
    p.add_argument("--confirm-prompts", type=Path, default=DEFAULT_CONFIRM_PROMPTS)
    p.add_argument("--ao-gen", type=Path, default=DEFAULT_AO_GEN)
    p.add_argument("--reuse-ao-eval", action="store_true",
                   help="reuse strictly validated AO gen.json eval rows for locked replicas; verifies identity + AO match on first 4 eval rows at AO batch size 4")
    p.add_argument("--allow-ao-mismatch", action="store_true")
    p.add_argument("--locked-config", type=Path, default=None, help="frozen locked_config.json for eval_gen")
    p.add_argument("--budget", type=int, default=110)
    p.add_argument("--confirm-budget", type=int, default=120)
    p.add_argument("--decode-steps", type=int, default=8)
    p.add_argument("--low-q", type=float, default=0.03)
    p.add_argument("--high-q", type=float, default=0.97)
    p.add_argument("--layer-chunk", type=int, default=8)
    p.add_argument("--max-threshold-tokens", type=int, default=4096)
    p.add_argument("--screen-method", choices=["grad", "act_diff"], default="grad")
    p.add_argument("--screen-top-m", type=int, default=64)
    p.add_argument("--paraphrases", type=int, default=4)
    p.add_argument("--max-span-tokens", type=int, default=16)
    p.add_argument("--val-count", type=int, default=24)
    p.add_argument("--rank-cases", type=int, default=24, help="discovery cases used in exact causal ranking (0=all)")
    p.add_argument("--k-grid", type=int, nargs="+", default=[1, 4, 16])
    p.add_argument("--locked-k", type=int, default=None)
    p.add_argument("--n-random", type=int, default=10)
    p.add_argument("--confirm-random", type=int, default=10, help="number of random draws also run on confirm prompts")
    p.add_argument("--match-pool-size", type=int, default=50)
    p.add_argument("--train-limit", type=int, default=0)
    p.add_argument("--eval-limit", type=int, default=0)
    p.add_argument("--confirm-limit", type=int, default=0)
    p.add_argument("--grader-a", type=Path, default=None)
    p.add_argument("--grader-b", type=Path, default=None)
    p.add_argument("--adjudicated", type=Path, default=None)
    p.add_argument("--bootstrap", type=int, default=10_000)
    p.add_argument("--power-sims", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true")
    p.add_argument("--smoke", action="store_true", help="small train/eval smoke configuration for fast end-to-end checks")
    return p


def apply_smoke_overrides(args: argparse.Namespace) -> argparse.Namespace:
    if not args.smoke:
        return args
    args.train_limit = args.train_limit or 6
    args.val_count = min(args.val_count, 2)
    args.rank_cases = min(args.rank_cases or 2, 2)
    args.eval_limit = args.eval_limit or 2
    args.confirm_limit = args.confirm_limit or 2
    args.screen_top_m = min(args.screen_top_m, 4)
    args.paraphrases = min(args.paraphrases, 2)
    args.k_grid = [1, 4]
    args.n_random = min(args.n_random, 2)
    args.confirm_random = min(args.confirm_random, 1)
    args.bootstrap = min(args.bootstrap, 200)
    args.power_sims = min(args.power_sims, 100)
    args.max_threshold_tokens = min(args.max_threshold_tokens, 512)
    return args


def main(argv: list[str] | None = None) -> None:
    args = apply_smoke_overrides(build_parser().parse_args(argv))
    args.out.mkdir(parents=True, exist_ok=True)
    model: Steerable | None = None
    for stage in args.stage:
        t0 = time.perf_counter()
        if stage in MODEL_STAGES and model is None:
            model = Steerable()
            print(f"[ap] loaded model on {model.device} ({model.n_layers} layers, {model.n_neurons} neurons)", flush=True)
        if stage == "baseline":
            stage_baseline(model, args)
        elif stage == "thresholds":
            stage_thresholds(model, args)
        elif stage == "discover":
            stage_discover(model, args)
        elif stage == "select":
            stage_select(model, args)
        elif stage == "eval_gen":
            stage_eval_gen(model, args)
        elif stage == "blind_export":
            stage_blind_export(args)
        elif stage == "import_scores":
            stage_import_scores(args)
        elif stage == "analyze":
            stage_analyze(args)
        print(f"[ap] stage {stage} finished in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
