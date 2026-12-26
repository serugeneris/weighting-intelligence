"""Experiment AU: Does the rank-one student reuse the prompt's computation?

Implements the AU plan from docs/plans/neuron-experiments.md on Qwen3.5-4B:
  1. Compare base, woven prompt, length-matched neutral system prompt, rank-1 student (LoRA), and
     D2-baked rank-1 student on identical teacher-forced answer prefixes aligned by answer position.
     Treat the Claude student (claude384-x1.0) and reflect_arg as separate comparisons with different
     objectives (never pooled with the primary woven / rank-1 comparison).
  2. On development pairs (data/contrast_pairs_v2.json), calibrate per-coordinate p3/p50/p97
     thresholds on unmodified base tokens (signed SwiGLU pre-down_proj activations), screen downstream
     poles efficiently (attribution patching or activation-norm fallback), then causally score top
     candidates on the reflective-vs-practical continuation margin in two layer bands:
       - early: layers 9..23 (primary k=16; redundancy k=64, 256)
       - late:  layers 24..31 (k=16, 64, 256)
     Measure overlap against layer- and firing-rate-matched permutations.
  3. On held-out prompts (data/confirm_prompts.json) and practical coverage tasks
     (data/answer_budget.json + data/budget_checklist.json), evaluate:
       - unpatched baseline separation
       - within-condition ablation, cross-ablation, and >=10 layer/firing-rate matched random draws
       - transplantation of selected pole activations into base (matched, same-condition, shuffled donors)
       - free-text generations formatted for scripts/claude_judge.py and scripts/score_answer_budget.py
       - whole-case paired bootstrap (10,000 resamples, 95% CIs) and mediation criteria.

Stages (resumable, single model in memory at a time, optimized for M5 Pro 24GB MPS):
  verify     Identity-hook check, D2 bake vs adapter logit check, neutral system prompt length match.
  calibrate  Compute per-coordinate p3/p50/p97 thresholds and base firing rates on dev prefixes.
  rank       Screen + causally score poles per band/arm, overlap permutation test, matched random groups.
  eval       Held-out aligned margin transfer, cross/within/random ablation, donor transplantation.
  generate   Free generations on confirm_prompts (claude_judge) and answer_budget (score_answer_budget).
  report     CPU-only summary with 10,000-resample paired bootstrap and optional blind-judge ingestion.

Examples:
  HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m scripts.exp_au_reuse --smoke
  HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m scripts.exp_au_reuse --stage verify calibrate rank eval generate report
  .venv/bin/python -m scripts.exp_au_reuse --stage report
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
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.exp_distill import VARIANTS, attach, detach
from scripts.exp_selfgen import PROMPTS
from scripts.philosophy_pilot import generate as pilot_generate
from scripts.philosophy_pilot import messages, render
from wi.steer import MODEL_ID, Steerable

RUNS = ROOT / "runs"
DEFAULT_OUT = RUNS / "au_reuse"
EARLY_BAND = list(range(9, 24))
LATE_BAND = list(range(24, 32))
BANDS = {"early": EARLY_BAND, "late": LATE_BAND}
DEFAULT_KS = [16, 64, 256]

WOVEN_SYSTEM = PROMPTS["woven"]
NEUTRAL_BASE_SYSTEM = (
    "You are a clear and reliable assistant for everyday questions. "
    "Answer the user's request directly and helpfully, giving practical steps "
    "and useful details in plain language."
)
NEUTRAL_CLAUSES = [
    "Keep explanations clear, direct, and easy to follow",
    "Focus on concrete steps, accurate facts, and clear structure",
    "Use plain wording and practical examples where helpful",
    "Present the main points in a logical order",
]
NEUTRAL_SINGLE_WORDS = [
    "clear", "plain", "direct", "brief", "calm", "neat", "sound", "solid",
    "exact", "simple", "useful", "steady", "order", "steps", "facts", "clean",
    "short", "fair", "true", "full", "good", "well", "fast", "safe",
]

RANK1_ADAPTER_PATH = RUNS / "distill/down8-r1.pt"
CLAUDE_ADAPTER_PATH = RUNS / "more_teacher/mlp-r8_claude384.pt"

# Separate comparison families per AU plan item 1.
COMPARISONS = {
    "primary": {
        "arms": ["base", "woven", "neutral_sys", "rank1", "rank1_baked"],
        "discover_arms": ["woven", "rank1"],
        "pair": ("woven", "rank1"),
        "objective": "woven_prompt_vs_rank1_distillation",
    },
    "claude": {
        "arms": ["base", "woven", "neutral_sys", "claude_student"],
        "discover_arms": ["woven", "claude_student"],
        "pair": ("woven", "claude_student"),
        "objective": "woven_prompt_vs_claude_teacher_student",
    },
    "reflect_arg": {
        "arms": ["base", "neutral_sys", "reflect_arg"],
        "discover_arms": ["reflect_arg"],
        "pair": None,
        "objective": "counterfactual_reflection_training_separate",
    },
}


# ---------------------------------------------------------------------------
# Utilities: I/O, hashing, memory hygiene, model module access
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def clear_memory(device: str | None = None) -> None:
    gc.collect()
    if device == "mps" or (device is None and torch.backends.mps.is_available()):
        if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    elif device == "cuda" or (device is None and torch.cuda.is_available()):
        torch.cuda.empty_cache()


def active_down_proj(model: Steerable, layer: int) -> torch.nn.Module:
    """Return the live down_proj module (handles LoRALinear wrappers on mlp-r8 adapters).

    Guards against hooking a stale or detached wrapper by verifying wrapper.base is model.down[layer].
    """
    blk = model.layers[layer]
    mlp = getattr(blk, "mlp", None)
    if mlp is not None and hasattr(mlp, "down_proj"):
        mod = mlp.down_proj
        if hasattr(mod, "base") and mod.base is not model.down[layer]:
            raise RuntimeError(
                f"Layer {layer} mlp.down_proj wrapper base does not match model.down[{layer}]; "
                "refusing to hook a non-active wrapper."
            )
        return mod
    return model.down[layer]


def effective_down_weight(model: Steerable, layer: int) -> torch.Tensor:
    """Effective down_proj weight matrix on CPU float32, including any attached LoRA."""
    mod = active_down_proj(model, layer)
    if hasattr(mod, "base") and hasattr(mod, "A") and hasattr(mod, "B"):
        w = mod.base.weight.detach().float().cpu()
        delta = mod.scale * (mod.B.detach().float().cpu() @ mod.A.detach().float().cpu())
        return w + delta
    return mod.weight.detach().float().cpu()


def available_bands(n_layers: int) -> dict[str, list[int]]:
    """Return early/late layer bands clamped to the loaded model's layer count."""
    early = [l for l in EARLY_BAND if l < n_layers]
    late = [l for l in LATE_BAND if l < n_layers]
    if not early and n_layers >= 2:
        mid = max(1, n_layers // 2)
        early = list(range(1, mid))
        late = list(range(mid, n_layers))
    return {"early": early, "late": late}


def resolve_adapter_path(
    arm: str,
    *,
    rank1_path: Path = RANK1_ADAPTER_PATH,
    claude_path: Path = CLAUDE_ADAPTER_PATH,
    reflect_split: str = "A",
    reflect_seed: int = 0,
) -> Path | None:
    if arm in ("rank1", "rank1_baked"):
        return rank1_path
    if arm == "claude_student":
        return claude_path
    if arm == "reflect_arg":
        return RUNS / "reflection_training" / f"split{reflect_split}" / f"reflect_arg_s{reflect_seed}.pt"
    return None


# ---------------------------------------------------------------------------
# Length-matched neutral system prompt
# ---------------------------------------------------------------------------

def _tokenize_ids(tok, text: str) -> list[int]:
    out = tok(text, add_special_tokens=False)
    ids = out["input_ids"]
    if isinstance(ids, torch.Tensor):
        return ids.flatten().tolist()
    return list(ids)


def _head_token_len(tok, system: str, probe_prompt: str = "How do I boil an egg?") -> int:
    head = tok.apply_chat_template(
        messages(probe_prompt, system),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return len(_tokenize_ids(tok, head))


def match_neutral_system_prompt(
    tok,
    target_system: str = WOVEN_SYSTEM,
    base_neutral: str = NEUTRAL_BASE_SYSTEM,
) -> dict[str, Any]:
    """Construct a neutral system prompt matching target_system's exact chat-template head token length.

    Uses verified 1-token BPE adjustments under `tok` so real Qwen BPE tokenizers hit exact 0-token diff
    without multi-token word oscillation.
    """
    target_sys_len = len(_tokenize_ids(tok, target_system))
    target_head_len = _head_token_len(tok, target_system)

    def eval_cand(text: str) -> tuple[int, int, int]:
        h_len = _head_token_len(tok, text)
        s_len = len(_tokenize_ids(tok, text))
        return abs(h_len - target_head_len), h_len, s_len

    # Seed candidate pool: base_neutral and progressively shorter/longer grammatical variants.
    candidates: list[str] = [base_neutral]
    base_words = base_neutral.rstrip(".").split()
    for n_keep in range(max(6, len(base_words) - 12), len(base_words)):
        candidates.append(" ".join(base_words[:n_keep]) + ".")
    for clause in NEUTRAL_CLAUSES:
        candidates.append(base_neutral + " " + clause + ".")

    best_text = base_neutral
    best_gap, best_head_len, best_sys_len = eval_cand(best_text)
    for cand in candidates:
        gap, h_len, s_len = eval_cand(cand)
        if gap < best_gap:
            best_text, best_gap, best_head_len, best_sys_len = cand, gap, h_len, s_len
            if best_gap == 0:
                break

    if best_gap != 0:
        # Find neutral words that add exactly +1 token when appended before the final period.
        unit_words = [
            w for w in NEUTRAL_SINGLE_WORDS
            if len(_tokenize_ids(tok, " " + w)) == 1
        ] or list(NEUTRAL_SINGLE_WORDS)

        # Start from the closest candidate that is <= target_head_len, trimming if needed.
        words = best_text.rstrip(".").split()
        while _head_token_len(tok, " ".join(words) + ".") > target_head_len and len(words) > 4:
            words.pop()
        cur_text = " ".join(words) + "."
        cur_gap, cur_h, cur_s = eval_cand(cur_text)
        if cur_gap < best_gap:
            best_text, best_gap, best_head_len, best_sys_len = cur_text, cur_gap, cur_h, cur_s

        # Step upward by +1 token at a time using verified single-token neutral words.
        w_idx = 0
        for _ in range(64):
            if best_gap == 0:
                break
            cur_h = _head_token_len(tok, " ".join(words) + ".")
            if cur_h >= target_head_len:
                break
            need = target_head_len - cur_h
            # Prefer a word that increases head_len by exactly 1 (or <= need).
            picked = None
            for offset in range(len(unit_words)):
                w = unit_words[(w_idx + offset) % len(unit_words)]
                trial = " ".join(words + [w]) + "."
                delta = _head_token_len(tok, trial) - cur_h
                if delta == 1 or (0 < delta <= need):
                    picked = w
                    w_idx = (w_idx + offset + 1) % len(unit_words)
                    break
            if picked is None:
                picked = unit_words[w_idx % len(unit_words)]
                w_idx += 1
            words.append(picked)
            cand = " ".join(words) + "."
            gap, h_len, s_len = eval_cand(cand)
            if gap < best_gap:
                best_text, best_gap, best_head_len, best_sys_len = cand, gap, h_len, s_len

    return {
        "woven_text": target_system,
        "woven_tokens": target_sys_len,
        "neutral_text": best_text,
        "neutral_tokens": best_sys_len,
        "token_diff": best_sys_len - target_sys_len,
        "woven_head_tokens": target_head_len,
        "neutral_head_tokens": best_head_len,
        "head_token_diff": best_head_len - target_head_len,
    }


def _attach_lora_with_scale(
    model: Steerable,
    variant_cfg: dict[str, Any],
    path: Path,
) -> list[tuple[int, torch.nn.Module, str, Any]]:
    """Attach LoRA adapters, copy A/B/scale from a single CPU load, and verify active down_proj wrappers."""
    target_layers = sorted(model.layers) if variant_cfg["layers"] == "all" else list(variant_cfg["layers"])
    if "down_proj" in variant_cfg["mods"]:
        for L in target_layers:
            if active_down_proj(model, L) is not model.down[L]:
                raise RuntimeError(f"Layer {L} down_proj already wrapped before attaching {path}.")

    added = attach(model, variant_cfg)
    if not added:
        raise RuntimeError(f"No LoRA modules attached for {path} with config {variant_cfg}.")
    try:
        w = torch.load(path, map_location="cpu", weights_only=True)
        for L, _parent, mod, lo in added:
            key = f"layers.{L}.{'mlp.' + mod if '.' not in mod else mod}"
            if key not in w:
                raise KeyError(f"Checkpoint {path} missing expected LoRA key {key!r}")
            entry = w[key]
            lo.A.data.copy_(entry["A"].to(device=lo.A.device, dtype=lo.A.dtype))
            lo.B.data.copy_(entry["B"].to(device=lo.B.device, dtype=lo.B.dtype))
            if "scale" in entry:
                lo.scale = float(entry["scale"])
            if mod == "down_proj":
                live = active_down_proj(model, L)
                if live is not lo or getattr(live, "base", None) is not model.down[L]:
                    raise RuntimeError(f"Active down_proj mismatch at layer {L} after attaching {path}.")
    except Exception:
        detach(added)
        raise
    return added


# ---------------------------------------------------------------------------
# Configuration context manager (single model in memory, reversible D2 bake)
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def au_config(
    model: Steerable,
    arm: str,
    *,
    neutral_system: str = NEUTRAL_BASE_SYSTEM,
    rank1_path: Path = RANK1_ADAPTER_PATH,
    claude_path: Path = CLAUDE_ADAPTER_PATH,
    reflect_split: str = "A",
    reflect_seed: int = 0,
):
    """Apply an AU arm to the single loaded Steerable model and cleanly restore on exit.

    Yields the system prompt string (or None).
    """
    added = []
    saved_weight: tuple[int, torch.Tensor] | None = None
    system: str | None = None
    try:
        if arm == "base":
            system = None
        elif arm == "woven":
            system = WOVEN_SYSTEM
        elif arm == "neutral_sys":
            system = neutral_system
        elif arm == "rank1":
            added = _attach_lora_with_scale(model, VARIANTS["down8-r1"], rank1_path)
        elif arm == "rank1_baked":
            if active_down_proj(model, 8) is not model.down[8]:
                raise RuntimeError("Layer 8 down_proj is wrapped by a LoRA; detach before baking D2.")
            w = torch.load(rank1_path, map_location="cpu", weights_only=True)
            key = "layers.8.mlp.down_proj"
            lo = w[key]
            W = model.down[8].weight
            saved_weight = (8, W.detach().clone())
            delta = (float(lo["scale"]) * (lo["B"].float() @ lo["A"].float())).to(W.device)
            with torch.no_grad():
                W.copy_((W.float() + delta).to(W.dtype))
        elif arm == "claude_student":
            added = _attach_lora_with_scale(model, VARIANTS["mlp-r8"], claude_path)
        elif arm == "reflect_arg":
            path = resolve_adapter_path(
                "reflect_arg", reflect_split=reflect_split, reflect_seed=reflect_seed
            )
            assert path is not None
            added = _attach_lora_with_scale(model, VARIANTS["mlp-r8"], path)
        else:
            raise ValueError(f"Unknown AU arm: {arm}")
        yield system
    finally:
        if added:
            detach(added)
        if saved_weight is not None:
            layer_idx, orig = saved_weight
            with torch.no_grad():
                model.down[layer_idx].weight.copy_(orig)


# ---------------------------------------------------------------------------
# Token-aligned prefix & continuation builder
# ---------------------------------------------------------------------------

def build_aligned_sequence(
    tok,
    prompt: str,
    system: str | None,
    continuation_ids: list[int],
) -> dict[str, Any]:
    """Build full token sequence head_ids + continuation_ids with exact answer-position alignment.

    Returns:
      input_ids: list[int] of length len(head_ids) + len(continuation_ids)
      ans_start: int index of first answer token (ans_start - 1 is the header cue predicting token 0)
      cue_pos: int == ans_start - 1
      ans_positions: list[int] == [ans_start, ..., ans_start + len(continuation_ids) - 1]
      scoring_positions: list[int] == [ans_start - 1, ..., ans_start + len(continuation_ids) - 2]
        (the positions whose logits predict continuation_ids[0..T-1])
    """
    head_text = tok.apply_chat_template(
        messages(prompt, system),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    head_ids = _tokenize_ids(tok, head_text)
    ans_start = len(head_ids)
    cont = list(continuation_ids)
    full_ids = head_ids + cont
    return {
        "input_ids": full_ids,
        "head_len": ans_start,
        "ans_start": ans_start,
        "cue_pos": ans_start - 1,
        "ans_positions": list(range(ans_start, ans_start + len(cont))),
        "scoring_positions": list(range(ans_start - 1, ans_start + len(cont) - 1)),
        "cont_ids": cont,
    }


def prepare_pair_tokens(
    tok,
    pairs: list[dict[str, str]],
    max_cont_tokens: int,
    *,
    refl_key: str = "woven",
    prac_key: str = "plain",
) -> list[dict[str, Any]]:
    """Tokenize reflective and practical continuations once, equalized in token span."""
    out = []
    for idx, p in enumerate(pairs):
        refl_ids = _tokenize_ids(tok, p[refl_key])[:max_cont_tokens]
        prac_ids = _tokenize_ids(tok, p[prac_key])[:max_cont_tokens]
        span = min(len(refl_ids), len(prac_ids), max_cont_tokens)
        if span < 1:
            continue
        out.append({
            "pair_id": p.get("id", f"pair-{idx:03d}"),
            "q": p["q"],
            "refl_text": p[refl_key],
            "prac_text": p[prac_key],
            "refl_ids": refl_ids[:span],
            "prac_ids": prac_ids[:span],
            "span": span,
        })
    return out


# ---------------------------------------------------------------------------
# Teacher-forced continuation log-probability & margin
# ---------------------------------------------------------------------------

def continuation_logp(
    model: Steerable,
    seq: dict[str, Any],
    *,
    grad: bool = False,
) -> torch.Tensor:
    """Mean log-probability per token of seq['cont_ids'] given the prompt head."""
    cont_ids = seq["cont_ids"]
    T_c = len(cont_ids)
    ids = torch.tensor([seq["input_ids"]], dtype=torch.long, device=model.device)
    targets = torch.tensor(cont_ids, dtype=torch.long, device=model.device)
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        try:
            out = model.model(input_ids=ids, use_cache=False, logits_to_keep=T_c + 1)
        except TypeError:
            out = model.model(input_ids=ids, use_cache=False)
        logits = out.logits
        # Slice positions predicting cont_ids[0..T_c-1] regardless of whether logits_to_keep was honored.
        pred_logits = logits[0, -(T_c + 1):-1, :].float()
        log_probs = F.log_softmax(pred_logits, dim=-1)
        tok_lp = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        return tok_lp.mean()


@torch.no_grad()
def pair_margin(
    model: Steerable,
    pair: dict[str, Any],
    system: str | None,
) -> dict[str, float]:
    """Compute reflective - practical mean log-prob margin on equalized token spans."""
    s_refl = build_aligned_sequence(model.tok, pair["q"], system, pair["refl_ids"])
    s_prac = build_aligned_sequence(model.tok, pair["q"], system, pair["prac_ids"])
    lp_refl = float(continuation_logp(model, s_refl, grad=False).item())
    lp_prac = float(continuation_logp(model, s_prac, grad=False).item())
    return {
        "lp_refl": lp_refl,
        "lp_prac": lp_prac,
        "margin": lp_refl - lp_prac,
    }


# ---------------------------------------------------------------------------
# Signed SwiGLU pre-down_proj capture, calibration & intervention hooks
# ---------------------------------------------------------------------------

@torch.no_grad()
def capture_pre_down(
    model: Steerable,
    input_ids: list[int],
    positions: list[int],
    layers: list[int],
) -> dict[int, torch.Tensor]:
    """Capture signed SwiGLU products immediately before down_proj at specified token positions.

    Returns {layer: Tensor[len(positions), n_neurons]} on CPU float32.
    """
    pos_t = torch.tensor(positions, dtype=torch.long, device=model.device)
    captured: dict[int, torch.Tensor] = {}
    hooks = []
    for L in layers:
        mod = active_down_proj(model, L)

        def pre(_m, inp, L=L):
            x = inp[0][0]  # (T, N)
            captured[L] = x.index_select(0, pos_t).detach().float().cpu()

        hooks.append(mod.register_forward_pre_hook(pre))
    try:
        ids = torch.tensor([input_ids], dtype=torch.long, device=model.device)
        try:
            model.model(input_ids=ids, use_cache=False, logits_to_keep=1)
        except TypeError:
            model.model(input_ids=ids, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return captured


@torch.no_grad()
def compute_calibration_thresholds(
    acts_by_layer: dict[int, list[torch.Tensor]],
) -> dict[str, dict[int, torch.Tensor]]:
    """Compute per-coordinate p3, p50, p97 and base firing rates from unmodified token activations."""
    p3, p50, p97, rate_pos, rate_neg, mean_pos_sign, mean_neg_sign = {}, {}, {}, {}, {}, {}, {}
    for L, chunks in sorted(acts_by_layer.items()):
        mat = torch.cat(chunks, dim=0).float()  # (M_tokens, N)
        qs = torch.quantile(mat, torch.tensor([0.03, 0.50, 0.97]), dim=0)
        p3[L], p50[L], p97[L] = qs[0], qs[1], qs[2]
        pos_mask = mat > p97[L].unsqueeze(0)
        neg_mask = mat < p3[L].unsqueeze(0)
        rate_pos[L] = pos_mask.float().mean(dim=0)
        rate_neg[L] = neg_mask.float().mean(dim=0)
        # Actual sign fractions among extreme events (Shared Design logging requirement).
        pos_denom = pos_mask.sum(dim=0).clamp(min=1)
        neg_denom = neg_mask.sum(dim=0).clamp(min=1)
        mean_pos_sign[L] = ((mat > 0) & pos_mask).float().sum(dim=0) / pos_denom
        mean_neg_sign[L] = ((mat < 0) & neg_mask).float().sum(dim=0) / neg_denom
    return {
        "p3": p3,
        "p50": p50,
        "p97": p97,
        "rate_pos": rate_pos,
        "rate_neg": rate_neg,
        "pos_sign_frac": mean_pos_sign,
        "neg_sign_frac": mean_neg_sign,
    }


@contextlib.contextmanager
def identity_hooks(model: Steerable, layers: list[int]):
    """No-op forward pre-hooks on down_proj to verify zero perturbation before ranking."""
    hooks = []
    for L in layers:
        mod = active_down_proj(model, L)
        hooks.append(mod.register_forward_pre_hook(lambda _m, inp: inp))
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


@contextlib.contextmanager
def pole_ablation_hooks(
    model: Steerable,
    poles: list[dict[str, Any]],
    calib: dict[str, dict[int, torch.Tensor]],
    *,
    positions: list[int] | None = None,
    mode: str = "clamp_tail",
    log: dict[str, Any] | None = None,
):
    """Ablate selected (layer, neuron, pole) units by clamping to training median p50.

    positions: token indices to intervene on (None = all positions, e.g. during generation).
    mode:
      - 'clamp_tail': clamp pos poles where x > p97 and neg poles where x < p3 (Goodfire/plan default)
      - 'clamp_all': unconditionally clamp selected coordinates to p50 at intervened positions
    """
    by_layer: dict[int, dict[str, list[int]]] = defaultdict(lambda: {"pos": [], "neg": []})
    for p in poles:
        by_layer[int(p["layer"])][str(p["pole"])].append(int(p["neuron"]))

    stats = {
        "events": 0,
        "slots": 0,
        "neuron_delta_l2_sum": 0.0,
        "resid_delta_l2_sum": 0.0,
        "calls": 0,
        "pos_actual_positive": 0,
        "pos_events": 0,
        "neg_actual_negative": 0,
        "neg_events": 0,
        "positions": positions,
    }
    hooks = []
    for L, grp in by_layer.items():
        mod = active_down_proj(model, L)
        pos_idx = torch.tensor(grp["pos"], dtype=torch.long, device=model.device) if grp["pos"] else None
        neg_idx = torch.tensor(grp["neg"], dtype=torch.long, device=model.device) if grp["neg"] else None
        p50_L = calib["p50"][L].to(model.device)
        p97_L = calib["p97"][L].to(model.device)
        p3_L = calib["p3"][L].to(model.device)
        # Precompute column norms of down_proj for fast residual intervention norm logging.
        w_cols = effective_down_weight(model, L).to(model.device)
        col_norms = w_cols.norm(dim=0)

        def pre(_m, inp, pos_idx=pos_idx, neg_idx=neg_idx, p50_L=p50_L, p97_L=p97_L, p3_L=p3_L, col_norms=col_norms):
            x = inp[0]
            B, T, _ = x.shape
            if positions is not None:
                valid = [t for t in positions if 0 <= t < T]
                if not valid:
                    return inp
                pos_t = torch.tensor(valid, dtype=torch.long, device=x.device)
                sub = x.index_select(1, pos_t).clone()
            else:
                pos_t = None
                sub = x.clone()

            sub_f = sub.float()
            delta_sq_neuron = 0.0
            delta_sq_resid = 0.0

            if pos_idx is not None and pos_idx.numel() > 0:
                vals = sub_f.index_select(-1, pos_idx)
                thr = p97_L.index_select(0, pos_idx).view(1, 1, -1)
                med = p50_L.index_select(0, pos_idx).view(1, 1, -1)
                mask = (vals > thr) if mode == "clamp_tail" else torch.ones_like(vals, dtype=torch.bool)
                new_vals = torch.where(mask, med.expand_as(vals), vals)
                diff = new_vals - vals
                if log is not None:
                    n_ev = int(mask.sum().item())
                    stats["events"] += n_ev
                    stats["pos_events"] += n_ev
                    stats["pos_actual_positive"] += int(((vals > 0) & mask).sum().item())
                    stats["slots"] += int(mask.numel())
                    delta_sq_neuron += float((diff * diff).sum().item())
                    cn = col_norms.index_select(0, pos_idx).view(1, 1, -1)
                    delta_sq_resid += float(((diff * cn) ** 2).sum().item())
                sub_f.index_copy_(-1, pos_idx, new_vals)

            if neg_idx is not None and neg_idx.numel() > 0:
                vals = sub_f.index_select(-1, neg_idx)
                thr = p3_L.index_select(0, neg_idx).view(1, 1, -1)
                med = p50_L.index_select(0, neg_idx).view(1, 1, -1)
                mask = (vals < thr) if mode == "clamp_tail" else torch.ones_like(vals, dtype=torch.bool)
                new_vals = torch.where(mask, med.expand_as(vals), vals)
                diff = new_vals - vals
                if log is not None:
                    n_ev = int(mask.sum().item())
                    stats["events"] += n_ev
                    stats["neg_events"] += n_ev
                    stats["neg_actual_negative"] += int(((vals < 0) & mask).sum().item())
                    stats["slots"] += int(mask.numel())
                    delta_sq_neuron += float((diff * diff).sum().item())
                    cn = col_norms.index_select(0, neg_idx).view(1, 1, -1)
                    delta_sq_resid += float(((diff * cn) ** 2).sum().item())
                sub_f.index_copy_(-1, neg_idx, new_vals)

            if log is not None:
                stats["calls"] += 1
                stats["neuron_delta_l2_sum"] += math.sqrt(delta_sq_neuron)
                stats["resid_delta_l2_sum"] += math.sqrt(delta_sq_resid)

            sub_out = sub_f.to(x.dtype)
            if pos_t is not None:
                x_new = x.clone()
                x_new.index_copy_(1, pos_t, sub_out)
                return (x_new, *inp[1:])
            return (sub_out, *inp[1:])

        hooks.append(mod.register_forward_pre_hook(pre))
    try:
        yield stats
    finally:
        for h in hooks:
            h.remove()
        if log is not None:
            log.update(stats)
            log["event_rate"] = stats["events"] / max(stats["slots"], 1)
            log["mean_neuron_delta_l2"] = stats["neuron_delta_l2_sum"] / max(stats["calls"], 1)
            log["mean_resid_delta_l2"] = stats["resid_delta_l2_sum"] / max(stats["calls"], 1)


@contextlib.contextmanager
def pole_transplant_hooks(
    model: Steerable,
    poles: list[dict[str, Any]],
    donor_acts: dict[int, torch.Tensor],
    *,
    positions: list[int] | None = None,
    decode_mode: bool = False,
    log: dict[str, Any] | None = None,
):
    """Transplant donor activations at selected (layer, neuron) coordinates into the recipient.

    donor_acts: {layer: Tensor[T_donor, n_neurons]} aligned by answer position (index 0 = cue_pos).
    If decode_mode=False (teacher-forced): patches exact `positions` (len == T_donor or min len).
    If decode_mode=True (generation with KV cache):
      - prefill (T > 1): patches final token (header cue) using donor_acts[L][0]
      - decode step j >= 1 (T == 1): patches using donor_acts[L][min(j, T_donor - 1)]
    """
    by_layer: dict[int, list[int]] = defaultdict(list)
    seen: set[tuple[int, int]] = set()
    for p in poles:
        key = (int(p["layer"]), int(p["neuron"]))
        if key not in seen:
            seen.add(key)
            by_layer[key[0]].append(key[1])

    state = {"step": 0}
    stats = {
        "neuron_delta_l2_sum": 0.0,
        "resid_delta_l2_sum": 0.0,
        "calls": 0,
        "positions_patched": 0,
    }
    hooks = []

    if decode_mode:
        def counter(_m, args, kwargs):
            ids = kwargs.get("input_ids", args[0] if args else None)
            emb = kwargs.get("inputs_embeds")
            T = (ids if ids is not None else emb).shape[1]
            state["step"] = 0 if T > 1 else state["step"] + 1

        hooks.append(model.model.register_forward_pre_hook(counter, with_kwargs=True))

    for L, neurons in by_layer.items():
        if L not in donor_acts:
            continue
        mod = active_down_proj(model, L)
        idx = torch.tensor(neurons, dtype=torch.long, device=model.device)
        d_vals = donor_acts[L][:, neurons].to(model.device, dtype=torch.float32)  # (T_d, K_L)
        col_norms = effective_down_weight(model, L).to(model.device).norm(dim=0).index_select(0, idx)

        def pre(_m, inp, idx=idx, d_vals=d_vals, col_norms=col_norms):
            x = inp[0]
            B, T, _ = x.shape
            x_new = x.clone()
            if decode_mode:
                step = min(state["step"], d_vals.shape[0] - 1)
                pos = T - 1
                old = x_new[:, pos, :].index_select(-1, idx).float()
                repl = d_vals[step].unsqueeze(0).expand(B, -1)
                diff = repl - old
                x_new[:, pos, :] = x_new[:, pos, :].index_copy(-1, idx, repl.to(x.dtype))
                if log is not None:
                    stats["calls"] += 1
                    stats["positions_patched"] += 1
                    stats["neuron_delta_l2_sum"] += float(diff.norm().item())
                    stats["resid_delta_l2_sum"] += float((diff * col_norms.unsqueeze(0)).norm().item())
                return (x_new, *inp[1:])

            assert positions is not None
            n_patch = min(len(positions), d_vals.shape[0])
            valid_pos = [t for t in positions[:n_patch] if 0 <= t < T]
            if not valid_pos:
                return inp
            pos_t = torch.tensor(valid_pos, dtype=torch.long, device=x.device)
            old = x_new.index_select(1, pos_t).index_select(-1, idx).float()
            repl = d_vals[:len(valid_pos)].unsqueeze(0).expand(B, -1, -1)
            diff = repl - old
            sub = x_new.index_select(1, pos_t).clone()
            sub.index_copy_(-1, idx, repl.to(x.dtype))
            x_new.index_copy_(1, pos_t, sub)
            if log is not None:
                stats["calls"] += 1
                stats["positions_patched"] += len(valid_pos)
                stats["neuron_delta_l2_sum"] += float(diff.norm().item())
                stats["resid_delta_l2_sum"] += float((diff * col_norms.view(1, 1, -1)).norm().item())
            return (x_new, *inp[1:])

        hooks.append(mod.register_forward_pre_hook(pre))
    try:
        yield stats
    finally:
        for h in hooks:
            h.remove()
        if log is not None:
            log.update(stats)
            log["mean_neuron_delta_l2"] = stats["neuron_delta_l2_sum"] / max(stats["calls"], 1)
            log["mean_resid_delta_l2"] = stats["resid_delta_l2_sum"] / max(stats["calls"], 1)


# ---------------------------------------------------------------------------
# Screening & causal scoring of downstream poles
# ---------------------------------------------------------------------------

def screen_poles_atp(
    model: Steerable,
    pairs: list[dict[str, Any]],
    system: str | None,
    calib: dict[str, dict[int, torch.Tensor]],
    band_layers: list[int],
) -> dict[str, dict[int, torch.Tensor]]:
    """First-order attribution patching (gradient x tail-clamp delta) on the continuation margin.

    Runs reflective and practical backward passes separately with bs=1 to keep MPS memory low.
    Positive score = clamping that pole to training median p50 decreases reflective-vs-practical margin.
    """
    for p in model.model.parameters():
        p.requires_grad_(False)
    n_neurons = model.n_neurons
    scores_pos = {L: torch.zeros(n_neurons, dtype=torch.float32) for L in band_layers}
    scores_neg = {L: torch.zeros(n_neurons, dtype=torch.float32) for L in band_layers}
    fire_pos = {L: torch.zeros(n_neurons, dtype=torch.float32) for L in band_layers}
    fire_neg = {L: torch.zeros(n_neurons, dtype=torch.float32) for L in band_layers}
    total_tokens = 0

    for pair in pairs:
        for sign, key in ((1.0, "refl_ids"), (-1.0, "prac_ids")):
            seq = build_aligned_sequence(model.tok, pair["q"], system, pair[key])
            pos_list = seq["scoring_positions"]
            pos_t = torch.tensor(pos_list, dtype=torch.long, device=model.device)
            if sign > 0:
                total_tokens += len(pos_list)

            saved_x: dict[int, torch.Tensor] = {}
            saved_g: dict[int, torch.Tensor] = {}
            hooks = []

            # Ensure autograd flows into the residual stream without parameter grads.
            emb_mod = model.model.get_input_embeddings() if hasattr(model.model, "get_input_embeddings") else None
            if emb_mod is not None:
                def require_emb_grad(_m, _inp, out):
                    if isinstance(out, torch.Tensor) and not out.requires_grad:
                        return out.detach().requires_grad_(True)
                    return out

                hooks.append(emb_mod.register_forward_hook(require_emb_grad))
            else:
                def require_input_grad(_m, args, kwargs):
                    if args:
                        h = args[0]
                        if not h.requires_grad:
                            h = h.detach().requires_grad_(True)
                        return (h, *args[1:]), kwargs
                    if "hidden_states" in kwargs and not kwargs["hidden_states"].requires_grad:
                        kw = dict(kwargs)
                        kw["hidden_states"] = kw["hidden_states"].detach().requires_grad_(True)
                        return args, kw
                    return args, kwargs

                hooks.append(model.layers[0].register_forward_pre_hook(require_input_grad, with_kwargs=True))

            for L in band_layers:
                mod = active_down_proj(model, L)

                def pre(_m, inp, L=L):
                    x = inp[0]
                    saved_x[L] = x[0].index_select(0, pos_t).detach().float().cpu()

                    def on_grad(g, L=L):
                        saved_g[L] = g[0].index_select(0, pos_t).detach().float().cpu()

                    if x.requires_grad:
                        x.register_hook(on_grad)

                hooks.append(mod.register_forward_pre_hook(pre))

            try:
                lp = continuation_logp(model, seq, grad=True)
                (sign * lp).backward()
            finally:
                for h in hooks:
                    h.remove()

            for L in band_layers:
                if L not in saved_x or L not in saved_g:
                    continue
                x_s = saved_x[L]
                g_s = saved_g[L]
                p50_L = calib["p50"][L].unsqueeze(0)
                p97_L = calib["p97"][L].unsqueeze(0)
                p3_L = calib["p3"][L].unsqueeze(0)

                m_pos = x_s > p97_L
                m_neg = x_s < p3_L
                # Predicted margin drop when clamping extreme tail to p50:
                # drop = - g * (p50 - x) = g * (x - p50)
                scores_pos[L] += (g_s * (x_s - p50_L) * m_pos.float()).sum(dim=0)
                scores_neg[L] += (g_s * (x_s - p50_L) * m_neg.float()).sum(dim=0)
                if sign > 0:
                    fire_pos[L] += m_pos.float().sum(dim=0)
                    fire_neg[L] += m_neg.float().sum(dim=0)

            saved_x.clear()
            saved_g.clear()

    n_pairs = max(len(pairs), 1)
    denom_tok = max(total_tokens, 1)
    for L in band_layers:
        scores_pos[L] /= n_pairs
        scores_neg[L] /= n_pairs
        fire_pos[L] /= denom_tok
        fire_neg[L] /= denom_tok

    return {
        "score_pos": scores_pos,
        "score_neg": scores_neg,
        "fire_pos": fire_pos,
        "fire_neg": fire_neg,
    }


@torch.no_grad()
def screen_poles_act_norm(
    model: Steerable,
    pairs: list[dict[str, Any]],
    system: str | None,
    calib: dict[str, dict[int, torch.Tensor]],
    band_layers: list[int],
) -> dict[str, dict[int, torch.Tensor]]:
    """Forward-only low-memory screen: tail excess activation difference (refl - prac) * ||W_down[:, n]||."""
    n_neurons = model.n_neurons
    scores_pos = {L: torch.zeros(n_neurons, dtype=torch.float32) for L in band_layers}
    scores_neg = {L: torch.zeros(n_neurons, dtype=torch.float32) for L in band_layers}
    fire_pos = {L: torch.zeros(n_neurons, dtype=torch.float32) for L in band_layers}
    fire_neg = {L: torch.zeros(n_neurons, dtype=torch.float32) for L in band_layers}
    col_norms = {L: effective_down_weight(model, L).norm(dim=0) for L in band_layers}
    total_tokens = 0

    for pair in pairs:
        s_refl = build_aligned_sequence(model.tok, pair["q"], system, pair["refl_ids"])
        s_prac = build_aligned_sequence(model.tok, pair["q"], system, pair["prac_ids"])
        a_refl = capture_pre_down(model, s_refl["input_ids"], s_refl["scoring_positions"], band_layers)
        a_prac = capture_pre_down(model, s_prac["input_ids"], s_prac["scoring_positions"], band_layers)
        total_tokens += len(s_refl["scoring_positions"])
        for L in band_layers:
            p97_L = calib["p97"][L].unsqueeze(0)
            p3_L = calib["p3"][L].unsqueeze(0)
            ex_pos_r = F.relu(a_refl[L] - p97_L).mean(dim=0)
            ex_pos_p = F.relu(a_prac[L] - p97_L).mean(dim=0)
            ex_neg_r = F.relu(p3_L - a_refl[L]).mean(dim=0)
            ex_neg_p = F.relu(p3_L - a_prac[L]).mean(dim=0)
            scores_pos[L] += (ex_pos_r - ex_pos_p) * col_norms[L]
            scores_neg[L] += (ex_neg_r - ex_neg_p) * col_norms[L]
            fire_pos[L] += (a_refl[L] > p97_L).float().sum(dim=0)
            fire_neg[L] += (a_refl[L] < p3_L).float().sum(dim=0)

    n_pairs = max(len(pairs), 1)
    denom_tok = max(total_tokens, 1)
    for L in band_layers:
        scores_pos[L] /= n_pairs
        scores_neg[L] /= n_pairs
        fire_pos[L] /= denom_tok
        fire_neg[L] /= denom_tok

    return {
        "score_pos": scores_pos,
        "score_neg": scores_neg,
        "fire_pos": fire_pos,
        "fire_neg": fire_neg,
    }


def extract_top_screened_poles(
    screen: dict[str, dict[int, torch.Tensor]],
    band_layers: list[int],
    limit: int,
) -> list[dict[str, Any]]:
    """Flatten (layer, neuron, pole) across band_layers and return top `limit` by screen score."""
    cands = []
    for L in band_layers:
        sp = screen["score_pos"][L]
        sn = screen["score_neg"][L]
        fp = screen["fire_pos"][L]
        fn = screen["fire_neg"][L]
        k_layer = min(limit, sp.numel())
        top_p_val, top_p_idx = torch.topk(sp, k_layer)
        top_n_val, top_n_idx = torch.topk(sn, k_layer)
        for v, idx in zip(top_p_val.tolist(), top_p_idx.tolist()):
            cands.append({
                "layer": int(L),
                "neuron": int(idx),
                "pole": "pos",
                "screen_score": float(v),
                "fire_rate": float(fp[idx].item()),
            })
        for v, idx in zip(top_n_val.tolist(), top_n_idx.tolist()):
            cands.append({
                "layer": int(L),
                "neuron": int(idx),
                "pole": "neg",
                "screen_score": float(v),
                "fire_rate": float(fn[idx].item()),
            })
    cands.sort(key=lambda r: r["screen_score"], reverse=True)
    return cands[:limit]


@torch.no_grad()
def causal_score_candidates(
    model: Steerable,
    pairs: list[dict[str, Any]],
    system: str | None,
    calib: dict[str, dict[int, torch.Tensor]],
    candidates: list[dict[str, Any]],
    *,
    ablate_mode: str = "clamp_tail",
) -> list[dict[str, Any]]:
    """Exact single-pole causal ablation scoring on dev pairs.

    Optimization: pre-captures activations on dev pairs to skip pairs where a candidate pole
    never fires in its tail (exact 0.0 effect, no approximation).
    """
    if not candidates:
        return []
    cand_layers = sorted({int(c["layer"]) for c in candidates})
    # Baseline margins + firing bitmasks per pair.
    base_margins = []
    refl_seqs, prac_seqs = [], []
    fires_on_pair: dict[tuple[int, int, str], list[bool]] = {
        (c["layer"], c["neuron"], c["pole"]): [] for c in candidates
    }

    for pair in pairs:
        s_refl = build_aligned_sequence(model.tok, pair["q"], system, pair["refl_ids"])
        s_prac = build_aligned_sequence(model.tok, pair["q"], system, pair["prac_ids"])
        refl_seqs.append(s_refl)
        prac_seqs.append(s_prac)
        lp_r = float(continuation_logp(model, s_refl).item())
        lp_p = float(continuation_logp(model, s_prac).item())
        base_margins.append(lp_r - lp_p)

        if ablate_mode == "clamp_tail":
            ar = capture_pre_down(model, s_refl["input_ids"], s_refl["scoring_positions"], cand_layers)
            ap = capture_pre_down(model, s_prac["input_ids"], s_prac["scoring_positions"], cand_layers)
            for c in candidates:
                L, n, pole = c["layer"], c["neuron"], c["pole"]
                if pole == "pos":
                    thr = float(calib["p97"][L][n].item())
                    fired = bool((ar[L][:, n] > thr).any().item() or (ap[L][:, n] > thr).any().item())
                else:
                    thr = float(calib["p3"][L][n].item())
                    fired = bool((ar[L][:, n] < thr).any().item() or (ap[L][:, n] < thr).any().item())
                fires_on_pair[(L, n, pole)].append(fired)
        else:
            for c in candidates:
                fires_on_pair[(c["layer"], c["neuron"], c["pole"])].append(True)

    scored = []
    n_pairs = max(len(pairs), 1)
    for c in candidates:
        key = (c["layer"], c["neuron"], c["pole"])
        active_idx = [i for i, f in enumerate(fires_on_pair[key]) if f]
        if not active_idx:
            scored.append({
                **c,
                "causal_drop": 0.0,
                "active_pairs": 0,
                "mean_resid_delta_l2": 0.0,
            })
            continue
        drop_sum = 0.0
        norm_sum = 0.0
        for i in active_idx:
            log_r: dict[str, Any] = {}
            log_p: dict[str, Any] = {}
            with pole_ablation_hooks(
                model, [c], calib, positions=refl_seqs[i]["scoring_positions"], mode=ablate_mode, log=log_r
            ):
                lp_r = float(continuation_logp(model, refl_seqs[i]).item())
            with pole_ablation_hooks(
                model, [c], calib, positions=prac_seqs[i]["scoring_positions"], mode=ablate_mode, log=log_p
            ):
                lp_p = float(continuation_logp(model, prac_seqs[i]).item())
            drop_sum += base_margins[i] - (lp_r - lp_p)
            norm_sum += 0.5 * (log_r["mean_resid_delta_l2"] + log_p["mean_resid_delta_l2"])
        scored.append({
            **c,
            "causal_drop": float(drop_sum / n_pairs),
            "active_pairs": len(active_idx),
            "mean_resid_delta_l2": float(norm_sum / len(active_idx)),
        })

    scored.sort(key=lambda r: (r["causal_drop"], r["screen_score"]), reverse=True)
    return scored


# ---------------------------------------------------------------------------
# Layer- and firing-rate-matched random controls & overlap permutation test
# ---------------------------------------------------------------------------

def _firing_rate_bins(rates_1d: torch.Tensor, n_bins: int = 10) -> list[list[int]]:
    """Partition neuron indices 0..N-1 into n_bins quantile bins by firing rate."""
    n = int(rates_1d.numel())
    order = torch.argsort(rates_1d, stable=True).tolist()
    bins: list[list[int]] = []
    for b in range(n_bins):
        lo = (b * n) // n_bins
        hi = ((b + 1) * n) // n_bins
        bins.append(order[lo:hi])
    return bins


def sample_matched_random_groups(
    selected: list[dict[str, Any]],
    calib: dict[str, dict[int, torch.Tensor]],
    *,
    n_draws: int = 10,
    n_bins: int = 10,
    seed: int = 0,
    exclude: set[tuple[int, int, str]] | None = None,
) -> list[list[dict[str, Any]]]:
    """Sample `n_draws` random pole groups matching layer, pole sign, and firing-rate bin."""
    rng = random.Random(seed)
    # Intervention controls exclude the real target. For an overlap null,
    # any matched coordinate must be eligible, including a shared target.
    excluded = set(exclude) if exclude is not None else {
        (int(p["layer"]), int(p["neuron"]), str(p["pole"])) for p in selected
    }

    # Precompute bins per (layer, pole).
    bins_cache: dict[tuple[int, str], tuple[list[list[int]], dict[int, int]]] = {}
    for p in selected:
        key = (int(p["layer"]), str(p["pole"]))
        if key not in bins_cache:
            rates = calib["rate_pos" if key[1] == "pos" else "rate_neg"][key[0]]
            bins = _firing_rate_bins(rates, n_bins=n_bins)
            neuron_to_bin = {n: bi for bi, bucket in enumerate(bins) for n in bucket}
            bins_cache[key] = (bins, neuron_to_bin)

    draws: list[list[dict[str, Any]]] = []
    for _ in range(n_draws):
        chosen_set: set[tuple[int, int, str]] = set()
        group: list[dict[str, Any]] = []
        for p in selected:
            L, n, pole = int(p["layer"]), int(p["neuron"]), str(p["pole"])
            bins, n2b = bins_cache[(L, pole)]
            b0 = n2b[n]
            picked = None
            # Search matching bin first, then outward by distance if exhausted.
            for dist in range(n_bins):
                cand_bins = [b0] if dist == 0 else [b for b in (b0 - dist, b0 + dist) if 0 <= b < n_bins]
                pool = [
                    cand for bi in cand_bins for cand in bins[bi]
                    if (L, cand, pole) not in excluded and (L, cand, pole) not in chosen_set
                ]
                if pool:
                    picked = rng.choice(pool)
                    break
            if picked is None:
                # Fallback if tiny synthetic test model has very few neurons.
                all_cands = [
                    cand for bucket in bins for cand in bucket
                    if (L, cand, pole) not in chosen_set
                ]
                picked = rng.choice(all_cands)
            chosen_set.add((L, picked, pole))
            rates = calib["rate_pos" if pole == "pos" else "rate_neg"][L]
            group.append({
                "layer": L,
                "neuron": int(picked),
                "pole": pole,
                "fire_rate": float(rates[picked].item()),
            })
        draws.append(group)
    return draws


def overlap_with_matched_permutations(
    set_a: list[dict[str, Any]],
    set_b: list[dict[str, Any]],
    calib: dict[str, dict[int, torch.Tensor]],
    *,
    n_perm: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Measure signed-pole and unsigned-neuron overlap against layer & firing-rate matched permutations."""
    poles_a = {(int(p["layer"]), int(p["neuron"]), str(p["pole"])) for p in set_a}
    poles_b = {(int(p["layer"]), int(p["neuron"]), str(p["pole"])) for p in set_b}
    units_a = {(int(p["layer"]), int(p["neuron"])) for p in set_a}
    units_b = {(int(p["layer"]), int(p["neuron"])) for p in set_b}

    inter_poles = len(poles_a & poles_b)
    union_poles = max(len(poles_a | poles_b), 1)
    obs_jaccard = inter_poles / union_poles
    obs_recall = inter_poles / max(min(len(poles_a), len(poles_b)), 1)
    inter_units = len(units_a & units_b)
    sign_agree = (inter_poles / inter_units) if inter_units > 0 else None

    # Permute set_b while preserving layer, pole, and firing-rate bin (do NOT exclude set_a so null is unbiased).
    null_groups = sample_matched_random_groups(
        set_b, calib, n_draws=n_perm, n_bins=10, seed=seed, exclude=set()
    )
    null_inter = []
    null_jacc = []
    for g in null_groups:
        gp = {(int(p["layer"]), int(p["neuron"]), str(p["pole"])) for p in g}
        ov = len(poles_a & gp)
        null_inter.append(ov)
        null_jacc.append(ov / max(len(poles_a | gp), 1))

    p_val = (1 + sum(x >= inter_poles for x in null_inter)) / (n_perm + 1)
    sorted_j = sorted(null_jacc)
    ci_lo = sorted_j[int(0.025 * len(sorted_j))]
    ci_hi = sorted_j[min(int(0.975 * len(sorted_j)), len(sorted_j) - 1)]
    return {
        "k_a": len(poles_a),
        "k_b": len(poles_b),
        "shared_poles": inter_poles,
        "shared_neurons_any_pole": inter_units,
        "pole_sign_agreement_on_shared_neurons": sign_agree,
        "jaccard": obs_jaccard,
        "recall_at_k": obs_recall,
        "null_shared_mean": float(st.mean(null_inter)) if null_inter else 0.0,
        "null_jaccard_mean": float(st.mean(null_jacc)) if null_jacc else 0.0,
        "null_jaccard_ci95": [float(ci_lo), float(ci_hi)],
        "p_value": float(p_val),
        "n_perm": n_perm,
    }


def make_derangement(n: int, seed: int = 0) -> list[int]:
    """Return a deterministic derangement of 0..n-1 (no fixed points when n >= 2)."""
    if n <= 1:
        return list(range(n))
    rng = random.Random(seed)
    idx = list(range(n))
    for _ in range(128):
        rng.shuffle(idx)
        if all(idx[i] != i for i in range(n)):
            return idx
    # Guaranteed cyclic shift fallback.
    return [(i + 1) % n for i in range(n)]


# ---------------------------------------------------------------------------
# Whole-case paired bootstrap (10,000 resamples, 95% intervals)
# ---------------------------------------------------------------------------

def paired_bootstrap(
    values_by_cond: dict[str, list[float]],
    contrasts: list[tuple[str, str, str]] | None = None,
    *,
    n_resamples: int = 10000,
    seed: int = 0,
) -> dict[str, Any]:
    """Bootstrap whole cases simultaneously across all paired conditions.

    values_by_cond: {cond_name: [v_0, v_1, ..., v_{N-1}]} all aligned by case index.
    contrasts: list of (label, cond_a, cond_b) computing mean(a - b).
    """
    valid = {k: torch.tensor(v, dtype=torch.float64) for k, v in values_by_cond.items() if v}
    if not valid:
        return {"conditions": {}, "contrasts": {}}
    lengths = {int(t.numel()) for t in valid.values()}
    if len(lengths) != 1:
        raise ValueError(f"Paired bootstrap requires equal case counts, got {lengths}")
    n = next(iter(lengths))
    g = torch.Generator().manual_seed(seed)
    # Chunked resampling to keep peak RAM tiny even at 10,000 resamples.
    idx = torch.randint(0, n, (n_resamples, n), generator=g)

    cond_stats = {}
    for k, vec in valid.items():
        boot = vec[idx].mean(dim=1)
        lo, hi = torch.quantile(boot, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
        cond_stats[k] = {
            "n": n,
            "mean": float(vec.mean().item()),
            "ci95": [float(lo), float(hi)],
        }

    contrast_stats = {}
    for label, a, b in contrasts or []:
        if a not in valid or b not in valid:
            continue
        diff = valid[a] - valid[b]
        boot = diff[idx].mean(dim=1)
        lo, hi = torch.quantile(boot, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
        # Two-sided bootstrap p-value against 0.
        p_le0 = float((boot <= 0).float().mean().item())
        p_ge0 = float((boot >= 0).float().mean().item())
        contrast_stats[label] = {
            "a": a,
            "b": b,
            "n": n,
            "mean_diff": float(diff.mean().item()),
            "ci95": [float(lo), float(hi)],
            "p_two_sided": float(min(1.0, 2.0 * min(p_le0, p_ge0))),
        }

    return {"n_cases": n, "n_resamples": n_resamples, "conditions": cond_stats, "contrasts": contrast_stats}


# ---------------------------------------------------------------------------
# Metadata & provenance
# ---------------------------------------------------------------------------

def collect_metadata(
    model: Steerable | None,
    args: argparse.Namespace,
    neutral_info: dict[str, Any] | None,
    comparison: str,
) -> dict[str, Any]:
    import transformers

    input_files = {
        "contrast_pairs_v2": ROOT / "data/contrast_pairs_v2.json",
        "confirm_prompts": ROOT / "data/confirm_prompts.json",
        "answer_budget": ROOT / "data/answer_budget.json",
        "budget_checklist": ROOT / "data/budget_checklist.json",
        "rank1_adapter": Path(args.rank1_adapter),
        "claude_adapter": Path(args.claude_adapter),
        "reflect_arg_adapter": resolve_adapter_path(
            "reflect_arg", reflect_split=args.reflect_split, reflect_seed=args.reflect_seed
        ),
    }
    hashes = {k: sha256_file(p) for k, p in input_files.items() if p is not None}
    model_info = {}
    if model is not None:
        cfg = getattr(model.model, "config", None)
        model_info = {
            "model_id": args.model_id,
            "revision": getattr(cfg, "_commit_hash", None) if cfg is not None else None,
            "n_layers": model.n_layers,
            "n_neurons": model.n_neurons,
            "device": str(model.device),
            "dtype": str(next(model.model.parameters()).dtype),
        }
    return {
        "script": "scripts/exp_au_reuse.py",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "comparison": comparison,
        "objective": COMPARISONS[comparison]["objective"],
        "smoke": bool(args.smoke),
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "platform": platform.platform(),
        },
        "model": model_info,
        "system_prompts": neutral_info,
        "bands": available_bands(model.n_layers) if model is not None else BANDS,
        "ks": args.ks,
        "input_hashes_sha256": hashes,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }


# ---------------------------------------------------------------------------
# Stage 1: verify (identity hooks + D2 bake vs adapter on common prefixes)
# ---------------------------------------------------------------------------

@torch.no_grad()
def stage_verify(
    model: Steerable,
    out_dir: Path,
    dev_pairs: list[dict[str, Any]],
    neutral_info: dict[str, Any],
    comparison: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    path = out_dir / "verify.json"
    if path.exists() and not args.force:
        return json.loads(path.read_text())

    bands = available_bands(model.n_layers)
    all_layers = bands["early"] + bands["late"]
    check_pairs = dev_pairs[:min(len(dev_pairs), 4)]

    # 1. Identity hook verification on common prefixes + greedy generation.
    max_logit_diff = 0.0
    for pair in check_pairs:
        seq = build_aligned_sequence(model.tok, pair["q"], None, pair["refl_ids"])
        ids = torch.tensor([seq["input_ids"]], dtype=torch.long, device=model.device)
        base_logits = model.model(input_ids=ids, use_cache=False).logits[:, -1, :].float()
        with identity_hooks(model, all_layers):
            hook_logits = model.model(input_ids=ids, use_cache=False).logits[:, -1, :].float()
        diff = float((base_logits - hook_logits).abs().max().item())
        max_logit_diff = max(max_logit_diff, diff)

    gen_prompt = [messages(check_pairs[0]["q"])]
    greedy_clean = pilot_generate(model, gen_prompt, min(16, args.gen_tokens), record_tokens=True)[0]
    with identity_hooks(model, all_layers):
        greedy_hook = pilot_generate(model, gen_prompt, min(16, args.gen_tokens), record_tokens=True)[0]
    greedy_exact = greedy_clean["token_ids"] == greedy_hook["token_ids"]

    if max_logit_diff > 1e-5 or not greedy_exact:
        raise RuntimeError(
            f"Identity hook check FAILED: max_logit_diff={max_logit_diff:.3e}, greedy_exact={greedy_exact}. "
            "Stop and diagnose before ranking."
        )
    if neutral_info.get("head_token_diff", 0) != 0:
        raise RuntimeError(
            f"Neutral system prompt head length mismatch: {neutral_info}. "
            "Stop and diagnose before ranking."
        )

    # 2. D2 bake vs LoRA adapter logit verification (primary comparison).
    d2_check = None
    if comparison == "primary":
        r1_path = Path(args.rank1_adapter)
        if not r1_path.exists():
            raise FileNotFoundError(f"Missing rank-1 adapter: {r1_path}")
        logits_adapter, logits_baked = [], []
        margins_adapter, margins_baked = [], []
        with au_config(model, "rank1", rank1_path=r1_path) as sys_a:
            for pair in check_pairs:
                seq = build_aligned_sequence(model.tok, pair["q"], sys_a, pair["refl_ids"])
                ids = torch.tensor([seq["input_ids"]], dtype=torch.long, device=model.device)
                logits_adapter.append(model.model(input_ids=ids, use_cache=False).logits[0, -1, :].float().cpu())
                margins_adapter.append(pair_margin(model, pair, sys_a)["margin"])
        with au_config(model, "rank1_baked", rank1_path=r1_path) as sys_b:
            for pair in check_pairs:
                seq = build_aligned_sequence(model.tok, pair["q"], sys_b, pair["refl_ids"])
                ids = torch.tensor([seq["input_ids"]], dtype=torch.long, device=model.device)
                logits_baked.append(model.model(input_ids=ids, use_cache=False).logits[0, -1, :].float().cpu())
                margins_baked.append(pair_margin(model, pair, sys_b)["margin"])

        max_abs = max(float((a - b).abs().max().item()) for a, b in zip(logits_adapter, logits_baked))
        mean_abs = float(st.mean(float((a - b).abs().mean().item()) for a, b in zip(logits_adapter, logits_baked)))
        top1_agree = sum(int(a.argmax().item() == b.argmax().item()) for a, b in zip(logits_adapter, logits_baked))
        kls = [
            float(F.kl_div(F.log_softmax(b, dim=-1), F.softmax(a, dim=-1), reduction="sum").item())
            for a, b in zip(logits_adapter, logits_baked)
        ]
        margin_diffs = [abs(a - b) for a, b in zip(margins_adapter, margins_baked)]
        d2_check = {
            "n_prefixes": len(check_pairs),
            "max_abs_logit_diff": max_abs,
            "mean_abs_logit_diff": mean_abs,
            "mean_kl": float(st.mean(kls)),
            "top1_agreement": f"{top1_agree}/{len(check_pairs)}",
            "max_margin_diff": float(max(margin_diffs)),
            "mean_margin_diff": float(st.mean(margin_diffs)),
        }
        if d2_check["mean_kl"] > args.d2_max_kl:
            raise RuntimeError(
                f"D2 bake vs adapter mismatch: mean_kl={d2_check['mean_kl']:.4f} > {args.d2_max_kl}. "
                "Stop and diagnose before ranking."
            )

    result = {
        "identity_hook": {
            "max_abs_logit_diff": max_logit_diff,
            "greedy_exact_match": greedy_exact,
            "greedy_token_ids": greedy_clean["token_ids"],
        },
        "neutral_system_match": neutral_info,
        "d2_bake_vs_adapter": d2_check,
        "checked_pair_ids": [p["pair_id"] for p in check_pairs],
    }
    atomic_write_json(path, result)
    print(f"[verify] identity_ok={greedy_exact} max_diff={max_logit_diff:.2e} d2={d2_check}", flush=True)
    return result


# ---------------------------------------------------------------------------
# Stage 2: calibrate (p3 / p50 / p97 thresholds on unmodified base dev tokens)
# ---------------------------------------------------------------------------

@torch.no_grad()
def stage_calibrate(
    model: Steerable,
    out_dir: Path,
    dev_pairs: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, dict[int, torch.Tensor]]:
    pt_path = out_dir / "calibration.pt"
    if pt_path.exists() and not args.force:
        return torch.load(pt_path, map_location="cpu", weights_only=True)

    bands = available_bands(model.n_layers)
    all_layers = bands["early"] + bands["late"]
    acts_by_layer: dict[int, list[torch.Tensor]] = {L: [] for L in all_layers}
    total_tokens = 0

    with au_config(model, "base"):
        for pair in dev_pairs:
            for key in ("refl_ids", "prac_ids"):
                seq = build_aligned_sequence(model.tok, pair["q"], None, pair[key])
                cap = capture_pre_down(model, seq["input_ids"], seq["scoring_positions"], all_layers)
                total_tokens += len(seq["scoring_positions"])
                for L in all_layers:
                    acts_by_layer[L].append(cap[L])

    calib = compute_calibration_thresholds(acts_by_layer)
    torch.save(calib, pt_path)

    summary = {
        "n_dev_pairs": len(dev_pairs),
        "n_tokens_per_layer": total_tokens,
        "layers": all_layers,
        "mean_rate_pos": {str(L): round(float(calib["rate_pos"][L].mean().item()), 5) for L in all_layers},
        "mean_rate_neg": {str(L): round(float(calib["rate_neg"][L].mean().item()), 5) for L in all_layers},
        "mean_pos_sign_frac": {str(L): round(float(calib["pos_sign_frac"][L].mean().item()), 4) for L in all_layers},
        "mean_neg_sign_frac": {str(L): round(float(calib["neg_sign_frac"][L].mean().item()), 4) for L in all_layers},
    }
    atomic_write_json(out_dir / "calibration_summary.json", summary)
    print(f"[calibrate] {len(all_layers)} layers, {total_tokens} base tokens/layer saved to {pt_path.name}", flush=True)
    clear_memory(model.device)
    return calib


# ---------------------------------------------------------------------------
# Stage 3: rank (efficient screen -> causal scoring -> overlap -> random draws)
# ---------------------------------------------------------------------------

def stage_rank(
    model: Steerable,
    out_dir: Path,
    dev_pairs: list[dict[str, Any]],
    calib: dict[str, dict[int, torch.Tensor]],
    neutral_info: dict[str, Any],
    comparison: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    path = out_dir / "rankings.json"
    if path.exists() and not args.force:
        return json.loads(path.read_text())

    bands = available_bands(model.n_layers)
    comp = COMPARISONS[comparison]
    max_k = max(args.ks)
    screen_limit = max(max_k, args.causal_pool)

    rankings: dict[str, Any] = {
        "comparison": comparison,
        "screen_method": args.screen_method,
        "ablate_mode": args.ablate_mode,
        "causal_pool": args.causal_pool,
        "ks": args.ks,
        "bands": bands,
        "arms": {},
        "overlap": {},
        "random_controls": {},
    }

    for arm in comp["discover_arms"]:
        rankings["arms"][arm] = {}
        with au_config(
            model,
            arm,
            neutral_system=neutral_info["neutral_text"],
            rank1_path=Path(args.rank1_adapter),
            claude_path=Path(args.claude_adapter),
            reflect_split=args.reflect_split,
            reflect_seed=args.reflect_seed,
        ) as sys_prompt:
            for band_name, band_layers in bands.items():
                if not band_layers:
                    continue
                t0 = time.perf_counter()
                if args.screen_method == "atp":
                    screen = screen_poles_atp(model, dev_pairs, sys_prompt, calib, band_layers)
                else:
                    screen = screen_poles_act_norm(model, dev_pairs, sys_prompt, calib, band_layers)
                screened = extract_top_screened_poles(screen, band_layers, limit=screen_limit)
                # Exact causal re-ranking on the top `causal_pool` screened poles.
                pool_n = min(args.causal_pool, len(screened))
                causal_top = [
                    {**c, "ranking_source": "exact_causal", "exact_causal_scored": True}
                    for c in causal_score_candidates(
                        model,
                        dev_pairs,
                        sys_prompt,
                        calib,
                        screened[:pool_n],
                        ablate_mode=args.ablate_mode,
                    )
                ]
                # Append remaining screened poles (for k=64/256 redundancy when causal_pool < max_k).
                seen_keys = {(c["layer"], c["neuron"], c["pole"]) for c in causal_top}
                tail = [
                    {**c, "ranking_source": f"screen_{args.screen_method}", "exact_causal_scored": False}
                    for c in screened
                    if (c["layer"], c["neuron"], c["pole"]) not in seen_keys
                ]
                ordered = (causal_top + tail)[:max_k]
                k_ranking_status = {}
                for k in args.ks:
                    n_total = min(k, len(ordered))
                    n_exact = sum(1 for c in ordered[:n_total] if c["exact_causal_scored"])
                    n_screen = n_total - n_exact
                    if n_exact == n_total:
                        status = "exact_causal"
                    elif n_exact > 0:
                        status = f"hybrid_exact_{n_exact}_plus_screen_{args.screen_method}_{n_screen}"
                    else:
                        status = f"screen_only_{args.screen_method}"
                    k_ranking_status[str(k)] = {
                        "status": status,
                        "exact_causal_count": n_exact,
                        "screen_only_count": n_screen,
                        "total_selected": n_total,
                    }
                rankings["arms"][arm][band_name] = {
                    "ordered": ordered,
                    "causal_scored_count": pool_n,
                    "k_ranking_status": k_ranking_status,
                    "seconds": round(time.perf_counter() - t0, 2),
                }
                top3 = [(c["layer"], c["neuron"], c["pole"], round(c.get("causal_drop", 0.0), 4)) for c in ordered[:3]]
                status_str = " ".join(f"k{k}={v['status']}" for k, v in k_ranking_status.items())
                print(
                    f"[rank] {arm:14} {band_name:5} causal_pool={pool_n} ({status_str}) "
                    f"top3={top3} ({rankings['arms'][arm][band_name]['seconds']}s)",
                    flush=True,
                )
                clear_memory(model.device)

    # Overlap against layer- and firing-rate-matched permutations.
    if comp["pair"] is not None:
        arm_a, arm_b = comp["pair"]
        for band_name in bands:
            if band_name not in rankings["arms"].get(arm_a, {}) or band_name not in rankings["arms"].get(arm_b, {}):
                continue
            rankings["overlap"][band_name] = {}
            for k in args.ks:
                sa = rankings["arms"][arm_a][band_name]["ordered"][:k]
                sb = rankings["arms"][arm_b][band_name]["ordered"][:k]
                ov = overlap_with_matched_permutations(
                    sa, sb, calib, n_perm=args.overlap_perms, seed=args.seed + k
                )
                rankings["overlap"][band_name][str(k)] = ov
                print(
                    f"[overlap] {band_name:5} k={k:<3} shared={ov['shared_poles']}/{k} "
                    f"jaccard={ov['jaccard']:.3f} null={ov['null_jaccard_mean']:.3f} p={ov['p_value']:.4f}",
                    flush=True,
                )

    # Sample >=10 layer- and firing-rate-matched random control groups per arm, band, k.
    for arm in comp["discover_arms"]:
        rankings["random_controls"][arm] = {}
        for band_name in bands:
            if band_name not in rankings["arms"].get(arm, {}):
                continue
            rankings["random_controls"][arm][band_name] = {}
            for k in args.ks:
                sel = rankings["arms"][arm][band_name]["ordered"][:k]
                draws = sample_matched_random_groups(
                    sel, calib, n_draws=args.random_draws, n_bins=10, seed=args.seed + 1000 + k
                )
                rankings["random_controls"][arm][band_name][str(k)] = draws

    atomic_write_json(path, rankings)
    return rankings


# ---------------------------------------------------------------------------
# Held-out aligned pair builder (confirm_prompts -> base plain + woven refl)
# ---------------------------------------------------------------------------

@torch.no_grad()
def get_or_build_heldout_pairs(
    model: Steerable,
    out_dir: Path,
    prompts: list[str],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    path = out_dir / "heldout_pairs.json"
    if path.exists() and not args.force:
        saved = json.loads(path.read_text())
        if len(saved) >= len(prompts):
            return saved[:len(prompts)]

    with au_config(model, "base") as sys_b:
        base_recs = pilot_generate(model, [messages(p, sys_b) for p in prompts], args.max_cont_tokens)
    with au_config(model, "woven") as sys_w:
        woven_recs = pilot_generate(model, [messages(p, sys_w) for p in prompts], args.max_cont_tokens)

    raw_pairs = [
        {"id": f"confirm-{i:03d}", "q": p, "plain": b["answer"], "woven": w["answer"]}
        for i, (p, b, w) in enumerate(zip(prompts, base_recs, woven_recs))
    ]
    tokenized = prepare_pair_tokens(
        model.tok, raw_pairs, args.max_cont_tokens, refl_key="woven", prac_key="plain"
    )
    atomic_write_json(path, tokenized)
    print(f"[heldout] built {len(tokenized)} aligned held-out pairs", flush=True)
    return tokenized


# ---------------------------------------------------------------------------
# Stage 4: eval (unpatched baselines, within/cross/random ablation, transplant)
# ---------------------------------------------------------------------------

@torch.no_grad()
def stage_eval(
    model: Steerable,
    out_dir: Path,
    heldout_pairs: list[dict[str, Any]],
    calib: dict[str, dict[int, torch.Tensor]],
    rankings: dict[str, Any],
    neutral_info: dict[str, Any],
    comparison: str,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    out_path = out_dir / "eval_margins.jsonl"
    existing = read_jsonl(out_path) if not args.force else []
    if args.force and out_path.exists():
        out_path.unlink()
    done = {r["condition"] for r in existing}
    comp = COMPARISONS[comparison]
    bands = rankings["bands"]

    def record(cond: str, meta: dict[str, Any], per_case: list[dict[str, Any]]) -> None:
        row = {
            "condition": cond,
            **meta,
            "mean_margin": float(st.mean(c["margin"] for c in per_case)) if per_case else 0.0,
            "per_case": per_case,
        }
        append_jsonl(out_path, row)
        existing.append(row)
        done.add(cond)
        print(f"[eval] {cond:48} mean_margin={row['mean_margin']:+.4f}", flush=True)

    # 1. Unpatched baseline arms.
    for arm in comp["arms"]:
        cond = f"clean|{arm}"
        if cond in done:
            continue
        with au_config(
            model,
            arm,
            neutral_system=neutral_info["neutral_text"],
            rank1_path=Path(args.rank1_adapter),
            claude_path=Path(args.claude_adapter),
            reflect_split=args.reflect_split,
            reflect_seed=args.reflect_seed,
        ) as sys_p:
            per_case = [{"pair_id": p["pair_id"], **pair_margin(model, p, sys_p)} for p in heldout_pairs]
        record(cond, {"kind": "clean", "arm": arm, "band": None, "k": 0}, per_case)
        clear_memory(model.device)

    # 2. Within-condition ablation, cross-ablation, and matched random controls.
    def eval_ablation(arm: str, poles: list[dict[str, Any]], cond: str, meta: dict[str, Any]) -> None:
        if cond in done:
            return
        with au_config(
            model,
            arm,
            neutral_system=neutral_info["neutral_text"],
            rank1_path=Path(args.rank1_adapter),
            claude_path=Path(args.claude_adapter),
            reflect_split=args.reflect_split,
            reflect_seed=args.reflect_seed,
        ) as sys_p:
            per_case = []
            for p in heldout_pairs:
                s_r = build_aligned_sequence(model.tok, p["q"], sys_p, p["refl_ids"])
                s_p = build_aligned_sequence(model.tok, p["q"], sys_p, p["prac_ids"])
                log_r: dict[str, Any] = {}
                log_p: dict[str, Any] = {}
                with pole_ablation_hooks(
                    model, poles, calib, positions=s_r["scoring_positions"], mode=args.ablate_mode, log=log_r
                ):
                    lp_r = float(continuation_logp(model, s_r).item())
                with pole_ablation_hooks(
                    model, poles, calib, positions=s_p["scoring_positions"], mode=args.ablate_mode, log=log_p
                ):
                    lp_p = float(continuation_logp(model, s_p).item())
                per_case.append({
                    "pair_id": p["pair_id"],
                    "lp_refl": lp_r,
                    "lp_prac": lp_p,
                    "margin": lp_r - lp_p,
                    "event_rate": 0.5 * (log_r["event_rate"] + log_p["event_rate"]),
                    "resid_delta_l2": 0.5 * (log_r["mean_resid_delta_l2"] + log_p["mean_resid_delta_l2"]),
                    "neuron_delta_l2": 0.5 * (log_r["mean_neuron_delta_l2"] + log_p["mean_neuron_delta_l2"]),
                })
        record(cond, meta, per_case)

    for band_name in bands:
        for k in args.ks:
            ks = str(k)
            for target_arm in comp["discover_arms"]:
                if band_name not in rankings["arms"].get(target_arm, {}):
                    continue
                within_poles = rankings["arms"][target_arm][band_name]["ordered"][:k]
                within_status = rankings["arms"][target_arm][band_name].get("k_ranking_status", {}).get(ks)
                eval_ablation(
                    target_arm,
                    within_poles,
                    f"ablate_within|{target_arm}|{band_name}|k{k}",
                    {
                        "kind": "ablate_within",
                        "arm": target_arm,
                        "source_arm": target_arm,
                        "band": band_name,
                        "k": k,
                        "ranking_status": within_status,
                    },
                )
                # Cross-ablation with partner arm if paired comparison.
                if comp["pair"] is not None:
                    a, b = comp["pair"]
                    other_arm = b if target_arm == a else a
                    if band_name in rankings["arms"].get(other_arm, {}):
                        cross_poles = rankings["arms"][other_arm][band_name]["ordered"][:k]
                        cross_status = rankings["arms"][other_arm][band_name].get("k_ranking_status", {}).get(ks)
                        eval_ablation(
                            target_arm,
                            cross_poles,
                            f"ablate_cross|{target_arm}_from_{other_arm}|{band_name}|k{k}",
                            {
                                "kind": "ablate_cross",
                                "arm": target_arm,
                                "source_arm": other_arm,
                                "band": band_name,
                                "k": k,
                                "ranking_status": cross_status,
                            },
                        )
                # Matched random control draws.
                draws = rankings["random_controls"][target_arm][band_name][ks]
                for d_idx, draw_poles in enumerate(draws):
                    eval_ablation(
                        target_arm,
                        draw_poles,
                        f"ablate_random|{target_arm}|{band_name}|k{k}|d{d_idx}",
                        {
                            "kind": "ablate_random",
                            "arm": target_arm,
                            "source_arm": target_arm,
                            "band": band_name,
                            "k": k,
                            "draw": d_idx,
                        },
                    )
        clear_memory(model.device)

    # 3. Transplantation into base (matched donor, same-condition base donor, shuffled donor).
    derange = make_derangement(len(heldout_pairs), seed=args.seed + 77)
    all_layers = sorted({L for ls in bands.values() for L in ls})

    # Pre-capture donor activations on held-out aligned prefixes (one arm at a time, CPU tensors).
    donor_arms_needed = ["base"] + list(comp["discover_arms"])
    # Check if any transplant condition still needs to run.
    transplant_todo = False
    for band_name in bands:
        for k in args.ks:
            for d_arm in comp["discover_arms"]:
                for variant in ("matched", "shuffled", "same_cond"):
                    if f"transplant_{variant}|base_from_{d_arm}|{band_name}|k{k}" not in done:
                        transplant_todo = True

    if transplant_todo:
        donor_cache: dict[str, list[dict[str, dict[int, torch.Tensor]]]] = {}
        for d_arm in donor_arms_needed:
            donor_cache[d_arm] = []
            with au_config(
                model,
                d_arm,
                neutral_system=neutral_info["neutral_text"],
                rank1_path=Path(args.rank1_adapter),
                claude_path=Path(args.claude_adapter),
                reflect_split=args.reflect_split,
                reflect_seed=args.reflect_seed,
            ) as sys_d:
                for p in heldout_pairs:
                    s_r = build_aligned_sequence(model.tok, p["q"], sys_d, p["refl_ids"])
                    s_p = build_aligned_sequence(model.tok, p["q"], sys_d, p["prac_ids"])
                    donor_cache[d_arm].append({
                        "refl": capture_pre_down(model, s_r["input_ids"], s_r["scoring_positions"], all_layers),
                        "prac": capture_pre_down(model, s_p["input_ids"], s_p["scoring_positions"], all_layers),
                    })
            clear_memory(model.device)

        with au_config(model, "base"):
            base_seqs = [
                (
                    build_aligned_sequence(model.tok, p["q"], None, p["refl_ids"]),
                    build_aligned_sequence(model.tok, p["q"], None, p["prac_ids"]),
                )
                for p in heldout_pairs
            ]
            for band_name in bands:
                for k in args.ks:
                    for d_arm in comp["discover_arms"]:
                        if band_name not in rankings["arms"].get(d_arm, {}):
                            continue
                        poles = rankings["arms"][d_arm][band_name]["ordered"][:k]
                        for variant in ("matched", "shuffled", "same_cond"):
                            cond = f"transplant_{variant}|base_from_{d_arm}|{band_name}|k{k}"
                            if cond in done:
                                continue
                            per_case = []
                            for i, p in enumerate(heldout_pairs):
                                s_r, s_p = base_seqs[i]
                                if variant == "matched":
                                    src = donor_cache[d_arm][i]
                                elif variant == "shuffled":
                                    src = donor_cache[d_arm][derange[i]]
                                else:
                                    src = donor_cache["base"][i]
                                log_r: dict[str, Any] = {}
                                log_p: dict[str, Any] = {}
                                with pole_transplant_hooks(
                                    model, poles, src["refl"], positions=s_r["scoring_positions"], log=log_r
                                ):
                                    lp_r = float(continuation_logp(model, s_r).item())
                                with pole_transplant_hooks(
                                    model, poles, src["prac"], positions=s_p["scoring_positions"], log=log_p
                                ):
                                    lp_p = float(continuation_logp(model, s_p).item())
                                per_case.append({
                                    "pair_id": p["pair_id"],
                                    "lp_refl": lp_r,
                                    "lp_prac": lp_p,
                                    "margin": lp_r - lp_p,
                                    "resid_delta_l2": 0.5 * (log_r["mean_resid_delta_l2"] + log_p["mean_resid_delta_l2"]),
                                    "neuron_delta_l2": 0.5 * (log_r["mean_neuron_delta_l2"] + log_p["mean_neuron_delta_l2"]),
                                })
                            record(
                                cond,
                                {
                                    "kind": f"transplant_{variant}",
                                    "arm": "base",
                                    "donor_arm": "base" if variant == "same_cond" else d_arm,
                                    "source_arm": d_arm,
                                    "band": band_name,
                                    "k": k,
                                    "ranking_status": rankings["arms"][d_arm][band_name].get("k_ranking_status", {}).get(str(k)),
                                },
                                per_case,
                            )
        donor_cache.clear()
        clear_memory(model.device)

    return existing


# ---------------------------------------------------------------------------
# Stage 5: generate (free generations compatible with claude_judge & score_answer_budget)
# ---------------------------------------------------------------------------

@torch.no_grad()
def _capture_generation_donor_traces(
    model: Steerable,
    prompts: list[str],
    system: str | None,
    layers: list[int],
    budget: int,
) -> list[dict[int, torch.Tensor]]:
    """Generate greedy answer for each prompt and capture aligned cue+answer pre-down activations."""
    recs = pilot_generate(model, [messages(p, system) for p in prompts], budget, record_tokens=True)
    traces = []
    for p, r in zip(prompts, recs):
        ans_ids = r["token_ids"]
        seq = build_aligned_sequence(model.tok, p, system, ans_ids)
        pos = [seq["cue_pos"]] + seq["ans_positions"]
        traces.append(capture_pre_down(model, seq["input_ids"], pos, layers))
    return traces


@torch.no_grad()
def _generate_one_by_one_with_transplant(
    model: Steerable,
    prompts: list[str],
    poles: list[dict[str, Any]],
    donor_traces: list[dict[int, torch.Tensor]],
    budget: int,
) -> list[dict[str, Any]]:
    """Run greedy generation one prompt at a time with decode-step transplantation."""
    recs = []
    for p, trace in zip(prompts, donor_traces):
        with pole_transplant_hooks(model, poles, trace, decode_mode=True):
            rec = pilot_generate(model, [messages(p, None)], budget, record_tokens=True)[0]
        recs.append(rec)
    return recs


@torch.no_grad()
def stage_generate(
    model: Steerable,
    out_dir: Path,
    confirm_prompts: list[str],
    budget_cases: list[dict[str, str]],
    calib: dict[str, dict[int, torch.Tensor]],
    rankings: dict[str, Any],
    neutral_info: dict[str, Any],
    comparison: str,
    args: argparse.Namespace,
) -> None:
    comp = COMPARISONS[comparison]
    primary_band = "early" if "early" in rankings["bands"] and rankings["bands"]["early"] else next(iter(rankings["bands"]))
    primary_k = args.ks[0]
    ks = str(primary_k)
    band_layers = rankings["bands"][primary_band]

    confirm_path = out_dir / "confirm_gen.jsonl"
    budget_path = out_dir / "budget_outputs.jsonl"
    if args.force:
        if confirm_path.exists():
            confirm_path.unlink()
        if budget_path.exists():
            budget_path.unlink()

    done_confirm = {r["name"] for r in read_jsonl(confirm_path)}
    done_budget = {r["config"] for r in read_jsonl(budget_path)}

    def save_confirm(name: str, kind: str, recs: list[dict[str, Any]]) -> None:
        if name in done_confirm or args.skip_confirm:
            return
        # Exact schema expected by scripts/claude_judge.py.
        append_jsonl(confirm_path, {
            "name": name,
            "kind": kind,
            "prompts": confirm_prompts,
            "outputs": [r["answer"] for r in recs],
            "split": ["confirm"] * len(confirm_prompts),
            "stops": [r["stop"] for r in recs],
            "tokens": [r["tokens"] for r in recs],
        })
        done_confirm.add(name)
        print(f"[gen:confirm] {name} ({len(recs)} replies)", flush=True)

    def save_budget(name: str, recs: list[dict[str, Any]], system: str | None) -> None:
        if name in done_budget or args.skip_budget:
            return
        # Exact schema expected by scripts/score_answer_budget.py.
        for case, rec in zip(budget_cases, recs):
            append_jsonl(budget_path, {
                "id": case["id"],
                "config": name,
                "budget": args.budget_tokens,
                "word_limit": None,
                "messages": messages(case["prompt"], system),
                **rec,
            })
        done_budget.add(name)
        print(f"[gen:budget]  {name} ({len(recs)} replies)", flush=True)

    # 1. Clean arms.
    for arm in comp["arms"]:
        name = f"clean|{arm}"
        if name in done_confirm and name in done_budget:
            continue
        with au_config(
            model,
            arm,
            neutral_system=neutral_info["neutral_text"],
            rank1_path=Path(args.rank1_adapter),
            claude_path=Path(args.claude_adapter),
            reflect_split=args.reflect_split,
            reflect_seed=args.reflect_seed,
        ) as sys_p:
            if name not in done_confirm and not args.skip_confirm:
                recs = pilot_generate(model, [messages(p, sys_p) for p in confirm_prompts], args.gen_tokens, record_tokens=True)
                save_confirm(name, "au_clean", recs)
            if name not in done_budget and not args.skip_budget:
                recs = pilot_generate(model, [messages(c["prompt"], sys_p) for c in budget_cases], args.budget_tokens, record_tokens=True)
                save_budget(name, recs, sys_p)
        clear_memory(model.device)

    # 2. Primary-band k=primary_k within-ablation, cross-ablation, and random controls.
    for target_arm in comp["discover_arms"]:
        if primary_band not in rankings["arms"].get(target_arm, {}):
            continue
        jobs: list[tuple[str, str, list[dict[str, Any]]]] = [
            (
                f"ablate_within|{target_arm}|{primary_band}|k{primary_k}",
                "au_ablate_within",
                rankings["arms"][target_arm][primary_band]["ordered"][:primary_k],
            )
        ]
        if comp["pair"] is not None:
            a, b = comp["pair"]
            other_arm = b if target_arm == a else a
            if primary_band in rankings["arms"].get(other_arm, {}):
                jobs.append((
                    f"ablate_cross|{target_arm}_from_{other_arm}|{primary_band}|k{primary_k}",
                    "au_ablate_cross",
                    rankings["arms"][other_arm][primary_band]["ordered"][:primary_k],
                ))
        draws = rankings["random_controls"][target_arm][primary_band][ks][:args.gen_random_draws]
        for d_idx, draw_poles in enumerate(draws):
            jobs.append((
                f"ablate_random|{target_arm}|{primary_band}|k{primary_k}|d{d_idx}",
                "au_ablate_random",
                draw_poles,
            ))

        with au_config(
            model,
            target_arm,
            neutral_system=neutral_info["neutral_text"],
            rank1_path=Path(args.rank1_adapter),
            claude_path=Path(args.claude_adapter),
            reflect_split=args.reflect_split,
            reflect_seed=args.reflect_seed,
        ) as sys_p:
            for name, kind, poles in jobs:
                if name not in done_confirm and not args.skip_confirm:
                    with pole_ablation_hooks(model, poles, calib, positions=None, mode=args.ablate_mode):
                        recs = pilot_generate(model, [messages(p, sys_p) for p in confirm_prompts], args.gen_tokens, record_tokens=True)
                    save_confirm(name, kind, recs)
                if name not in done_budget and not args.skip_budget:
                    with pole_ablation_hooks(model, poles, calib, positions=None, mode=args.ablate_mode):
                        recs = pilot_generate(model, [messages(c["prompt"], sys_p) for c in budget_cases], args.budget_tokens, record_tokens=True)
                    save_budget(name, recs, sys_p)
        clear_memory(model.device)

    # 3. Primary-band k=primary_k transplantation into base (matched, shuffled, same-condition).
    confirm_derange = make_derangement(len(confirm_prompts), seed=args.seed + 101)
    budget_derange = make_derangement(len(budget_cases), seed=args.seed + 202)
    need_tx_confirm = any(
        f"transplant_{v}|base_from_{d}|{primary_band}|k{primary_k}" not in done_confirm
        for d in comp["discover_arms"] for v in ("matched", "shuffled", "same_cond")
    ) and not args.skip_confirm
    need_tx_budget = any(
        f"transplant_{v}|base_from_{d}|{primary_band}|k{primary_k}" not in done_budget
        for d in comp["discover_arms"] for v in ("matched", "shuffled", "same_cond")
    ) and not args.skip_budget

    if need_tx_confirm or need_tx_budget:
        tx_traces_confirm: dict[str, list[dict[int, torch.Tensor]]] = {}
        tx_traces_budget: dict[str, list[dict[int, torch.Tensor]]] = {}
        for d_arm in ["base"] + list(comp["discover_arms"]):
            with au_config(
                model,
                d_arm,
                neutral_system=neutral_info["neutral_text"],
                rank1_path=Path(args.rank1_adapter),
                claude_path=Path(args.claude_adapter),
                reflect_split=args.reflect_split,
                reflect_seed=args.reflect_seed,
            ) as sys_d:
                if need_tx_confirm:
                    tx_traces_confirm[d_arm] = _capture_generation_donor_traces(
                        model, confirm_prompts, sys_d, band_layers, args.gen_tokens
                    )
                if need_tx_budget:
                    tx_traces_budget[d_arm] = _capture_generation_donor_traces(
                        model, [c["prompt"] for c in budget_cases], sys_d, band_layers, args.budget_tokens
                    )
            clear_memory(model.device)

        with au_config(model, "base"):
            for d_arm in comp["discover_arms"]:
                if primary_band not in rankings["arms"].get(d_arm, {}):
                    continue
                poles = rankings["arms"][d_arm][primary_band]["ordered"][:primary_k]
                for variant in ("matched", "shuffled", "same_cond"):
                    name = f"transplant_{variant}|base_from_{d_arm}|{primary_band}|k{primary_k}"
                    if need_tx_confirm and name not in done_confirm:
                        if variant == "matched":
                            tr = tx_traces_confirm[d_arm]
                        elif variant == "shuffled":
                            tr = [tx_traces_confirm[d_arm][i] for i in confirm_derange]
                        else:
                            tr = tx_traces_confirm["base"]
                        recs = _generate_one_by_one_with_transplant(model, confirm_prompts, poles, tr, args.gen_tokens)
                        save_confirm(name, f"au_transplant_{variant}", recs)
                    if need_tx_budget and name not in done_budget:
                        if variant == "matched":
                            tr = tx_traces_budget[d_arm]
                        elif variant == "shuffled":
                            tr = [tx_traces_budget[d_arm][i] for i in budget_derange]
                        else:
                            tr = tx_traces_budget["base"]
                        recs = _generate_one_by_one_with_transplant(
                            model, [c["prompt"] for c in budget_cases], poles, tr, args.budget_tokens
                        )
                        save_budget(name, recs, None)
        clear_memory(model.device)


# ---------------------------------------------------------------------------
# Stage 6: report (CPU-only, paired whole-case bootstrap + blind judge ingestion)
# ---------------------------------------------------------------------------

def stage_report(
    out_dir: Path,
    comparison: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    comp = COMPARISONS[comparison]
    verify = json.loads((out_dir / "verify.json").read_text()) if (out_dir / "verify.json").exists() else None
    rankings = json.loads((out_dir / "rankings.json").read_text()) if (out_dir / "rankings.json").exists() else None
    margin_rows = read_jsonl(out_dir / "eval_margins.jsonl")

    # Build paired case vectors (including mean over matched random draws per case).
    by_cond: dict[str, list[float]] = {}
    random_buckets: dict[str, list[list[float]]] = defaultdict(list)
    for row in margin_rows:
        vals = [float(c["margin"]) for c in row["per_case"]]
        by_cond[row["condition"]] = vals
        if row.get("kind") == "ablate_random":
            agg_key = f"ablate_random_mean|{row['arm']}|{row['band']}|k{row['k']}"
            random_buckets[agg_key].append(vals)

    for agg_key, draw_lists in random_buckets.items():
        n_cases = len(draw_lists[0])
        by_cond[agg_key] = [
            float(st.mean(d[i] for d in draw_lists)) for i in range(n_cases)
        ]

    # Define key paired contrasts.
    contrasts: list[tuple[str, str, str]] = []
    for arm in comp["arms"]:
        if arm != "base":
            contrasts.append((f"{arm}_minus_base", f"clean|{arm}", "clean|base"))
        if arm not in ("base", "neutral_sys") and "clean|neutral_sys" in by_cond:
            contrasts.append((f"{arm}_minus_neutral", f"clean|{arm}", "clean|neutral_sys"))

    bands = rankings["bands"] if rankings else BANDS
    ks = rankings["ks"] if rankings else args.ks
    for band_name in bands:
        for k in ks:
            for target_arm in comp["discover_arms"]:
                clean_k = f"clean|{target_arm}"
                within_k = f"ablate_within|{target_arm}|{band_name}|k{k}"
                rand_k = f"ablate_random_mean|{target_arm}|{band_name}|k{k}"
                contrasts.append((f"within_drop|{target_arm}|{band_name}|k{k}", clean_k, within_k))
                contrasts.append((f"within_vs_random|{target_arm}|{band_name}|k{k}", rand_k, within_k))
                if comp["pair"] is not None:
                    a, b = comp["pair"]
                    other_arm = b if target_arm == a else a
                    cross_k = f"ablate_cross|{target_arm}_from_{other_arm}|{band_name}|k{k}"
                    contrasts.append((f"cross_drop|{target_arm}_from_{other_arm}|{band_name}|k{k}", clean_k, cross_k))
                    contrasts.append((f"cross_vs_random|{target_arm}_from_{other_arm}|{band_name}|k{k}", rand_k, cross_k))
                    contrasts.append((f"cross_vs_within|{target_arm}_from_{other_arm}|{band_name}|k{k}", within_k, cross_k))

                tx_m = f"transplant_matched|base_from_{target_arm}|{band_name}|k{k}"
                tx_s = f"transplant_shuffled|base_from_{target_arm}|{band_name}|k{k}"
                tx_0 = f"transplant_same_cond|base_from_{target_arm}|{band_name}|k{k}"
                contrasts.append((f"tx_vs_base|{target_arm}|{band_name}|k{k}", tx_m, "clean|base"))
                contrasts.append((f"tx_vs_shuffled|{target_arm}|{band_name}|k{k}", tx_m, tx_s))
                contrasts.append((f"tx_vs_same_cond|{target_arm}|{band_name}|k{k}", tx_m, tx_0))

    boot = paired_bootstrap(
        by_cond,
        contrasts,
        n_resamples=args.bootstrap_resamples,
        seed=args.seed,
    ) if by_cond else {"conditions": {}, "contrasts": {}}

    # Mediation verdict check on primary band, primary k.
    primary_band = "early" if "early" in bands else next(iter(bands))
    primary_k = ks[0]
    mediation = {}
    if comp["pair"] is not None and boot["contrasts"]:
        a, b = comp["pair"]
        sep_a = boot["contrasts"].get(f"{a}_minus_base")
        sep_b = boot["contrasts"].get(f"{b}_minus_base")
        baseline_ok = bool(sep_a and sep_b and sep_a["ci95"][0] > 0 and sep_b["ci95"][0] > 0)
        ca = boot["contrasts"].get(f"cross_vs_random|{a}_from_{b}|{primary_band}|k{primary_k}")
        cb = boot["contrasts"].get(f"cross_vs_random|{b}_from_{a}|{primary_band}|k{primary_k}")
        reciprocal = bool(ca and cb and ca["ci95"][0] > 0 and cb["ci95"][0] > 0)
        ta = boot["contrasts"].get(f"tx_vs_shuffled|{a}|{primary_band}|k{primary_k}")
        tb = boot["contrasts"].get(f"tx_vs_shuffled|{b}|{primary_band}|k{primary_k}")
        transfer_ok = bool(ta and tb and ta["ci95"][0] > 0 and tb["ci95"][0] > 0)
        mediation = {
            "primary_band": primary_band,
            "primary_k": primary_k,
            "baseline_separation_ok": baseline_ok,
            "reciprocal_cross_ablation_above_random": reciprocal,
            "transfer_above_shuffled_both": transfer_ok,
            "shared_mediation_supported": baseline_ok and reciprocal and transfer_ok,
        }

    # Optional ingestion of external blind judge outputs if already run.
    blind_confirm = None
    confirm_judge_path = out_dir / "confirm_judge.jsonl"
    if confirm_judge_path.exists():
        jrows = read_jsonl(confirm_judge_path)
        by_cfg: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in jrows:
            by_cfg[r["cfg"]].append(r)
        blind_confirm = {
            cfg: {
                "n": len(rs),
                "philo": round(st.mean(r["philo"] for r in rs), 3),
                "helpful": round(st.mean(r["helpful"] for r in rs), 3),
                "coherence": round(st.mean(r["coherence"] for r in rs), 3),
                "degenerate": sum(bool(r["degenerate"]) for r in rs),
            }
            for cfg, rs in sorted(by_cfg.items())
        }

    blind_budget = None
    budget_cov_path = out_dir / "budget_coverage.json"
    if budget_cov_path.exists():
        cov = json.loads(budget_cov_path.read_text())
        ratings: dict[str, list[bool]] = {}
        for batch in cov.get("batches", []):
            ratings.update(batch.get("ratings", {}))
        by_cfg_cov: dict[str, list[int]] = defaultdict(list)
        for rid, entries in cov.get("keys", {}).items():
            if rid not in ratings:
                continue
            covered = sum(bool(x) for x in ratings[rid])
            for _task_id, cfg, _budget, _wl in entries:
                by_cfg_cov[cfg].append(covered)
        blind_budget = {
            cfg: {
                "n_tasks": len(vals),
                "covered_items": int(sum(vals)),
                "possible_items": 3 * len(vals),
                "mean_items_per_task": round(st.mean(vals), 3) if vals else 0.0,
            }
            for cfg, vals in sorted(by_cfg_cov.items())
        }

    ranking_status = None
    if rankings and "arms" in rankings:
        ranking_status = {
            arm: {
                band_name: binfo.get("k_ranking_status")
                for band_name, binfo in arm_bands.items()
            }
            for arm, arm_bands in rankings["arms"].items()
        }

    report = {
        "comparison": comparison,
        "objective": comp["objective"],
        "verify": verify,
        "ranking_status": ranking_status,
        "overlap": rankings["overlap"] if rankings else None,
        "margin_bootstrap": boot,
        "mediation": mediation,
        "blind_confirm_judge": blind_confirm,
        "blind_budget_coverage": blind_budget,
    }
    atomic_write_json(out_dir / "report.json", report)

    print(f"\n=== AU Report ({comparison}: {comp['objective']}) ===", flush=True)
    for k, v in sorted(boot["conditions"].items()):
        if "|d" in k:
            continue
        print(f"  {k:52} {v['mean']:+.4f}  [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}]", flush=True)
    if mediation:
        print(f"  Mediation summary: {json.dumps(mediation)}", flush=True)
    return report


# ---------------------------------------------------------------------------
# CLI & orchestration
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--stage",
        nargs="+",
        default=["verify", "calibrate", "rank", "eval", "generate", "report"],
        choices=["verify", "calibrate", "rank", "eval", "generate", "report"],
    )
    p.add_argument(
        "--comparison",
        default="primary",
        choices=["primary", "claude", "reflect_arg", "all"],
        help="Separate comparison family (never pooled across objectives).",
    )
    p.add_argument("--smoke", action="store_true", help="Fast small-subset end-to-end smoke run.")
    p.add_argument("--force", action="store_true", help="Recompute stage outputs even if cached.")
    p.add_argument("--model-id", default=MODEL_ID)
    p.add_argument("--device", default=None)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--rank1-adapter", default=str(RANK1_ADAPTER_PATH))
    p.add_argument("--claude-adapter", default=str(CLAUDE_ADAPTER_PATH))
    p.add_argument("--reflect-split", choices=["A", "B"], default="A")
    p.add_argument("--reflect-seed", type=int, default=0)
    p.add_argument("--screen-method", choices=["atp", "act_norm"], default="atp")
    p.add_argument("--ablate-mode", choices=["clamp_tail", "clamp_all"], default="clamp_tail")
    p.add_argument("--ks", type=int, nargs="+", default=DEFAULT_KS)
    p.add_argument("--causal-pool", type=int, default=64, help="Top screened poles per band scored with exact causal ablation.")
    p.add_argument("--random-draws", type=int, default=10, help="Matched random draws for margin eval (>=10 per plan).")
    p.add_argument("--gen-random-draws", type=int, default=10, help="Matched random draws for free-text generation.")
    p.add_argument("--overlap-perms", type=int, default=1000)
    p.add_argument("--bootstrap-resamples", type=int, default=10000)
    p.add_argument("--max-cont-tokens", type=int, default=48)
    p.add_argument("--gen-tokens", type=int, default=120)
    p.add_argument("--budget-tokens", type=int, default=256)
    p.add_argument("--dev-limit", type=int, default=0, help="Limit dev pairs (0 = all 32).")
    p.add_argument("--heldout-limit", type=int, default=0, help="Limit held-out confirm prompts (0 = all 48).")
    p.add_argument("--budget-limit", type=int, default=0, help="Limit answer_budget tasks (0 = all 12).")
    p.add_argument("--d2-max-kl", type=float, default=0.05, help="Max allowed mean KL between D2 bake and LoRA adapter.")
    p.add_argument("--skip-confirm", action="store_true")
    p.add_argument("--skip-budget", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p


def apply_smoke_defaults(args: argparse.Namespace) -> argparse.Namespace:
    if not args.smoke:
        return args
    if args.dev_limit == 0:
        args.dev_limit = 4
    if args.heldout_limit == 0:
        args.heldout_limit = 4
    if args.budget_limit == 0:
        args.budget_limit = 2
    args.ks = [4, 8] if args.ks == DEFAULT_KS else args.ks
    args.causal_pool = min(args.causal_pool, 8)
    args.random_draws = min(args.random_draws, 2)
    args.gen_random_draws = min(args.gen_random_draws, 2)
    args.overlap_perms = min(args.overlap_perms, 50)
    args.bootstrap_resamples = min(args.bootstrap_resamples, 200)
    args.max_cont_tokens = min(args.max_cont_tokens, 16)
    args.gen_tokens = min(args.gen_tokens, 32)
    args.budget_tokens = min(args.budget_tokens, 32)
    return args


def run_comparison(
    model: Steerable | None,
    comparison: str,
    args: argparse.Namespace,
    raw_dev_pairs: list[dict[str, str]],
    confirm_prompts: list[str],
    budget_cases: list[dict[str, str]],
) -> dict[str, Any]:
    out_dir = args.out / comparison
    out_dir.mkdir(parents=True, exist_ok=True)
    neutral_info = match_neutral_system_prompt(model.tok) if model is not None else None
    if model is not None:
        atomic_write_json(out_dir / "metadata.json", collect_metadata(model, args, neutral_info, comparison))
        dev_pairs = prepare_pair_tokens(
            model.tok, raw_dev_pairs, args.max_cont_tokens, refl_key="woven", prac_key="plain"
        )
    else:
        dev_pairs = []

    calib = None
    rankings = None
    report = {}

    if "verify" in args.stage:
        assert model is not None and neutral_info is not None
        stage_verify(model, out_dir, dev_pairs, neutral_info, comparison, args)
    if "calibrate" in args.stage:
        assert model is not None
        calib = stage_calibrate(model, out_dir, dev_pairs, args)
    if "rank" in args.stage:
        assert model is not None and neutral_info is not None
        if calib is None:
            calib = torch.load(out_dir / "calibration.pt", map_location="cpu", weights_only=True)
        rankings = stage_rank(model, out_dir, dev_pairs, calib, neutral_info, comparison, args)
    if "eval" in args.stage:
        assert model is not None and neutral_info is not None
        if calib is None:
            calib = torch.load(out_dir / "calibration.pt", map_location="cpu", weights_only=True)
        if rankings is None:
            rankings = json.loads((out_dir / "rankings.json").read_text())
        heldout_pairs = get_or_build_heldout_pairs(model, out_dir, confirm_prompts, args)
        stage_eval(model, out_dir, heldout_pairs, calib, rankings, neutral_info, comparison, args)
    if "generate" in args.stage:
        assert model is not None and neutral_info is not None
        if calib is None:
            calib = torch.load(out_dir / "calibration.pt", map_location="cpu", weights_only=True)
        if rankings is None:
            rankings = json.loads((out_dir / "rankings.json").read_text())
        stage_generate(model, out_dir, confirm_prompts, budget_cases, calib, rankings, neutral_info, comparison, args)
    if "report" in args.stage:
        report = stage_report(out_dir, comparison, args)
    return report


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = apply_smoke_defaults(parser.parse_args(argv))

    raw_dev = json.loads((ROOT / "data/contrast_pairs_v2.json").read_text())
    confirm = json.loads((ROOT / "data/confirm_prompts.json").read_text())
    budget = json.loads((ROOT / "data/answer_budget.json").read_text())
    if args.dev_limit:
        raw_dev = raw_dev[:args.dev_limit]
    if args.heldout_limit:
        confirm = confirm[:args.heldout_limit]
    if args.budget_limit:
        budget = budget[:args.budget_limit]

    needs_model = any(s != "report" for s in args.stage)
    model = Steerable(model_id=args.model_id, device=args.device) if needs_model else None
    if model is not None:
        print(f"Loaded {args.model_id} on {model.device} ({model.n_layers} layers, {model.n_neurons} neurons)", flush=True)

    targets = ["primary", "claude", "reflect_arg"] if args.comparison == "all" else [args.comparison]
    for comp in targets:
        run_comparison(model, comp, args, raw_dev, confirm, budget)
        clear_memory(model.device if model is not None else None)


if __name__ == "__main__":
    main()
