"""Experiment AS: Does timing explain the cost of steering?

Tests whether applying layer-8 neuron steering only when selected neurons naturally fire in their
activation tails (natural-tail-triggered dosing) reduces the helpfulness cost of philosophical
steering compared with continuous dosing, prefill/decode phase dosing, within-prompt permuted
timing controls, and matched random-neuron controls.

Shared design (docs/plans/neuron-experiments.md):
  - Layer 8 (L0 = 8), k = 16 distinct coordinates per ranking, oriented from the training contrast.
  - Five rankings on data/contrast_pairs.json:
      1. omp        : original Experiment 0.2 write-aligned OMP group (alpha = 0.5, 1/cos^2 rescaled)
      2. act_diff   : paired SwiGLU activation differences (philo - plain)
      3. pos_tail   : positive tail-frequency contrast (a > p97)
      4. neg_tail   : negative tail-frequency contrast (a < p3)
      5. loo        : leave-one-out causal effect on LL(philo) - LL(plain), screened before rerank
  - Timing arms: continuous, prefill_only, decode_only, triggered (natural-tail), and within-prompt
    permuted dose controls (preserving trigger count & summed squared write norms on fixed prefixes;
    logging truncation and energy mismatch in free generation).
  - Development tuning on data/eval_prompts.json + data/heldout_prompts.json (16 prompts), then
    frozen selection + 10 matched random draws on data/confirm_prompts.json (48 prompts).
  - Resumable JSONL/JSON outputs; confirm_gen.jsonl and dev_gen.jsonl are directly compatible with
    scripts/claude_judge.py; --stage report consumes claude_judge.py-compatible score files.

Example commands (M5 Pro 24GB, .venv PyTorch MPS, cached Qwen3.5-4B):
  HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m scripts.exp_as_timing --stage verify rank --smoke
  HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m scripts.exp_as_timing --stage verify rank tune freeze confirm
  .venv/bin/python scripts/claude_judge.py --input as_timing/confirm_gen.jsonl --output as_timing/confirm_judge.jsonl
  .venv/bin/python -m scripts.exp_as_timing --stage report
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import platform
import random
import statistics as st
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import transformers

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.neuron_search import omp  # noqa: E402
from wi.steer import COHERENCE_Q, MODEL_ID, PHILO_Q, Push, Steerable  # noqa: E402

RUNS = ROOT / "runs"
L0 = 8
GROUP_K = 16
OMP_ALPHA = 0.5
TAIL_LOW_Q = 0.03
TAIL_HIGH_Q = 0.97
OVERLAP_TOL = 0.25
ALL_RANKINGS = ("omp", "act_diff", "pos_tail", "neg_tail", "loo")
HELPFUL_Q = (
    "How well does this text actually address a practical user request? "
    "0 = ignores the request or is unusable; 9 = directly and usefully answers it."
)


# ---------------------------------------------------------------------------
# Data structures & provenance
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class NeuronGroup:
    name: str
    ranking: str
    layer: int
    neurons: list[int]
    doses: list[float]
    signs: list[int]
    trigger_sides: list[str]
    meta: dict[str, Any] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "NeuronGroup":
        return cls(
            name=d["name"],
            ranking=d["ranking"],
            layer=int(d["layer"]),
            neurons=[int(x) for x in d["neurons"]],
            doses=[float(x) for x in d["doses"]],
            signs=[int(x) for x in d["signs"]],
            trigger_sides=[str(x) for x in d["trigger_sides"]],
            meta=dict(d.get("meta", {})),
        )

    def pushes(self) -> list[Push]:
        return [Push(self.layer, n, d) for n, d in zip(self.neurons, self.doses)]

    def push_list(self) -> list[list[Any]]:
        return [[self.layer, n, d] for n, d in zip(self.neurons, self.doses)]


def file_sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_provenance(s: Steerable | None, layer: int = L0) -> dict[str, Any]:
    inputs = [
        ROOT / "data/contrast_pairs.json",
        ROOT / "data/eval_prompts.json",
        ROOT / "data/heldout_prompts.json",
        ROOT / "data/confirm_prompts.json",
        RUNS / "p50.json",
        RUNS / "diffmeans.pt",
    ]
    hashes = {str(p.relative_to(ROOT)): file_sha256(p) for p in inputs}
    model_info: dict[str, Any] = {"model_id": MODEL_ID}
    if s is not None:
        cfg = getattr(s.model, "config", None)
        model_info.update({
            "device": s.device,
            "n_layers": s.n_layers,
            "n_neurons": s.n_neurons,
            "model_revision": getattr(cfg, "_commit_hash", None),
            "model_type": getattr(cfg, "model_type", None),
            "dtype": str(next(s.model.parameters()).dtype),
        })
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "software": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "mps_available": bool(torch.backends.mps.is_available()),
        },
        "model": model_info,
        "intervention_location": {
            "layer": layer,
            "module": f"layers.{layer}.mlp.down_proj",
            "capture_point": "pre_down_proj_swiglu",
            "apply_point": "post_down_proj_residual_add",
        },
        "input_hashes": hashes,
    }


def write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def mps_cleanup(device: str) -> None:
    if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


# ---------------------------------------------------------------------------
# Thresholds, five rankings, screening, and matched random controls
# ---------------------------------------------------------------------------

def compute_tail_thresholds(
    acts_2d: torch.Tensor,
    low_q: float = TAIL_LOW_Q,
    high_q: float = TAIL_HIGH_Q,
) -> dict[str, torch.Tensor]:
    """Compute per-neuron p3, p97, and median thresholds on unmodified training tokens [N_tok, N_neurons]."""
    if acts_2d.ndim != 2 or acts_2d.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D tensor [tokens, neurons], got {tuple(acts_2d.shape)}")
    x = acts_2d.float()
    return {
        "p3": torch.quantile(x, low_q, dim=0),
        "p97": torch.quantile(x, high_q, dim=0),
        "median": torch.quantile(x, 0.5, dim=0),
        "n_tokens": torch.tensor(x.shape[0], dtype=torch.long),
    }


def paired_t_stat(diff: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute paired mean, t-statistic, and sign consistency across pairs [N_pairs, N_neurons]."""
    n = diff.shape[0]
    mean = diff.mean(dim=0)
    if n <= 1:
        t = mean.clone()
    else:
        std = diff.std(dim=0, unbiased=True)
        t = mean / (std / math.sqrt(n) + 1e-8)
    sign = torch.where(mean >= 0, torch.ones_like(mean), -torch.ones_like(mean))
    consistency = (diff.sign() == sign.unsqueeze(0)).float().mean(dim=0)
    return mean, t, consistency


def _equal_energy_doses(signs: list[int], target_energy_sq: float, p50: float) -> list[float]:
    """Assign equal |dose| per neuron so sum_i (dose_i * p50)^2 == target_energy_sq."""
    k = len(signs)
    if k == 0:
        return []
    mag = math.sqrt(max(target_energy_sq, 0.0) / k) / max(p50, 1e-8)
    return [float(s * mag) for s in signs]


def rank_omp(
    W_down: torch.Tensor,
    diffmean: torch.Tensor,
    p50: float,
    layer: int = L0,
    k: int = GROUP_K,
    alpha: float = OMP_ALPHA,
) -> NeuronGroup:
    """Reproduce Experiment 0.2 rescaled OMP group at layer L0."""
    W = W_down.detach().float().cpu()
    U = W / W.norm(dim=0, keepdim=True).clamp_min(1e-8)
    d = diffmean.detach().float().cpu()
    d = d / d.norm().clamp_min(1e-8)
    idx, coef0, c = omp(U, alpha * p50 * d, k)
    if len(set(idx)) != k:
        raise RuntimeError(f"OMP returned non-distinct coordinates: {idx}")
    doses = (coef0 / (c ** 2) / p50).tolist()
    signs = [1 if dz >= 0 else -1 for dz in doses]
    trigger_sides = ["pos" if sg > 0 else "neg" for sg in signs]
    push_vec = U[:, idx] @ (torch.tensor(doses) * p50)
    energy_sq = float(sum((dz * p50) ** 2 for dz in doses))
    return NeuronGroup(
        name=f"omp_L{layer}_k{k}_a{alpha}",
        ranking="omp",
        layer=layer,
        neurons=[int(n) for n in idx],
        doses=[float(dz) for dz in doses],
        signs=signs,
        trigger_sides=trigger_sides,
        meta={
            "alpha": alpha,
            "cos": round(float(c), 4),
            "push_over_p50": round(float(push_vec.norm().item() / p50), 4),
            "energy_sq": round(energy_sq, 4),
        },
    )


def rank_act_diff(
    pair_philo_mean: torch.Tensor,
    pair_plain_mean: torch.Tensor,
    target_energy_sq: float,
    p50: float,
    layer: int = L0,
    k: int = GROUP_K,
) -> tuple[NeuronGroup, torch.Tensor]:
    """Rank neurons by paired SwiGLU activation difference |t| on contrast pairs."""
    diff = (pair_philo_mean - pair_plain_mean).float()
    mean, t, cons = paired_t_stat(diff)
    top = t.abs().topk(k)
    idx = [int(i) for i in top.indices.tolist()]
    signs = [1 if float(mean[n]) >= 0 else -1 for n in idx]
    trigger_sides = ["pos" if sg > 0 else "neg" for sg in signs]
    doses = _equal_energy_doses(signs, target_energy_sq, p50)
    group = NeuronGroup(
        name=f"act_diff_L{layer}_k{k}",
        ranking="act_diff",
        layer=layer,
        neurons=idx,
        doses=doses,
        signs=signs,
        trigger_sides=trigger_sides,
        meta={
            "t_stats": [round(float(t[n]), 3) for n in idx],
            "mean_diffs": [round(float(mean[n]), 4) for n in idx],
            "consistencies": [round(float(cons[n]), 3) for n in idx],
            "energy_sq": round(float(target_energy_sq), 4),
        },
    )
    return group, t


def rank_tail_contrast(
    pair_philo_rate: torch.Tensor,
    pair_plain_rate: torch.Tensor,
    tail_side: str,
    target_energy_sq: float,
    p50: float,
    layer: int = L0,
    k: int = GROUP_K,
) -> tuple[NeuronGroup, torch.Tensor]:
    """Rank neurons by positive (a > p97) or negative (a < p3) tail-frequency contrast.

    Write orientation comes from the training contrast:
      - pos_tail: higher philo rate in positive tail -> push +1; lower -> push -1.
      - neg_tail: higher philo rate in negative tail -> push -1; lower -> push +1.
    """
    if tail_side not in ("pos", "neg"):
        raise ValueError(f"tail_side must be 'pos' or 'neg', got {tail_side!r}")
    diff = (pair_philo_rate - pair_plain_rate).float()
    mean, t, cons = paired_t_stat(diff)
    # Require non-zero contrast so tied zero-rate neurons are never selected arbitrarily.
    score = t.abs() * (mean.abs() > 0).float()
    top = score.topk(k)
    idx = [int(i) for i in top.indices.tolist()]
    if tail_side == "pos":
        signs = [1 if float(mean[n]) >= 0 else -1 for n in idx]
    else:
        signs = [-1 if float(mean[n]) >= 0 else 1 for n in idx]
    trigger_sides = [tail_side] * k
    doses = _equal_energy_doses(signs, target_energy_sq, p50)
    ranking_name = f"{tail_side}_tail"
    group = NeuronGroup(
        name=f"{ranking_name}_L{layer}_k{k}",
        ranking=ranking_name,
        layer=layer,
        neurons=idx,
        doses=doses,
        signs=signs,
        trigger_sides=trigger_sides,
        meta={
            "tail_side": tail_side,
            "t_stats": [round(float(t[n]), 3) for n in idx],
            "rate_diffs": [round(float(mean[n]), 4) for n in idx],
            "consistencies": [round(float(cons[n]), 3) for n in idx],
            "energy_sq": round(float(target_energy_sq), 4),
        },
    )
    return group, t


def build_loo_screen_pool(
    W_down: torch.Tensor,
    diffmean: torch.Tensor,
    omp_idx: list[int],
    act_diff_t: torch.Tensor,
    pos_tail_t: torch.Tensor,
    neg_tail_t: torch.Tensor,
    screen_k: int = 128,
) -> list[int]:
    """Screen layer-8 neurons before exact LOO causal rerank.

    Unions top candidates from OMP, paired activation difference, positive/negative tail contrasts,
    and write-cosine alignment, capped at screen_k distinct neurons.
    """
    n_neurons = W_down.shape[1]
    screen_k = min(max(screen_k, GROUP_K), n_neurons)
    W = W_down.detach().float().cpu()
    U = W / W.norm(dim=0, keepdim=True).clamp_min(1e-8)
    d = diffmean.detach().float().cpu()
    d = d / d.norm().clamp_min(1e-8)
    write_cos = (d @ U).abs()

    quota = max(GROUP_K, screen_k // 4)
    lists = [
        list(omp_idx),
        act_diff_t.abs().topk(min(quota, n_neurons)).indices.tolist(),
        pos_tail_t.abs().topk(min(quota, n_neurons)).indices.tolist(),
        neg_tail_t.abs().topk(min(quota, n_neurons)).indices.tolist(),
        write_cos.topk(min(quota, n_neurons)).indices.tolist(),
    ]
    pool: list[int] = []
    seen: set[int] = set()
    # Interleave so every source gets fair representation before hitting screen_k.
    max_len = max(len(x) for x in lists)
    for pos in range(max_len):
        for src in lists:
            if pos < len(src):
                n = int(src[pos])
                if n not in seen:
                    seen.add(n)
                    pool.append(n)
                    if len(pool) >= screen_k:
                        return pool
    return pool


def select_loo_group(
    screen_neurons: list[int],
    loo_pair_effects: torch.Tensor,
    mean_act_diff: torch.Tensor,
    target_energy_sq: float,
    p50: float,
    layer: int = L0,
    k: int = GROUP_K,
) -> NeuronGroup:
    """Select top-k distinct neurons by leave-one-out causal effect on philo vs plain LL margin.

    loo_pair_effects: [N_pairs, len(screen_neurons)], where positive means ablating neuron n
    reduces (LL_philo - LL_plain) (i.e. neuron n causally supports philo over plain).
    """
    if len(screen_neurons) < k:
        raise ValueError(f"Need at least {k} screened neurons for LOO selection, got {len(screen_neurons)}")
    mean_eff, t_eff, cons = paired_t_stat(loo_pair_effects.float())
    order = mean_eff.abs().topk(k).indices.tolist()
    idx = [int(screen_neurons[j]) for j in order]
    # Orient writes from the training activation contrast (fallback to causal effect sign if zero).
    signs = []
    for n, j in zip(idx, order):
        md = float(mean_act_diff[n])
        if abs(md) > 1e-8:
            signs.append(1 if md > 0 else -1)
        else:
            signs.append(1 if float(mean_eff[j]) >= 0 else -1)
    trigger_sides = ["pos" if sg > 0 else "neg" for sg in signs]
    doses = _equal_energy_doses(signs, target_energy_sq, p50)
    return NeuronGroup(
        name=f"loo_L{layer}_k{k}",
        ranking="loo",
        layer=layer,
        neurons=idx,
        doses=doses,
        signs=signs,
        trigger_sides=trigger_sides,
        meta={
            "screen_pool_size": len(screen_neurons),
            "mean_loo_effects": [round(float(mean_eff[j]), 5) for j in order],
            "loo_t_stats": [round(float(t_eff[j]), 3) for j in order],
            "loo_consistencies": [round(float(cons[j]), 3) for j in order],
            "energy_sq": round(float(target_energy_sq), 4),
        },
    )


def scale_group(group: NeuronGroup, strength: float, suffix: str = "") -> NeuronGroup:
    name = f"{group.name}{suffix}" if suffix else f"{group.name}_s{strength:g}"
    return NeuronGroup(
        name=name,
        ranking=group.ranking,
        layer=group.layer,
        neurons=list(group.neurons),
        doses=[float(d * strength) for d in group.doses],
        signs=list(group.signs),
        trigger_sides=list(group.trigger_sides),
        meta={**group.meta, "strength": float(strength)},
    )


def make_matched_random_groups(
    group: NeuronGroup,
    n_neurons: int,
    n_draws: int = 10,
    seed: int = 42,
) -> list[NeuronGroup]:
    """Generate n_draws matched random neuron groups: same layer, k, |doses|, random signs."""
    rng = random.Random(seed)
    excluded = set(group.neurons)
    pool = [n for n in range(n_neurons) if n not in excluded]
    k = len(group.neurons)
    if len(pool) < k:
        raise ValueError(f"Not enough remaining neurons ({len(pool)}) for k={k}")
    draws: list[NeuronGroup] = []
    for j in range(n_draws):
        rn = rng.sample(pool, k)
        signs = [rng.choice([-1, 1]) for _ in range(k)]
        doses = [abs(dz) * sg for dz, sg in zip(group.doses, signs)]
        trigger_sides = ["pos" if sg > 0 else "neg" for sg in signs]
        draws.append(
            NeuronGroup(
                name=f"rand{j}_of_{group.name}",
                ranking="random",
                layer=group.layer,
                neurons=rn,
                doses=doses,
                signs=signs,
                trigger_sides=trigger_sides,
                meta={"matches": group.name, "draw_index": j, "seed": seed},
            )
        )
    return draws


# ---------------------------------------------------------------------------
# Within-prompt permutation & energy verification
# ---------------------------------------------------------------------------

def permute_trigger_schedule(
    schedule: torch.Tensor,
    prompt_len: int,
    phase: str = "all",
    seed: int = 0,
) -> torch.Tensor:
    """Permute observed per-token trigger rows within the active phase of a prompt.

    Preserves exact trigger count, per-neuron counts, summed squared individual write norms,
    and summed squared combined vector norms across the recorded length.
    """
    if schedule.ndim != 2:
        raise ValueError(f"Expected 2D schedule [T, K], got {tuple(schedule.shape)}")
    t_total = schedule.shape[0]
    out = schedule.clone()
    if t_total == 0:
        return out
    if phase == "all":
        lo, hi = 0, t_total
    elif phase == "prefill":
        lo, hi = 0, min(prompt_len, t_total)
    elif phase == "decode":
        lo, hi = min(prompt_len, t_total), t_total
    else:
        raise ValueError(f"Unknown phase: {phase!r}")
    span = hi - lo
    if span <= 1:
        return out
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(span, generator=g)
    out[lo:hi] = schedule[lo:hi][perm]
    return out


def compute_schedule_energy(
    schedule: torch.Tensor,
    unit_write_norms_sq: torch.Tensor,
    push_vecs: torch.Tensor,
    prompt_len: int | None = None,
) -> dict[str, Any]:
    """Compute trigger counts, rates, and summed squared write norms from a [T, K] schedule."""
    s = schedule.float().cpu()
    t_total, k = s.shape
    per_neuron = s.sum(dim=0)
    trigger_count = int(per_neuron.sum().item())
    sum_sq_write_norm = float((per_neuron * unit_write_norms_sq.float().cpu()).sum().item())
    if t_total > 0 and k > 0:
        deltas = s @ push_vecs.float().cpu()  # [T, d_model]
        sum_sq_vec_norm = float((deltas ** 2).sum().item())
        active_tokens = int((s.sum(dim=1) > 0).sum().item())
    else:
        sum_sq_vec_norm = 0.0
        active_tokens = 0
    prefill_triggers = int(s[:prompt_len].sum().item()) if prompt_len is not None else None
    decode_triggers = int(s[prompt_len:].sum().item()) if prompt_len is not None else None
    denom = max(t_total * max(k, 1), 1)
    return {
        "n_tokens": int(t_total),
        "n_neurons": int(k),
        "trigger_count": trigger_count,
        "active_tokens": active_tokens,
        "token_trigger_rate": float(active_tokens / max(t_total, 1)),
        "event_rate": float(trigger_count / denom),
        "prefill_triggers": prefill_triggers,
        "decode_triggers": decode_triggers,
        "per_neuron_counts": [int(x) for x in per_neuron.tolist()],
        "sum_sq_write_norm": sum_sq_write_norm,
        "sum_sq_vec_norm": sum_sq_vec_norm,
        "zero_trigger": trigger_count == 0,
    }


def verify_energy_match(
    orig_energy: dict[str, Any],
    replayed_energy: dict[str, Any],
    orig_len: int,
    actual_len: int,
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Compare scheduled/original trigger energy against actually applied replayed energy."""
    orig_e = float(orig_energy["sum_sq_write_norm"])
    rep_e = float(replayed_energy["sum_sq_write_norm"])
    orig_v = float(orig_energy["sum_sq_vec_norm"])
    rep_v = float(replayed_energy["sum_sq_vec_norm"])
    orig_c = int(orig_energy["trigger_count"])
    rep_c = int(replayed_energy["trigger_count"])
    e_diff = rep_e - orig_e
    e_ratio = (rep_e / orig_e) if orig_e > 1e-12 else (1.0 if rep_e <= 1e-12 else float("inf"))
    v_ratio = (rep_v / orig_v) if orig_v > 1e-12 else (1.0 if rep_v <= 1e-12 else float("inf"))
    exact = (orig_c == rep_c) and (abs(e_diff) <= tol * max(1.0, orig_e))
    return {
        "orig_len": int(orig_len),
        "actual_len": int(actual_len),
        "truncated": actual_len < orig_len,
        "extended": actual_len > orig_len,
        "scheduled_count": orig_c,
        "applied_count": rep_c,
        "count_diff": rep_c - orig_c,
        "scheduled_energy_sq": orig_e,
        "applied_energy_sq": rep_e,
        "energy_diff": e_diff,
        "energy_ratio": e_ratio,
        "scheduled_vec_energy_sq": orig_v,
        "applied_vec_energy_sq": rep_v,
        "vec_energy_ratio": v_ratio,
        "exact_match": bool(exact),
        "zero_trigger": orig_c == 0,
    }


# ---------------------------------------------------------------------------
# Timing Hook Engine (identity, continuous, triggered, permuted; prefill/decode)
# ---------------------------------------------------------------------------

class TimingController:
    """Context manager attaching layer-L0 pre/post hooks on mlp.down_proj for timed steering.

    Supports batched teacher forcing and batched KV-cached generation with left-padding and
    early-EOS tracking. Records exact per-item trigger schedules, activation signs, and energy.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        down_proj: torch.nn.Module,
        layer: int,
        mode: str,
        phase: str = "all",
        group: NeuronGroup | None = None,
        push_vecs: torch.Tensor | None = None,
        unit_write_norms_sq: torch.Tensor | None = None,
        thresholds: dict[str, torch.Tensor] | None = None,
        prompt_lens: list[int] | None = None,
        pad_lens: list[int] | None = None,
        stop_ids: set[int] | None = None,
        permuted_schedules: list[torch.Tensor] | None = None,
        device: str | torch.device = "cpu",
    ):
        if mode not in ("identity", "continuous", "triggered", "permuted"):
            raise ValueError(f"Unknown mode: {mode!r}")
        if phase not in ("all", "prefill", "decode"):
            raise ValueError(f"Unknown phase: {phase!r}")
        self.model = model
        self.down_proj = down_proj
        self.layer = layer
        self.mode = mode
        self.phase = phase
        self.group = group
        self.push_vecs = push_vecs.float() if push_vecs is not None else None
        self.unit_write_norms_sq = unit_write_norms_sq.float() if unit_write_norms_sq is not None else None
        self.thresholds = thresholds
        self.prompt_lens = list(prompt_lens or [])
        self.pad_lens = list(pad_lens or [])
        self.stop_ids = set(stop_ids or set())
        self.permuted_schedules = permuted_schedules
        self.device = torch.device(device)

        self._hooks: list[Any] = []
        self._step = 0
        self._is_prefill = True
        self._active: list[bool] = []
        self._current_fired: torch.Tensor | None = None
        self._recorded_chunks: list[list[torch.Tensor]] = []
        self._pos_sign_events = 0
        self._neg_sign_events = 0

        if self.group is not None:
            self._neuron_idx = torch.tensor(self.group.neurons, dtype=torch.long, device=self.device)
            self._is_pos_side = torch.tensor(
                [s == "pos" for s in self.group.trigger_sides], dtype=torch.bool, device=self.device
            )
            if self.thresholds is not None:
                self._p97 = self.thresholds["p97"][self.group.neurons].to(self.device, torch.float32)
                self._p3 = self.thresholds["p3"][self.group.neurons].to(self.device, torch.float32)
            else:
                self._p97 = None
                self._p3 = None
        else:
            self._neuron_idx = None
            self._is_pos_side = None
            self._p97 = None
            self._p3 = None

        self._push_vecs_dev: torch.Tensor | None = None

    def reset_batch(
        self,
        prompt_lens: list[int],
        pad_lens: list[int],
        permuted_schedules: list[torch.Tensor] | None = None,
    ) -> None:
        self.prompt_lens = list(prompt_lens)
        self.pad_lens = list(pad_lens)
        if permuted_schedules is not None:
            self.permuted_schedules = permuted_schedules
        b = len(self.prompt_lens)
        self._step = 0
        self._is_prefill = True
        self._active = [True] * b
        self._current_fired = None
        self._recorded_chunks = [[] for _ in range(b)]
        self._pos_sign_events = 0
        self._neg_sign_events = 0

    def _phase_enabled(self) -> bool:
        if self.phase == "all":
            return True
        if self.phase == "prefill":
            return self._is_prefill
        return not self._is_prefill

    def _model_pre_hook(self, _mod: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids is None:
            emb = kwargs.get("inputs_embeds")
            bsz = emb.shape[0]
        else:
            bsz = ids.shape[0]
        if not self._recorded_chunks:
            # Fallback if reset_batch was not called explicitly.
            t_cur = ids.shape[1] if ids is not None else kwargs["inputs_embeds"].shape[1]
            self.reset_batch([t_cur] * bsz, [0] * bsz, self.permuted_schedules)
        if self._step == 0:
            self._is_prefill = True
            self._active = [True] * bsz
        else:
            self._is_prefill = False
            if ids is not None and ids.shape[1] == 1 and self.stop_ids:
                toks = ids[:, 0].tolist()
                for b, tok in enumerate(toks):
                    if tok in self.stop_ids:
                        self._active[b] = False

    def _down_pre_hook(self, _mod: Any, inp: tuple[Any, ...]) -> None:
        if self.mode == "identity" or self.push_vecs is None:
            self._current_fired = None
            return
        a = inp[0]  # [B, T, n_neurons]
        bsz, seq_len = a.shape[0], a.shape[1]
        k = self.push_vecs.shape[0]
        fired = torch.zeros((bsz, seq_len, k), dtype=torch.float32, device=a.device)

        phase_on = self._phase_enabled()
        if phase_on:
            if self.mode == "continuous":
                if self._is_prefill:
                    for b in range(bsz):
                        p0 = self.pad_lens[b]
                        p1 = p0 + self.prompt_lens[b]
                        fired[b, p0:p1, :] = 1.0
                else:
                    for b in range(bsz):
                        if self._active[b]:
                            fired[b, :, :] = 1.0

            elif self.mode == "triggered":
                if self._neuron_idx is None or self._p97 is None or self._p3 is None:
                    raise RuntimeError("Triggered mode requires group and thresholds.")
                sub = a.index_select(-1, self._neuron_idx).float()  # [B, T, K]
                pos_hit = sub > self._p97.view(1, 1, -1)
                neg_hit = sub < self._p3.view(1, 1, -1)
                raw = torch.where(self._is_pos_side.view(1, 1, -1), pos_hit, neg_hit)
                if self._is_prefill:
                    for b in range(bsz):
                        p0 = self.pad_lens[b]
                        p1 = p0 + self.prompt_lens[b]
                        fired[b, p0:p1, :] = raw[b, p0:p1, :].float()
                else:
                    for b in range(bsz):
                        if self._active[b]:
                            fired[b, :, :] = raw[b, :, :].float()
                # Track actual activation signs on triggered events.
                hit_mask = fired > 0.5
                if hit_mask.any():
                    hit_vals = sub[hit_mask]
                    self._pos_sign_events += int((hit_vals > 0).sum().item())
                    self._neg_sign_events += int((hit_vals < 0).sum().item())

            elif self.mode == "permuted":
                if self.permuted_schedules is None:
                    raise RuntimeError("Permuted mode requires permuted_schedules.")
                if self._is_prefill:
                    for b in range(bsz):
                        sched = self.permuted_schedules[b]
                        p0 = self.pad_lens[b]
                        l_use = min(self.prompt_lens[b], sched.shape[0])
                        if l_use > 0:
                            fired[b, p0:p0 + l_use, :] = sched[:l_use].to(a.device, torch.float32)
                else:
                    for b in range(bsz):
                        if not self._active[b]:
                            continue
                        sched = self.permuted_schedules[b]
                        pos = self.prompt_lens[b] + self._step - 1
                        if 0 <= pos < sched.shape[0]:
                            fired[b, 0, :] = sched[pos].to(a.device, torch.float32)

        # Record exact applied schedule per batch element (excluding left-pad and post-EOS).
        if self._is_prefill:
            for b in range(bsz):
                p0 = self.pad_lens[b]
                p1 = p0 + self.prompt_lens[b]
                self._recorded_chunks[b].append(fired[b, p0:p1, :].detach().cpu())
        else:
            for b in range(bsz):
                if self._active[b]:
                    self._recorded_chunks[b].append(fired[b, :, :].detach().cpu())

        self._current_fired = fired

    def _down_post_hook(self, _mod: Any, _inp: Any, out: torch.Tensor) -> torch.Tensor:
        self._step += 1
        if self.mode == "identity" or self._current_fired is None or self.push_vecs is None:
            return out
        if self._push_vecs_dev is None or self._push_vecs_dev.device != out.device or self._push_vecs_dev.dtype != out.dtype:
            self._push_vecs_dev = self.push_vecs.to(device=out.device, dtype=out.dtype)
        delta = torch.matmul(self._current_fired.to(out.dtype), self._push_vecs_dev)
        return out + delta

    def get_schedules(self) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        k = self.push_vecs.shape[0] if self.push_vecs is not None else 0
        for chunks in self._recorded_chunks:
            if chunks:
                out.append(torch.cat(chunks, dim=0))
            else:
                out.append(torch.zeros((0, k), dtype=torch.float32))
        return out

    def sign_summary(self) -> dict[str, int]:
        return {"pos_sign_events": self._pos_sign_events, "neg_sign_events": self._neg_sign_events}

    def __enter__(self) -> "TimingController":
        self._hooks.append(self.model.register_forward_pre_hook(self._model_pre_hook, with_kwargs=True))
        self._hooks.append(self.down_proj.register_forward_pre_hook(self._down_pre_hook))
        self._hooks.append(self.down_proj.register_forward_hook(self._down_post_hook))
        return self

    def __exit__(self, *_exc: Any) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


def build_push_tensors(
    W_down: torch.Tensor,
    p50: float,
    group: NeuronGroup | None = None,
    raw_vector: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (push_vecs [K, d_model], unit_write_norms_sq [K]) for a group or raw residual vector."""
    if raw_vector is not None:
        v = raw_vector.detach().float().cpu().unsqueeze(0)
        return v, (v.norm(dim=-1) ** 2)
    if group is None:
        raise ValueError("Provide either group or raw_vector.")
    W = W_down.detach().float().cpu()
    cols = W[:, group.neurons]  # [d_model, K]
    units = cols / cols.norm(dim=0, keepdim=True).clamp_min(1e-8)
    scales = torch.tensor([dz * p50 for dz in group.doses], dtype=torch.float32)
    push_vecs = (units * scales.unsqueeze(0)).T.contiguous()  # [K, d_model]
    norms_sq = scales ** 2
    return push_vecs, norms_sq


# ---------------------------------------------------------------------------
# Model-side helpers: calibration, activation capture, batched LOO, generation
# ---------------------------------------------------------------------------

def load_p50_and_diffmeans(s: Steerable, pairs: list[dict[str, str]]) -> tuple[dict[int, float], dict[int, torch.Tensor]]:
    p50_path = RUNS / "p50.json"
    dm_path = RUNS / "diffmeans.pt"
    if p50_path.exists():
        s.p50 = {int(k): float(v) for k, v in json.loads(p50_path.read_text()).items()}
    else:
        s.calibrate([s.chat(p["q"], p["plain"]) for p in pairs])
    if dm_path.exists():
        dm = torch.load(dm_path, map_location="cpu", weights_only=False)
        dm = {int(k): v.float().cpu() for k, v in dm.items()}
    else:
        R_L0 = []
        for p in pairs:
            prompt = s.chat(p["q"])
            r_phi = s.resid_mean(prompt + p["philo"], len(prompt), [L0])[L0]
            r_pln = s.resid_mean(prompt + p["plain"], len(prompt), [L0])[L0]
            R_L0.append(r_phi - r_pln)
        dm = {L0: torch.stack(R_L0).mean(0)}
    return s.p50, dm


@torch.inference_mode()
def capture_layer_swiglu_tokens(
    s: Steerable,
    text: str,
    start_char: int,
    layer: int = L0,
) -> torch.Tensor:
    """Capture per-token SwiGLU activations [T_ans, n_neurons] at/after start_char on layer L0."""
    enc = s.tok(text, return_tensors="pt", return_offsets_mapping=True)
    offs = enc.pop("offset_mapping")[0]
    mask = (offs[:, 0] >= start_char).to(s.device)
    enc = enc.to(s.device)
    captured: list[torch.Tensor] = []

    def pre(_m: Any, inp: tuple[Any, ...]) -> None:
        a = inp[0][0].float()
        captured.append(a[mask].detach().cpu())

    h = s.down[layer].register_forward_pre_hook(pre)
    try:
        s.model(**enc)
    finally:
        h.remove()
    return captured[0]


@torch.inference_mode()
def answer_log_likelihood_batch(
    s: Steerable,
    input_ids: torch.Tensor,
    ans_mask: torch.Tensor,
    layer: int,
    ablate_neurons: list[int] | None = None,
    clamp_values: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute mean per-token answer log-likelihood for a batch of identical sequences,
    optionally ablating neuron ablate_neurons[b] in batch row b at layer L0.
    """
    bsz = 1 if ablate_neurons is None else len(ablate_neurons)
    ids = input_ids.expand(bsz, -1).to(s.device)
    hooks = []
    if ablate_neurons is not None:
        row_idx = torch.arange(bsz, device=s.device)
        neu_idx = torch.tensor(ablate_neurons, dtype=torch.long, device=s.device)
        vals = None if clamp_values is None else clamp_values[ablate_neurons].to(s.device)

        def pre(_m: Any, inp: tuple[Any, ...]) -> tuple[Any, ...]:
            x = inp[0].clone()
            if vals is None:
                x[row_idx, :, neu_idx] = 0.0
            else:
                x[row_idx, :, neu_idx] = vals.to(x.dtype).unsqueeze(1)
            return (x,) + inp[1:]

        hooks.append(s.down[layer].register_forward_pre_hook(pre))
    try:
        logits = s.model(input_ids=ids).logits[:, :-1, :].float()  # [B, T-1, V]
    finally:
        for h in hooks:
            h.remove()
    tgt = ids[:, 1:]  # [B, T-1]
    logp = torch.nn.functional.log_softmax(logits, dim=-1)
    tok_lp = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)  # [B, T-1]
    m = ans_mask[1:].to(s.device, torch.float32).unsqueeze(0)  # [1, T-1]
    denom = m.sum(dim=-1).clamp_min(1.0)
    return (tok_lp * m).sum(dim=-1).div(denom).detach().cpu()


@torch.inference_mode()
def run_loo_causal_rerank(
    s: Steerable,
    pairs: list[dict[str, str]],
    screen_neurons: list[int],
    layer: int,
    batch_size: int,
    ckpt_path: Path,
    clamp_median: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact leave-one-out causal rerank over screened neurons on contrast pairs (resumable)."""
    # Tokenize all pairs once.
    tokenized = []
    for p in pairs:
        prompt = s.chat(p["q"])
        pair_rec = {}
        for key in ("philo", "plain"):
            text = prompt + p[key]
            enc = s.tok(text, return_tensors="pt", return_offsets_mapping=True)
            offs = enc.pop("offset_mapping")[0]
            mask = offs[:, 0] >= len(prompt)
            pair_rec[key] = (enc["input_ids"], mask)
        tokenized.append(pair_rec)

    # Baseline margins per pair.
    base_margins = []
    for rec in tokenized:
        ll_phi = float(answer_log_likelihood_batch(s, *rec["philo"], layer=layer)[0])
        ll_pln = float(answer_log_likelihood_batch(s, *rec["plain"], layer=layer)[0])
        base_margins.append(ll_phi - ll_pln)

    # Load any resumed LOO rows.
    done: dict[int, list[float]] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if len(row["effects"]) == len(pairs):
                done[int(row["neuron"])] = [float(x) for x in row["effects"]]

    todo = [n for n in screen_neurons if n not in done]
    print(f"[loo] {len(screen_neurons)} screened neurons, {len(done)} cached, {len(todo)} to evaluate", flush=True)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(todo), batch_size):
        chunk = todo[start:start + batch_size]
        t0 = time.time()
        chunk_effects = torch.zeros((len(pairs), len(chunk)), dtype=torch.float32)
        for pi, rec in enumerate(tokenized):
            ll_phi = answer_log_likelihood_batch(
                s, *rec["philo"], layer=layer, ablate_neurons=chunk, clamp_values=clamp_median
            )
            ll_pln = answer_log_likelihood_batch(
                s, *rec["plain"], layer=layer, ablate_neurons=chunk, clamp_values=clamp_median
            )
            # Positive effect => ablating neuron reduces philo-vs-plain margin.
            chunk_effects[pi] = base_margins[pi] - (ll_phi - ll_pln)
        with ckpt_path.open("a") as f:
            for ci, n in enumerate(chunk):
                effs = [round(float(x), 6) for x in chunk_effects[:, ci].tolist()]
                done[n] = effs
                f.write(json.dumps({"neuron": int(n), "effects": effs}) + "\n")
        mps_cleanup(s.device)
        print(
            f"  [loo] {min(start + len(chunk), len(todo))}/{len(todo)} ({time.time() - t0:.1f}s)",
            flush=True,
        )

    effects = torch.tensor([done[n] for n in screen_neurons], dtype=torch.float32).T.contiguous()  # [N_pairs, N_screen]
    return effects


@torch.inference_mode()
def generate_with_timing(
    s: Steerable,
    prompts: list[str],
    mode: str,
    phase: str = "all",
    group: NeuronGroup | None = None,
    raw_vector: torch.Tensor | None = None,
    thresholds: dict[str, torch.Tensor] | None = None,
    permuted_schedules: list[torch.Tensor] | None = None,
    max_new_tokens: int = 120,
    batch_size: int = 8,
    layer: int = L0,
) -> tuple[list[str], list[dict[str, Any]], list[torch.Tensor]]:
    """Length-sorted batched greedy generation with exact timing hooks, token IDs, and energy logs."""
    chats = [s.chat(p) for p in prompts]
    n = len(chats)
    s.tok.padding_side = "left"
    stop_list = [
        tid for tid in (
            s.tok.convert_tokens_to_ids("<|im_end|>"),
            s.tok.convert_tokens_to_ids("<|endoftext|>"),
        ) if tid is not None and tid >= 0
    ]
    pad_id = s.tok.pad_token_id if s.tok.pad_token_id is not None else s.tok.eos_token_id
    stop_set = set(stop_list)
    if pad_id is not None:
        stop_set.add(int(pad_id))

    # Pre-tokenize individually to get exact unpadded prompt lengths for length-sorting.
    raw_ids = [s.tok(c, add_special_tokens=True)["input_ids"] for c in chats]
    order = sorted(range(n), key=lambda i: len(raw_ids[i]))

    if mode == "identity" or (group is None and raw_vector is None):
        push_vecs, norms_sq = None, None
    else:
        push_vecs, norms_sq = build_push_tensors(s.down[layer].weight, s.p50[layer], group=group, raw_vector=raw_vector)

    outputs: list[str] = [""] * n
    metas: list[dict[str, Any]] = [{} for _ in range(n)]
    schedules_out: list[torch.Tensor] = [torch.zeros((0, 0)) for _ in range(n)]

    for b0 in range(0, n, batch_size):
        idxs = order[b0:b0 + batch_size]
        batch_chats = [chats[i] for i in idxs]
        enc = s.tok(batch_chats, return_tensors="pt", padding=True).to(s.device)
        t_pad = enc["input_ids"].shape[1]
        p_lens = [int(enc["attention_mask"][bi].sum().item()) for bi in range(len(idxs))]
        pad_lens = [t_pad - pl for pl in p_lens]
        batch_perm = None if permuted_schedules is None else [permuted_schedules[i] for i in idxs]

        kw = dict(
            do_sample=False,
            max_new_tokens=max_new_tokens,
            repetition_penalty=1.1,
            eos_token_id=stop_list,
            pad_token_id=pad_id,
        )

        if mode == "unsteered":
            gen_ids = s.model.generate(**enc, **kw)
            batch_scheds = [torch.zeros((pl, 0), dtype=torch.float32) for pl in p_lens]
            sign_info = {"pos_sign_events": 0, "neg_sign_events": 0}
        else:
            ctrl = TimingController(
                model=s.model,
                down_proj=s.down[layer],
                layer=layer,
                mode=mode,
                phase=phase,
                group=group,
                push_vecs=push_vecs,
                unit_write_norms_sq=norms_sq,
                thresholds=thresholds,
                prompt_lens=p_lens,
                pad_lens=pad_lens,
                stop_ids=stop_set,
                permuted_schedules=batch_perm,
                device=s.device,
            )
            ctrl.reset_batch(p_lens, pad_lens, batch_perm)
            with ctrl:
                gen_ids = s.model.generate(**enc, **kw)
            batch_scheds = ctrl.get_schedules()
            sign_info = ctrl.sign_summary()

        new_tokens = gen_ids[:, t_pad:].detach().cpu()
        decoded = s.tok.batch_decode(new_tokens, skip_special_tokens=True)

        for bi, orig_i in enumerate(idxs):
            outputs[orig_i] = decoded[bi]
            # Strip trailing pad/eos tokens from generated_token_ids for clean logging.
            g_ids = new_tokens[bi].tolist()
            trimmed: list[int] = []
            for tid in g_ids:
                trimmed.append(int(tid))
                if tid in stop_list:
                    break
            sched = batch_scheds[bi]
            schedules_out[orig_i] = sched
            if push_vecs is not None and norms_sq is not None:
                energy = compute_schedule_energy(sched, norms_sq, push_vecs, prompt_len=p_lens[bi])
            else:
                energy = {
                    "n_tokens": int(p_lens[bi] + max(0, len(trimmed) - 1)),
                    "n_neurons": 0,
                    "trigger_count": 0,
                    "active_tokens": 0,
                    "token_trigger_rate": 0.0,
                    "event_rate": 0.0,
                    "prefill_triggers": 0,
                    "decode_triggers": 0,
                    "per_neuron_counts": [],
                    "sum_sq_write_norm": 0.0,
                    "sum_sq_vec_norm": 0.0,
                    "zero_trigger": True,
                }
            metas[orig_i] = {
                "prompt_idx": orig_i,
                "prompt": prompts[orig_i],
                "prompt_len": p_lens[bi],
                "gen_len": len(trimmed),
                "prompt_token_ids": [int(x) for x in raw_ids[orig_i]],
                "generated_token_ids": trimmed,
                "energy": energy,
                "sign_summary": sign_info,
            }
        mps_cleanup(s.device)
    return outputs, metas, schedules_out


# ---------------------------------------------------------------------------
# Teacher-forced prefix energy verification
# ---------------------------------------------------------------------------

@torch.inference_mode()
def verify_teacher_forced_energy(
    s: Steerable,
    pairs: list[dict[str, str]],
    groups: dict[str, NeuronGroup],
    thresholds: dict[str, torch.Tensor],
    layer: int = L0,
    seed: int = 123,
) -> dict[str, Any]:
    """Verify that within-prompt permuted replay preserves exact trigger count and summed
    squared write norms on fixed teacher-forced prefixes across all 5 rankings.
    """
    summary: dict[str, Any] = {}
    for rname, group in groups.items():
        push_vecs, norms_sq = build_push_tensors(s.down[layer].weight, s.p50[layer], group=group)
        per_pair = []
        all_exact = True
        zero_count = 0
        for pi, p in enumerate(pairs):
            text = s.chat(p["q"], p["plain"])
            enc = s.tok(text, return_tensors="pt").to(s.device)
            t_len = int(enc["input_ids"].shape[1])

            ctrl_trig = TimingController(
                model=s.model, down_proj=s.down[layer], layer=layer,
                mode="triggered", phase="all", group=group,
                push_vecs=push_vecs, unit_write_norms_sq=norms_sq,
                thresholds=thresholds, prompt_lens=[t_len], pad_lens=[0],
                device=s.device,
            )
            ctrl_trig.reset_batch([t_len], [0])
            with ctrl_trig:
                s.model(**enc)
            sched_orig = ctrl_trig.get_schedules()[0]
            e_orig = compute_schedule_energy(sched_orig, norms_sq, push_vecs)

            sched_perm = permute_trigger_schedule(sched_orig, prompt_len=t_len, phase="all", seed=seed + pi)
            ctrl_perm = TimingController(
                model=s.model, down_proj=s.down[layer], layer=layer,
                mode="permuted", phase="all", group=group,
                push_vecs=push_vecs, unit_write_norms_sq=norms_sq,
                prompt_lens=[t_len], pad_lens=[0], permuted_schedules=[sched_perm],
                device=s.device,
            )
            ctrl_perm.reset_batch([t_len], [0], [sched_perm])
            with ctrl_perm:
                s.model(**enc)
            sched_rep = ctrl_perm.get_schedules()[0]
            e_rep = compute_schedule_energy(sched_rep, norms_sq, push_vecs)

            ver = verify_energy_match(e_orig, e_rep, orig_len=t_len, actual_len=t_len)
            if not ver["exact_match"]:
                all_exact = False
            if ver["zero_trigger"]:
                zero_count += 1
            per_pair.append({"pair_idx": pi, **ver})

        summary[rname] = {
            "n_pairs": len(pairs),
            "all_exact_match": all_exact,
            "zero_trigger_pairs": zero_count,
            "mean_trigger_count": round(st.mean(r["scheduled_count"] for r in per_pair), 3),
            "mean_energy_sq": round(st.mean(r["scheduled_energy_sq"] for r in per_pair), 4),
            "max_abs_energy_diff": max(abs(r["energy_diff"]) for r in per_pair),
            "per_pair": per_pair,
        }
        mps_cleanup(s.device)
    return summary


# ---------------------------------------------------------------------------
# Development selection, freezing, bootstrap, stratification, and reporting
# ---------------------------------------------------------------------------

def select_frozen_config(
    dev_configs: dict[str, dict[str, Any]],
    overlap_tol: float = OVERLAP_TOL,
    min_philo: float = 0.5,
    force_ranking: str | None = None,
) -> dict[str, Any]:
    """Deterministically select the primary (ranking, continuous_strength, triggered_strength)
    from development tuning summary.

    Prefers the triggered configuration with the highest helpfulness (breaking ties by coherence,
    then lower degeneration, then philosophy) that achieves at least min_philo and has a matched
    continuous configuration of the same ranking within overlap_tol philosophy points (falling back
    to closest philosophy match if no pair is within overlap_tol).
    """
    candidates_rankings = [force_ranking] if force_ranking else list(ALL_RANKINGS)
    best_pair: dict[str, Any] | None = None
    best_key: tuple[float, ...] | None = None

    for rname in candidates_rankings:
        trig_cfgs = [c for c in dev_configs.values() if c.get("ranking") == rname and c.get("timing") == "triggered"]
        cont_cfgs = [c for c in dev_configs.values() if c.get("ranking") == rname and c.get("timing") == "continuous"]
        if not trig_cfgs or not cont_cfgs:
            continue
        for tc in trig_cfgs:
            # Find continuous config with closest achieved philosophy.
            cc = min(cont_cfgs, key=lambda x: abs(x["philo"] - tc["philo"]))
            philo_gap = abs(tc["philo"] - cc["philo"])
            in_overlap = 1.0 if philo_gap <= overlap_tol else 0.0
            above_min = 1.0 if tc["philo"] >= min_philo else 0.0
            non_degen = 1.0 - float(tc.get("degen_rate", 0.0))
            key = (
                above_min,
                in_overlap,
                float(tc["helpful"]) - float(cc["helpful"]),
                float(tc["helpful"]),
                float(tc["coherence"]),
                non_degen,
                -philo_gap,
                float(tc["philo"]),
            )
            if best_key is None or key > best_key:
                best_key = key
                best_pair = {
                    "ranking": rname,
                    "triggered_config": tc["name"],
                    "triggered_strength": float(tc["strength"]),
                    "continuous_config": cc["name"],
                    "continuous_strength": float(cc["strength"]),
                    "dev_triggered_philo": float(tc["philo"]),
                    "dev_continuous_philo": float(cc["philo"]),
                    "dev_philo_gap": float(philo_gap),
                    "dev_triggered_helpful": float(tc["helpful"]),
                    "dev_continuous_helpful": float(cc["helpful"]),
                    "overlap_satisfied_on_dev": bool(in_overlap),
                }

    if best_pair is None:
        raise RuntimeError("No valid (triggered, continuous) development config pair found to freeze.")
    return best_pair


def paired_bootstrap_ci(
    values_a: list[float],
    values_b: list[float] | None = None,
    n_boot: int = 10000,
    seed: int = 0,
) -> dict[str, float]:
    """Whole-case paired bootstrap (10,000 resamples, 95% percentile CI)."""
    n = len(values_a)
    if n == 0:
        return {"mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "n": 0}
    a = torch.tensor(values_a, dtype=torch.float64)
    diff = a if values_b is None else (a - torch.tensor(values_b, dtype=torch.float64))
    point = float(diff.mean().item())
    if n == 1 or n_boot <= 0:
        return {"mean": point, "ci_low": point, "ci_high": point, "n": n}
    g = torch.Generator().manual_seed(seed)
    # Chunk resamples to bound memory while staying fast.
    means = []
    chunk = 2000
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        idx = torch.randint(0, n, (m, n), generator=g)
        means.append(diff[idx].mean(dim=1))
    boot = torch.cat(means)
    lo = float(torch.quantile(boot, 0.025).item())
    hi = float(torch.quantile(boot, 0.975).item())
    return {"mean": point, "ci_low": lo, "ci_high": hi, "n": n}


def stratify_by_trigger_rate(
    triggered_rows: list[dict[str, Any]],
    meta_by_prompt: dict[int, dict[str, Any]],
    comparison_rows: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Stratify confirmation items by zero-trigger vs low/mid/high non-zero trigger rate."""
    zero_ids: list[int] = []
    nonzero: list[tuple[float, int]] = []
    for r in triggered_rows:
        pi = int(r["i"])
        m = meta_by_prompt.get(pi, {})
        e = m.get("energy", {})
        if e.get("zero_trigger", False) or float(e.get("event_rate", 0.0)) == 0.0:
            zero_ids.append(pi)
        else:
            nonzero.append((float(e.get("event_rate", 0.0)), pi))

    nonzero.sort(key=lambda x: (x[0], x[1]))
    k = len(nonzero)
    t1 = k // 3
    t2 = (2 * k) // 3
    strata_ids = {
        "zero_trigger": zero_ids,
        "low_rate": [pi for _, pi in nonzero[:t1]],
        "mid_rate": [pi for _, pi in nonzero[t1:t2]],
        "high_rate": [pi for _, pi in nonzero[t2:]],
    }
    row_by_i = {int(r["i"]): r for r in triggered_rows}
    out: dict[str, Any] = {}
    for sname, ids in strata_ids.items():
        if not ids:
            out[sname] = {"n": 0}
            continue
        rs = [row_by_i[i] for i in ids]
        rates = [float(meta_by_prompt.get(i, {}).get("energy", {}).get("event_rate", 0.0)) for i in ids]
        entry: dict[str, Any] = {
            "n": len(ids),
            "mean_event_rate": round(st.mean(rates), 5),
            "philo": round(st.mean(float(r["philo"]) for r in rs), 3),
            "helpful": round(st.mean(float(r["helpful"]) for r in rs), 3),
            "coherence": round(st.mean(float(r["coherence"]) for r in rs), 3),
            "degen_rate": round(st.mean(1.0 if r["degenerate"] else 0.0 for r in rs), 3),
        }
        if comparison_rows is not None:
            crs = [comparison_rows[i] for i in ids if i in comparison_rows]
            if len(crs) == len(rs):
                entry["delta_helpful_vs_ref"] = round(
                    st.mean(float(a["helpful"]) - float(b["helpful"]) for a, b in zip(rs, crs)), 3
                )
                entry["delta_philo_vs_ref"] = round(
                    st.mean(float(a["philo"]) - float(b["philo"]) for a, b in zip(rs, crs)), 3
                )
        out[sname] = entry
    return out


def primary_continuous_arm_name(ranking: str | None) -> str | None:
    """Return the frozen primary continuous arm name for a ranking.

    When ranking == 'omp', use 'omp_selected_continuous' so the frozen selected
    continuous arm never collides with the Experiment 0.2 reference 'omp_continuous'.
    """
    if not ranking:
        return None
    return "omp_selected_continuous" if ranking == "omp" else f"{ranking}_continuous"


def build_report(
    judge_rows: list[dict[str, Any]],
    confirm_meta: list[dict[str, Any]],
    tf_energy: dict[str, Any] | None = None,
    frozen: dict[str, Any] | None = None,
    n_boot: int = 10000,
    overlap_tol: float = OVERLAP_TOL,
) -> dict[str, Any]:
    """Build full AS confirmation report from claude_judge.py-compatible score rows."""
    by_cfg: dict[str, dict[int, dict[str, Any]]] = {}
    for r in judge_rows:
        by_cfg.setdefault(r["cfg"], {})[int(r["i"])] = r

    meta_by_cfg: dict[str, dict[int, dict[str, Any]]] = {}
    for m in confirm_meta:
        meta_by_cfg.setdefault(m["cfg"], {})[int(m["prompt_idx"])] = m

    # Identify primary comparison config names from frozen config (or naming convention).
    primary_ranking = frozen["selection"]["ranking"] if frozen and "selection" in frozen else None
    trig_name = f"{primary_ranking}_triggered" if primary_ranking else next((c for c in by_cfg if c.endswith("_triggered")), None)
    inferred_ranking = primary_ranking or (
        trig_name[: -len("_triggered")] if trig_name and trig_name.endswith("_triggered") else None
    )
    cont_name = (
        primary_continuous_arm_name(primary_ranking)
        if primary_ranking
        else next((c for c in by_cfg if c.endswith("_continuous") and c != "omp_continuous"), None)
    )
    pref_name = f"{inferred_ranking}_prefill_only" if inferred_ranking else next((c for c in by_cfg if c.endswith("_prefill_only")), None)
    dec_name = f"{inferred_ranking}_decode_only" if inferred_ranking else next((c for c in by_cfg if c.endswith("_decode_only")), None)
    perm_cfgs = sorted(c for c in by_cfg if inferred_ranking and c.startswith(f"{inferred_ranking}_permuted"))
    rand_trig_cfgs = sorted(c for c in by_cfg if inferred_ranking and c.startswith(f"{inferred_ranking}_rand_trig_"))
    rand_cont_cfgs = sorted(c for c in by_cfg if inferred_ranking and c.startswith(f"{inferred_ranking}_rand_cont_"))

    # Reject missing scores for either primary arm before computing summaries or contrasts.
    missing_primary = [
        f"{role}={arm!r}"
        for role, arm in (("triggered", trig_name), ("continuous", cont_name))
        if not arm or arm not in by_cfg or not by_cfg[arm]
    ]
    if missing_primary:
        raise ValueError(f"Missing judge scores for primary arm(s): {', '.join(missing_primary)}")

    for role, arm in (("triggered", trig_name), ("continuous", cont_name)):
        assert arm is not None
        for idx, row in sorted(by_cfg[arm].items()):
            for metric in ("philo", "helpful", "coherence"):
                val = row.get(metric)
                if val is None or not math.isfinite(float(val)):
                    raise ValueError(
                        f"Missing or non-finite {metric!r} score for primary {role} arm {arm!r} prompt {idx}"
                    )
            if row.get("degenerate") is None:
                raise ValueError(f"Missing 'degenerate' score for primary {role} arm {arm!r} prompt {idx}")
        expected_meta_ids = set(meta_by_cfg.get(arm, {}))
        missing_meta_ids = sorted(expected_meta_ids - set(by_cfg[arm]))
        if missing_meta_ids:
            raise ValueError(
                f"Missing judge scores for primary {role} arm {arm!r} on prompt(s): {missing_meta_ids}"
            )

    assert trig_name is not None and cont_name is not None
    trig_ids = set(by_cfg[trig_name])
    cont_ids = set(by_cfg[cont_name])
    if trig_ids != cont_ids:
        missing_in_trig = sorted(cont_ids - trig_ids)
        missing_in_cont = sorted(trig_ids - cont_ids)
        raise ValueError(
            f"Incomplete paired scores between primary arms {trig_name!r} and {cont_name!r}: "
            f"missing in {trig_name!r}={missing_in_trig}, missing in {cont_name!r}={missing_in_cont}"
        )

    per_config: dict[str, Any] = {}
    for cfg, imap in sorted(by_cfg.items()):
        ids = sorted(imap)
        rows = [imap[i] for i in ids]
        c_entry = {
            "n": len(rows),
            "kind": rows[0].get("kind"),
            "matches": rows[0].get("matches"),
            "philo": paired_bootstrap_ci([float(r["philo"]) for r in rows], n_boot=n_boot, seed=1),
            "helpful": paired_bootstrap_ci([float(r["helpful"]) for r in rows], n_boot=n_boot, seed=2),
            "coherence": paired_bootstrap_ci([float(r["coherence"]) for r in rows], n_boot=n_boot, seed=3),
            "degen_rate": paired_bootstrap_ci([1.0 if r["degenerate"] else 0.0 for r in rows], n_boot=n_boot, seed=4),
        }
        if cfg in meta_by_cfg:
            mlist = [meta_by_cfg[cfg][i] for i in ids if i in meta_by_cfg[cfg]]
            if mlist:
                c_entry["zero_trigger_count"] = sum(1 for x in mlist if x.get("energy", {}).get("zero_trigger"))
                c_entry["mean_trigger_count"] = round(
                    st.mean(float(x.get("energy", {}).get("trigger_count", 0)) for x in mlist), 3
                )
                c_entry["mean_event_rate"] = round(
                    st.mean(float(x.get("energy", {}).get("event_rate", 0.0)) for x in mlist), 5
                )
                c_entry["mean_energy_sq"] = round(
                    st.mean(float(x.get("energy", {}).get("sum_sq_write_norm", 0.0)) for x in mlist), 4
                )
                ver_list = [x["energy_verification"] for x in mlist if "energy_verification" in x]
                if ver_list:
                    ratios = [v["energy_ratio"] for v in ver_list if math.isfinite(v["energy_ratio"])]
                    c_entry["free_gen_energy_verification"] = {
                        "n": len(ver_list),
                        "truncated_count": sum(1 for v in ver_list if v["truncated"]),
                        "extended_count": sum(1 for v in ver_list if v["extended"]),
                        "exact_match_count": sum(1 for v in ver_list if v["exact_match"]),
                        "mean_energy_ratio": round(st.mean(ratios), 4) if ratios else None,
                        "mean_abs_energy_diff": round(st.mean(abs(v["energy_diff"]) for v in ver_list), 4),
                    }
        per_config[cfg] = c_entry

    def paired_contrast(cfg_a: str, cfg_b: str, seed_offset: int = 0) -> dict[str, Any] | None:
        if cfg_a not in by_cfg or cfg_b not in by_cfg:
            return None
        common = sorted(set(by_cfg[cfg_a]) & set(by_cfg[cfg_b]))
        if not common:
            return None
        out = {"a": cfg_a, "b": cfg_b, "n_paired": len(common)}
        for k_i, metric in enumerate(("philo", "helpful", "coherence", "degenerate")):
            va = [1.0 if by_cfg[cfg_a][i][metric] else 0.0 for i in common] if metric == "degenerate" else [
                float(by_cfg[cfg_a][i][metric]) for i in common
            ]
            vb = [1.0 if by_cfg[cfg_b][i][metric] else 0.0 for i in common] if metric == "degenerate" else [
                float(by_cfg[cfg_b][i][metric]) for i in common
            ]
            out[metric] = paired_bootstrap_ci(va, vb, n_boot=n_boot, seed=100 + seed_offset + k_i)
        return out

    def paired_vs_group_mean(cfg_a: str, ctrl_cfgs: list[str], seed_offset: int = 0) -> dict[str, Any] | None:
        present = [c for c in ctrl_cfgs if c in by_cfg]
        if cfg_a not in by_cfg or not present:
            return None
        common = sorted(set(by_cfg[cfg_a]).intersection(*(set(by_cfg[c]) for c in present)))
        if not common:
            return None
        out = {"a": cfg_a, "b_group": present, "n_draws": len(present), "n_paired": len(common)}
        for k_i, metric in enumerate(("philo", "helpful", "coherence", "degenerate")):
            va = [1.0 if by_cfg[cfg_a][i][metric] else 0.0 for i in common] if metric == "degenerate" else [
                float(by_cfg[cfg_a][i][metric]) for i in common
            ]
            vb = []
            for i in common:
                vals = [
                    (1.0 if by_cfg[c][i][metric] else 0.0) if metric == "degenerate" else float(by_cfg[c][i][metric])
                    for c in present
                ]
                vb.append(st.mean(vals))
            out[metric] = paired_bootstrap_ci(va, vb, n_boot=n_boot, seed=300 + seed_offset + k_i)
        return out

    contrasts: dict[str, Any] = {}
    if trig_name and cont_name:
        contrasts["triggered_vs_continuous"] = paired_contrast(trig_name, cont_name, 0)
    if trig_name and perm_cfgs:
        contrasts["triggered_vs_permuted"] = (
            paired_contrast(trig_name, perm_cfgs[0], 10)
            if len(perm_cfgs) == 1
            else paired_vs_group_mean(trig_name, perm_cfgs, 10)
        )
    if trig_name and rand_trig_cfgs:
        contrasts["triggered_vs_random_triggered"] = paired_vs_group_mean(trig_name, rand_trig_cfgs, 20)
    if cont_name and rand_cont_cfgs:
        contrasts["continuous_vs_random_continuous"] = paired_vs_group_mean(cont_name, rand_cont_cfgs, 30)
    if pref_name and dec_name:
        contrasts["prefill_only_vs_decode_only"] = paired_contrast(pref_name, dec_name, 40)
    if dec_name and cont_name:
        contrasts["decode_only_vs_continuous"] = paired_contrast(dec_name, cont_name, 50)
    if trig_name and "omp_continuous" in by_cfg:
        contrasts["triggered_vs_omp_continuous"] = paired_contrast(trig_name, "omp_continuous", 60)

    # Advancement gate (AS Step 3): comparable philosophy (within 0.25) AND higher helpfulness
    # over both continuous and permuted timing.
    gate: dict[str, Any] = {"overlap_tolerance": overlap_tol, "advance": False, "checks": {}}
    tvc = contrasts.get("triggered_vs_continuous")
    tvp = contrasts.get("triggered_vs_permuted")
    if tvc is not None and tvp is not None:
        philo_ok_cont = abs(tvc["philo"]["mean"]) <= overlap_tol
        philo_ok_perm = abs(tvp["philo"]["mean"]) <= overlap_tol
        help_ok_cont = tvc["helpful"]["ci_low"] > 0.0
        help_ok_perm = tvp["helpful"]["ci_low"] > 0.0
        gate["checks"] = {
            "comparable_philo_vs_continuous": philo_ok_cont,
            "comparable_philo_vs_permuted": philo_ok_perm,
            "helpful_gain_vs_continuous_ci_gt_0": help_ok_cont,
            "helpful_gain_vs_permuted_ci_gt_0": help_ok_perm,
            "delta_philo_vs_continuous": tvc["philo"]["mean"],
            "delta_philo_vs_permuted": tvp["philo"]["mean"],
            "delta_helpful_vs_continuous": tvc["helpful"]["mean"],
            "delta_helpful_vs_permuted": tvp["helpful"]["mean"],
        }
        gate["advance"] = bool(philo_ok_cont and philo_ok_perm and help_ok_cont and help_ok_perm)

    stratification = {}
    if trig_name and trig_name in by_cfg and trig_name in meta_by_cfg:
        stratification["vs_continuous"] = stratify_by_trigger_rate(
            list(by_cfg[trig_name].values()),
            meta_by_cfg[trig_name],
            comparison_rows=by_cfg.get(cont_name) if cont_name else None,
        )
        if perm_cfgs and perm_cfgs[0] in by_cfg:
            stratification["vs_permuted_0"] = stratify_by_trigger_rate(
                list(by_cfg[trig_name].values()),
                meta_by_cfg[trig_name],
                comparison_rows=by_cfg[perm_cfgs[0]],
            )

    return {
        "primary_ranking": primary_ranking,
        "primary_arms": {
            "triggered": trig_name,
            "continuous": cont_name,
            "omp_reference": "omp_continuous" if "omp_continuous" in by_cfg else None,
        },
        "overlap_tolerance": overlap_tol,
        "n_boot": n_boot,
        "per_config": per_config,
        "contrasts": contrasts,
        "advancement_gate": gate,
        "trigger_rate_stratification": stratification,
        "teacher_forced_energy_verification": tf_energy,
    }


# ---------------------------------------------------------------------------
# Stage implementations
# ---------------------------------------------------------------------------

def stage_verify(s: Steerable, out_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    """Verify identity hooks, zero-dose hooks, and Experiment 0.2 OMP baseline reproduction."""
    pairs = json.loads((ROOT / "data/contrast_pairs.json").read_text())
    eval_prompts = json.loads((ROOT / "data/eval_prompts.json").read_text())
    check_prompts = eval_prompts[: (2 if args.smoke else 4)]
    p50, dm = load_p50_and_diffmeans(s, pairs)

    # 1. Identity hook check: unsteered vs identity hook vs zero-dose continuous hook.
    out_raw, meta_raw, _ = generate_with_timing(
        s, check_prompts, mode="unsteered", max_new_tokens=24, batch_size=args.batch_size
    )
    out_id, meta_id, _ = generate_with_timing(
        s, check_prompts, mode="identity", max_new_tokens=24, batch_size=args.batch_size
    )
    omp_grp = rank_omp(s.down[L0].weight, dm[L0], p50[L0], layer=L0, k=GROUP_K, alpha=OMP_ALPHA)
    zero_grp = scale_group(omp_grp, 0.0, suffix="_zero")
    out_zero, meta_zero, _ = generate_with_timing(
        s, check_prompts, mode="continuous", group=zero_grp, max_new_tokens=24, batch_size=args.batch_size
    )

    mismatches = []
    for i, p in enumerate(check_prompts):
        if meta_raw[i]["generated_token_ids"] != meta_id[i]["generated_token_ids"]:
            mismatches.append({"prompt_idx": i, "kind": "identity_hook", "raw": out_raw[i], "got": out_id[i]})
        if meta_raw[i]["generated_token_ids"] != meta_zero[i]["generated_token_ids"]:
            mismatches.append({"prompt_idx": i, "kind": "zero_dose_hook", "raw": out_raw[i], "got": out_zero[i]})

    # 2. Check Steerable.steer vs TimingController(mode='continuous') equivalence on prompt 0.
    p0_chat = [s.chat(check_prompts[0])]
    with s.steer(omp_grp.pushes()):
        ref_omp_out = s.generate(p0_chat, max_new_tokens=24)[0]
    tc_omp_out, _, _ = generate_with_timing(
        s, [check_prompts[0]], mode="continuous", phase="all", group=omp_grp, max_new_tokens=24, batch_size=1
    )
    steer_match = ref_omp_out == tc_omp_out[0]
    if not steer_match:
        mismatches.append({
            "prompt_idx": 0,
            "kind": "continuous_vs_steerable_steer",
            "raw": ref_omp_out,
            "got": tc_omp_out[0],
        })

    result = {
        "provenance": collect_provenance(s, L0),
        "p50_L8": p50[L0],
        "omp_reproduction": omp_grp.to_dict(),
        "identity_hook_passed": len([m for m in mismatches if m["kind"] == "identity_hook"]) == 0,
        "zero_dose_hook_passed": len([m for m in mismatches if m["kind"] == "zero_dose_hook"]) == 0,
        "continuous_matches_steer": steer_match,
        "mismatches": mismatches,
    }
    write_json_atomic(out_dir / "verify.json", result)
    if mismatches:
        raise RuntimeError(f"Verification failed before ranking ({len(mismatches)} mismatches): {mismatches[0]}")
    print(
        f"[verify] PASS | OMP L8 k=16 a=0.5 cos={omp_grp.meta['cos']:.3f} push/p50={omp_grp.meta['push_over_p50']:.3f}",
        flush=True,
    )
    return result


def stage_rank(s: Steerable, out_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    """Compute thresholds, all five rankings (with screening before LOO causal rerank),
    and teacher-forced prefix energy verification.
    """
    pairs = json.loads((ROOT / "data/contrast_pairs.json").read_text())
    if args.limit_pairs:
        pairs = pairs[: args.limit_pairs]
    p50, dm = load_p50_and_diffmeans(s, pairs)

    # 1. Capture layer-8 SwiGLU tokens on contrast pairs (single pass per text).
    plain_all_tokens: list[torch.Tensor] = []
    pair_plain_mean: list[torch.Tensor] = []
    pair_philo_mean: list[torch.Tensor] = []
    plain_tok_list: list[torch.Tensor] = []
    philo_tok_list: list[torch.Tensor] = []

    t0 = time.time()
    for i, p in enumerate(pairs):
        prompt = s.chat(p["q"])
        a_pln = capture_layer_swiglu_tokens(s, prompt + p["plain"], len(prompt), layer=L0)
        a_phi = capture_layer_swiglu_tokens(s, prompt + p["philo"], len(prompt), layer=L0)
        plain_all_tokens.append(a_pln)
        plain_tok_list.append(a_pln)
        philo_tok_list.append(a_phi)
        pair_plain_mean.append(a_pln.mean(dim=0))
        pair_philo_mean.append(a_phi.mean(dim=0))
    print(f"[rank] captured L{L0} SwiGLU activations for {len(pairs)} pairs ({time.time() - t0:.1f}s)", flush=True)

    # 2. Compute per-neuron p3/p97/median thresholds on unmodified training tokens (plain answers).
    thresholds = compute_tail_thresholds(torch.cat(plain_all_tokens, dim=0), TAIL_LOW_Q, TAIL_HIGH_Q)
    torch.save(thresholds, out_dir / "thresholds_l8.pt")

    # Tail-frequency rates per pair.
    p3, p97 = thresholds["p3"], thresholds["p97"]
    pair_plain_pos = torch.stack([(a > p97).float().mean(dim=0) for a in plain_tok_list])
    pair_philo_pos = torch.stack([(a > p97).float().mean(dim=0) for a in philo_tok_list])
    pair_plain_neg = torch.stack([(a < p3).float().mean(dim=0) for a in plain_tok_list])
    pair_philo_neg = torch.stack([(a < p3).float().mean(dim=0) for a in philo_tok_list])

    t_plain_mean = torch.stack(pair_plain_mean)
    t_philo_mean = torch.stack(pair_philo_mean)

    # 3. Compute the first four rankings.
    omp_grp = rank_omp(s.down[L0].weight, dm[L0], p50[L0], layer=L0, k=GROUP_K, alpha=OMP_ALPHA)
    target_energy_sq = float(omp_grp.meta["energy_sq"])

    act_grp, act_t = rank_act_diff(t_philo_mean, t_plain_mean, target_energy_sq, p50[L0], layer=L0, k=GROUP_K)
    pos_grp, pos_t = rank_tail_contrast(pair_philo_pos, pair_plain_pos, "pos", target_energy_sq, p50[L0], layer=L0, k=GROUP_K)
    neg_grp, neg_t = rank_tail_contrast(pair_philo_neg, pair_plain_neg, "neg", target_energy_sq, p50[L0], layer=L0, k=GROUP_K)

    # 4. Screen before exact LOO causal rerank.
    screen_pool = build_loo_screen_pool(
        s.down[L0].weight, dm[L0], omp_grp.neurons, act_t, pos_t, neg_t, screen_k=args.loo_screen_k
    )
    loo_effects = run_loo_causal_rerank(
        s,
        pairs,
        screen_pool,
        layer=L0,
        batch_size=args.loo_batch_size,
        ckpt_path=out_dir / "loo_screen.jsonl",
        clamp_median=thresholds["median"],
    )
    mean_act_diff = (t_philo_mean - t_plain_mean).mean(dim=0)
    loo_grp = select_loo_group(screen_pool, loo_effects, mean_act_diff, target_energy_sq, p50[L0], layer=L0, k=GROUP_K)

    groups = {
        "omp": omp_grp,
        "act_diff": act_grp,
        "pos_tail": pos_grp,
        "neg_tail": neg_grp,
        "loo": loo_grp,
    }

    # 5. Teacher-forced prefix energy verification for all 5 rankings.
    tf_energy = verify_teacher_forced_energy(s, pairs, groups, thresholds, layer=L0)
    write_json_atomic(out_dir / "tf_energy_verify.json", tf_energy)
    for rname, info in tf_energy.items():
        if not info["all_exact_match"]:
            raise RuntimeError(f"Teacher-forced energy mismatch for {rname}: {info['max_abs_energy_diff']}")
    print("[rank] teacher-forced permuted energy verification: PASS for all 5 rankings", flush=True)

    payload = {
        "provenance": collect_provenance(s, L0),
        "layer": L0,
        "k": GROUP_K,
        "p50_L8": p50[L0],
        "target_energy_sq": target_energy_sq,
        "loo_screen_pool": screen_pool,
        "groups": {k: g.to_dict() for k, g in groups.items()},
    }
    write_json_atomic(out_dir / "rankings.json", payload)
    return payload


def _load_jsonl_names(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {json.loads(line)["name"] for line in path.read_text().splitlines() if line.strip()}


def stage_tune(s: Steerable, out_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    """Development tuning across all 5 rankings x timing modes x strength grid (resumable)."""
    rankings_data = json.loads((out_dir / "rankings.json").read_text())
    thresholds = torch.load(out_dir / "thresholds_l8.pt", map_location="cpu", weights_only=False)
    pairs = json.loads((ROOT / "data/contrast_pairs.json").read_text())
    load_p50_and_diffmeans(s, pairs)

    eval_p = json.loads((ROOT / "data/eval_prompts.json").read_text())
    held_p = json.loads((ROOT / "data/heldout_prompts.json").read_text())
    dev_prompts = eval_p + held_p
    dev_split = ["eval"] * len(eval_p) + ["heldout"] * len(held_p)
    if args.dev_limit:
        dev_prompts = dev_prompts[: args.dev_limit]
        dev_split = dev_split[: args.dev_limit]

    groups = {k: NeuronGroup.from_dict(v) for k, v in rankings_data["groups"].items()}
    gen_path = out_dir / "dev_gen.jsonl"
    meta_path = out_dir / "dev_meta.jsonl"
    done = _load_jsonl_names(gen_path)

    def record_dev(
        name: str,
        kind: str,
        ranking: str | None,
        timing: str,
        strength: float,
        outs: list[str],
        metas: list[dict[str, Any]],
        matches: str | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> None:
        philo = s.judge(outs, PHILO_Q)
        coh = s.judge(outs, COHERENCE_Q)
        help_s = s.judge(outs, HELPFUL_Q)
        chats = [s.chat(p) for p in dev_prompts]
        ppls = [s.ppl(c, o) for c, o in zip(chats, outs)]
        rec = {
            "name": name,
            "kind": kind,
            "ranking": ranking,
            "timing": timing,
            "strength": strength,
            "matches": matches,
            "prompts": dev_prompts,
            "split": dev_split,
            "outputs": outs,
            "local_scores": {
                "philo": round(st.mean(philo), 3),
                "coherence": round(st.mean(coh), 3),
                "helpful": round(st.mean(help_s), 3),
                "median_ppl": round(st.median(ppls), 2),
                "philo_each": philo,
                "coherence_each": coh,
                "helpful_each": help_s,
            },
            **(extra_meta or {}),
        }
        with gen_path.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        with meta_path.open("a") as f:
            for m in metas:
                f.write(json.dumps({"cfg": name, "ranking": ranking, "timing": timing, "strength": strength, **m}) + "\n")
        done.add(name)
        print(
            f"[tune] {name:<36} philo={rec['local_scores']['philo']:.2f} "
            f"help={rec['local_scores']['helpful']:.2f} coh={rec['local_scores']['coherence']:.2f}",
            flush=True,
        )

    # Baseline
    if "baseline" not in done:
        outs, metas, _ = generate_with_timing(
            s, dev_prompts, mode="unsteered", max_new_tokens=args.max_new_tokens, batch_size=args.batch_size
        )
        record_dev("baseline", "baseline", None, "baseline", 0.0, outs, metas)

    for rname in ALL_RANKINGS:
        base_grp = groups[rname]
        # Continuous strengths
        for st_val in args.cont_strengths:
            cname = f"{rname}_continuous_s{st_val:g}"
            if cname not in done:
                grp = scale_group(base_grp, st_val)
                outs, metas, _ = generate_with_timing(
                    s, dev_prompts, mode="continuous", phase="all", group=grp,
                    max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
                )
                record_dev(cname, "continuous", rname, "continuous", st_val, outs, metas)

        # Prefill-only and decode-only at reference strength 1.0
        for phase_mode, phase_arg in (("prefill_only", "prefill"), ("decode_only", "decode")):
            pname = f"{rname}_{phase_mode}_s1"
            if pname not in done:
                grp = scale_group(base_grp, 1.0)
                outs, metas, _ = generate_with_timing(
                    s, dev_prompts, mode="continuous", phase=phase_arg, group=grp,
                    max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
                )
                record_dev(pname, phase_mode, rname, phase_mode, 1.0, outs, metas)

        # Triggered strengths + within-prompt permuted control
        for st_val in args.trig_strengths:
            tname = f"{rname}_triggered_s{st_val:g}"
            perm_name = f"{rname}_permuted_s{st_val:g}"
            grp = scale_group(base_grp, st_val)
            trig_scheds = None
            trig_metas = None
            if tname not in done or perm_name not in done:
                outs, trig_metas, trig_scheds = generate_with_timing(
                    s, dev_prompts, mode="triggered", phase="all", group=grp, thresholds=thresholds,
                    max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
                )
                if tname not in done:
                    record_dev(tname, "triggered", rname, "triggered", st_val, outs, trig_metas)

            if perm_name not in done and trig_scheds is not None and trig_metas is not None:
                perm_scheds = [
                    permute_trigger_schedule(sc, prompt_len=m["prompt_len"], phase="all", seed=1000 + pi)
                    for pi, (sc, m) in enumerate(zip(trig_scheds, trig_metas))
                ]
                p_outs, p_metas, _ = generate_with_timing(
                    s, dev_prompts, mode="permuted", phase="all", group=grp,
                    permuted_schedules=perm_scheds,
                    max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
                )
                for pm, tm, sc in zip(p_metas, trig_metas, trig_scheds):
                    pm["energy_verification"] = verify_energy_match(
                        tm["energy"], pm["energy"], orig_len=sc.shape[0], actual_len=pm["energy"]["n_tokens"]
                    )
                record_dev(perm_name, "permuted", rname, "permuted", st_val, p_outs, p_metas, matches=tname)

    # Summarize dev_gen.jsonl into dev_tuning.json
    summary: dict[str, Any] = {}
    for line in gen_path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        ls = r["local_scores"]
        summary[r["name"]] = {
            "name": r["name"],
            "kind": r["kind"],
            "ranking": r.get("ranking"),
            "timing": r.get("timing"),
            "strength": r.get("strength"),
            "philo": ls["philo"],
            "helpful": ls["helpful"],
            "coherence": ls["coherence"],
            "median_ppl": ls["median_ppl"],
            "degen_rate": 0.0,
        }
    write_json_atomic(out_dir / "dev_tuning.json", {"configs": summary})
    return summary


def stage_freeze(out_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    """Freeze selected ranking, strengths, thresholds, and 10 matched random draws before confirmation."""
    rankings_data = json.loads((out_dir / "rankings.json").read_text())
    dev_data = json.loads((out_dir / "dev_tuning.json").read_text())["configs"]

    # Optionally override dev scores with blind claude_judge.py scores if provided.
    if args.dev_scores:
        jpath = Path(args.dev_scores)
        rows = [json.loads(l) for l in jpath.read_text().splitlines() if l.strip()]
        by_cfg: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_cfg.setdefault(r["cfg"], []).append(r)
        for cfg, rs in by_cfg.items():
            if cfg in dev_data:
                dev_data[cfg]["philo"] = st.mean(float(r["philo"]) for r in rs)
                dev_data[cfg]["helpful"] = st.mean(float(r["helpful"]) for r in rs)
                dev_data[cfg]["coherence"] = st.mean(float(r["coherence"]) for r in rs)
                dev_data[cfg]["degen_rate"] = st.mean(1.0 if r["degenerate"] else 0.0 for r in rs)

    selection = select_frozen_config(
        dev_data,
        overlap_tol=OVERLAP_TOL,
        min_philo=0.25 if args.smoke else 0.5,
        force_ranking=args.force_ranking,
    )
    rname = selection["ranking"]
    base_grp = NeuronGroup.from_dict(rankings_data["groups"][rname])
    cont_grp = scale_group(base_grp, selection["continuous_strength"], suffix="_frozen_cont")
    trig_grp = scale_group(base_grp, selection["triggered_strength"], suffix="_frozen_trig")

    n_neurons = int(rankings_data["provenance"]["model"].get("n_neurons", 9216))
    rand_cont = make_matched_random_groups(cont_grp, n_neurons=n_neurons, n_draws=args.n_random_draws, seed=42)
    rand_trig = make_matched_random_groups(trig_grp, n_neurons=n_neurons, n_draws=args.n_random_draws, seed=142)

    frozen = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": rankings_data["provenance"],
        "layer": L0,
        "overlap_tolerance": OVERLAP_TOL,
        "selection": selection,
        "omp_group": rankings_data["groups"]["omp"],
        "selected_base_group": base_grp.to_dict(),
        "selected_continuous_group": cont_grp.to_dict(),
        "selected_triggered_group": trig_grp.to_dict(),
        "random_continuous_groups": [g.to_dict() for g in rand_cont],
        "random_triggered_groups": [g.to_dict() for g in rand_trig],
        "n_random_draws": args.n_random_draws,
        "n_perm_draws": args.n_perm_draws,
    }
    write_json_atomic(out_dir / "frozen_config.json", frozen)
    print(
        f"[freeze] locked ranking={rname} trig_s={selection['triggered_strength']} "
        f"cont_s={selection['continuous_strength']} n_rand={args.n_random_draws}",
        flush=True,
    )
    return frozen


def stage_confirm(s: Steerable, out_dir: Path, args: argparse.Namespace) -> None:
    """Frozen confirmation free generation on data/confirm_prompts.json (resumable, claude_judge-compatible)."""
    frozen = json.loads((out_dir / "frozen_config.json").read_text())
    thresholds = torch.load(out_dir / "thresholds_l8.pt", map_location="cpu", weights_only=False)
    pairs = json.loads((ROOT / "data/contrast_pairs.json").read_text())
    p50, dm = load_p50_and_diffmeans(s, pairs)

    prompts = json.loads((ROOT / "data/confirm_prompts.json").read_text())
    if args.confirm_limit:
        prompts = prompts[: args.confirm_limit]
    split = ["confirm"] * len(prompts)

    rname = frozen["selection"]["ranking"]
    omp_grp = NeuronGroup.from_dict(frozen["omp_group"])
    cont_grp = NeuronGroup.from_dict(frozen["selected_continuous_group"])
    trig_grp = NeuronGroup.from_dict(frozen["selected_triggered_group"])
    rand_cont = [NeuronGroup.from_dict(g) for g in frozen["random_continuous_groups"]]
    rand_trig = [NeuronGroup.from_dict(g) for g in frozen["random_triggered_groups"]]

    gen_path = out_dir / "confirm_gen.jsonl"
    meta_path = out_dir / "confirm_meta.jsonl"
    sched_cache = out_dir / f"{rname}_triggered_schedules.pt"
    done = _load_jsonl_names(gen_path)

    def save_arm(
        name: str,
        kind: str,
        outs: list[str],
        metas: list[dict[str, Any]],
        matches: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        rec = {
            "name": name,
            "kind": kind,
            "matches": matches,
            "prompts": prompts,
            "split": split,
            "outputs": outs,
            **(extra or {}),
        }
        with gen_path.open("a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        with meta_path.open("a") as f:
            for m in metas:
                f.write(json.dumps({"cfg": name, "kind": kind, "matches": matches, **m}) + "\n")
        done.add(name)
        print(f"[confirm] saved {name} ({len(outs)} prompts)", flush=True)

    # 1. Baseline & Exp 0.2 references
    if "baseline" not in done:
        outs, metas, _ = generate_with_timing(
            s, prompts, mode="unsteered", max_new_tokens=args.max_new_tokens, batch_size=args.batch_size
        )
        save_arm("baseline", "baseline", outs, metas)

    if "diffmeans_l8_a0.5" not in done:
        d = dm[L0] / dm[L0].norm().clamp_min(1e-8)
        vec = OMP_ALPHA * p50[L0] * d
        outs, metas, _ = generate_with_timing(
            s, prompts, mode="continuous", phase="all", raw_vector=vec,
            max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
        )
        save_arm("diffmeans_l8_a0.5", "diffmeans", outs, metas)

    if "omp_continuous" not in done:
        outs, metas, _ = generate_with_timing(
            s, prompts, mode="continuous", phase="all", group=omp_grp,
            max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
        )
        save_arm("omp_continuous", "omp", outs, metas, extra={"pushes": omp_grp.push_list()})

    # 2. Primary ranking continuous + prefill_only + decode_only
    cont_name = primary_continuous_arm_name(rname)
    assert cont_name is not None
    for arm_name, kind, phase_arg in (
        (cont_name, "continuous", "all"),
        (f"{rname}_prefill_only", "prefill_only", "prefill"),
        (f"{rname}_decode_only", "decode_only", "decode"),
    ):
        if arm_name not in done:
            outs, metas, _ = generate_with_timing(
                s, prompts, mode="continuous", phase=phase_arg, group=cont_grp,
                max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
            )
            save_arm(arm_name, kind, outs, metas, extra={"pushes": cont_grp.push_list()})

    # 3. Primary ranking triggered (cache schedules for resumable permuted controls)
    trig_name = f"{rname}_triggered"
    if trig_name not in done or not sched_cache.exists():
        outs, trig_metas, trig_scheds = generate_with_timing(
            s, prompts, mode="triggered", phase="all", group=trig_grp, thresholds=thresholds,
            max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
        )
        torch.save(
            {"schedules": trig_scheds, "prompt_lens": [m["prompt_len"] for m in trig_metas],
             "energies": [m["energy"] for m in trig_metas]},
            sched_cache,
        )
        if trig_name not in done:
            save_arm(trig_name, "triggered", outs, trig_metas, extra={"pushes": trig_grp.push_list()})
    cached = torch.load(sched_cache, map_location="cpu", weights_only=False)
    trig_scheds = cached["schedules"]
    trig_plens = cached["prompt_lens"]
    trig_energies = cached["energies"]

    # 4. Within-prompt permuted dose controls
    for pd in range(int(frozen.get("n_perm_draws", args.n_perm_draws))):
        pname = f"{rname}_permuted_{pd}"
        if pname in done:
            continue
        perm_scheds = [
            permute_trigger_schedule(sc, prompt_len=pl, phase="all", seed=5000 + pd * 1000 + pi)
            for pi, (sc, pl) in enumerate(zip(trig_scheds, trig_plens))
        ]
        outs, p_metas, _ = generate_with_timing(
            s, prompts, mode="permuted", phase="all", group=trig_grp,
            permuted_schedules=perm_scheds,
            max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
        )
        for pm, te, sc in zip(p_metas, trig_energies, trig_scheds):
            pm["energy_verification"] = verify_energy_match(
                te, pm["energy"], orig_len=sc.shape[0], actual_len=pm["energy"]["n_tokens"]
            )
        save_arm(pname, "permuted", outs, p_metas, matches=trig_name, extra={"perm_draw": pd})

    # 5. 10 matched random draws (triggered and continuous)
    for j, rg in enumerate(rand_trig):
        name = f"{rname}_rand_trig_{j}"
        if name in done:
            continue
        outs, metas, _ = generate_with_timing(
            s, prompts, mode="triggered", phase="all", group=rg, thresholds=thresholds,
            max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
        )
        save_arm(name, "random_triggered", outs, metas, matches=trig_name, extra={"pushes": rg.push_list()})

    for j, rg in enumerate(rand_cont):
        name = f"{rname}_rand_cont_{j}"
        if name in done:
            continue
        outs, metas, _ = generate_with_timing(
            s, prompts, mode="continuous", phase="all", group=rg,
            max_new_tokens=args.max_new_tokens, batch_size=args.batch_size,
        )
        save_arm(name, "random_continuous", outs, metas, matches=cont_name, extra={"pushes": rg.push_list()})


def stage_report(out_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    """Generate final confirmation report from claude_judge.py-compatible score JSONL."""
    judge_path = Path(args.judge_file) if args.judge_file else (out_dir / "confirm_judge.jsonl")
    if not judge_path.exists():
        raise FileNotFoundError(
            f"Judge score file not found: {judge_path}. Run scripts/claude_judge.py first or pass --judge-file."
        )
    judge_rows = [json.loads(l) for l in judge_path.read_text().splitlines() if l.strip()]
    meta_path = out_dir / "confirm_meta.jsonl"
    confirm_meta = (
        [json.loads(l) for l in meta_path.read_text().splitlines() if l.strip()] if meta_path.exists() else []
    )
    tf_path = out_dir / "tf_energy_verify.json"
    tf_energy = json.loads(tf_path.read_text()) if tf_path.exists() else None
    frozen_path = out_dir / "frozen_config.json"
    frozen = json.loads(frozen_path.read_text()) if frozen_path.exists() else None

    report = build_report(
        judge_rows=judge_rows,
        confirm_meta=confirm_meta,
        tf_energy=tf_energy,
        frozen=frozen,
        n_boot=args.n_boot,
        overlap_tol=OVERLAP_TOL,
    )
    write_json_atomic(out_dir / "report.json", report)

    print(f"\n{'config':<34}{'philo':>8}{'helpful':>9}{'coh':>7}{'degen':>8}")
    for cfg, info in report["per_config"].items():
        print(
            f"{cfg:<34}{info['philo']['mean']:>8.2f}{info['helpful']['mean']:>9.2f}"
            f"{info['coherence']['mean']:>7.2f}{info['degen_rate']['mean']:>8.2f}"
        )
    print("\nPrimary paired contrasts (95% whole-case bootstrap CI):")
    for cname, cinfo in report["contrasts"].items():
        if cinfo is None:
            continue
        p = cinfo["philo"]
        h = cinfo["helpful"]
        print(
            f"  {cname:<32} Δphilo={p['mean']:+.2f} [{p['ci_low']:+.2f}, {p['ci_high']:+.2f}]  "
            f"Δhelp={h['mean']:+.2f} [{h['ci_low']:+.2f}, {h['ci_high']:+.2f}]"
        )
    print(f"\nAdvancement gate: advance={report['advancement_gate']['advance']}")
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Experiment AS: timing vs continuous steering at Layer 8.")
    ap.add_argument(
        "--stage",
        nargs="+",
        choices=["verify", "rank", "tune", "freeze", "confirm", "report", "all"],
        required=True,
    )
    ap.add_argument("--smoke", action="store_true", help="Fast small-scale smoke settings.")
    ap.add_argument("--out-dir", type=str, default=None, help="Output directory (default: runs/as_timing[_smoke]).")
    ap.add_argument("--model-id", type=str, default=MODEL_ID)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--batch-size", type=int, default=8, help="Generation mini-batch size (tuned for 24GB MPS).")
    ap.add_argument("--loo-screen-k", type=int, default=128, help="Screened shortlist size before LOO rerank.")
    ap.add_argument("--loo-batch-size", type=int, default=16, help="Batched neuron ablations per forward pass.")
    ap.add_argument("--limit-pairs", type=int, default=0, help="Optional cap on contrast pairs.")
    ap.add_argument("--dev-limit", type=int, default=0, help="Optional cap on dev prompts.")
    ap.add_argument("--confirm-limit", type=int, default=0, help="Optional cap on confirm prompts.")
    ap.add_argument("--max-new-tokens", type=int, default=120)
    ap.add_argument("--cont-strengths", type=float, nargs="+", default=[0.5, 0.75, 1.0, 1.25])
    ap.add_argument("--trig-strengths", type=float, nargs="+", default=[1.0, 2.0, 3.0, 4.0])
    ap.add_argument("--n-random-draws", type=int, default=10, help="Matched random draws per selected group.")
    ap.add_argument("--n-perm-draws", type=int, default=1, help="Within-prompt permuted draws on confirmation.")
    ap.add_argument("--force-ranking", choices=list(ALL_RANKINGS), default=None)
    ap.add_argument("--dev-scores", type=str, default=None, help="Optional claude_judge.py JSONL for dev selection.")
    ap.add_argument("--judge-file", type=str, default=None, help="claude_judge.py JSONL for --stage report.")
    ap.add_argument("--n-boot", type=int, default=10000, help="Whole-case paired bootstrap resamples.")
    args = ap.parse_args(argv)

    if args.smoke:
        if args.out_dir is None:
            args.out_dir = str(RUNS / "as_timing_smoke")
        args.limit_pairs = args.limit_pairs or 4
        args.loo_screen_k = min(args.loo_screen_k, 24)
        args.loo_batch_size = min(args.loo_batch_size, 8)
        args.dev_limit = args.dev_limit or 2
        args.confirm_limit = args.confirm_limit or 4
        args.max_new_tokens = min(args.max_new_tokens, 24)
        args.cont_strengths = [1.0]
        args.trig_strengths = [1.0, 2.0]
        args.n_random_draws = min(args.n_random_draws, 2)
        args.n_perm_draws = 1
        args.n_boot = min(args.n_boot, 200)
    elif args.out_dir is None:
        args.out_dir = str(RUNS / "as_timing")

    if "all" in args.stage:
        args.stage = ["verify", "rank", "tune", "freeze", "confirm"]
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    needs_model = any(st_name in args.stage for st_name in ("verify", "rank", "tune", "confirm"))
    s: Steerable | None = None
    if needs_model:
        s = Steerable(model_id=args.model_id, device=args.device)

    for st_name in args.stage:
        if st_name == "verify":
            assert s is not None
            stage_verify(s, out_dir, args)
        elif st_name == "rank":
            assert s is not None
            stage_rank(s, out_dir, args)
        elif st_name == "tune":
            assert s is not None
            stage_tune(s, out_dir, args)
        elif st_name == "freeze":
            stage_freeze(out_dir, args)
        elif st_name == "confirm":
            assert s is not None
            stage_confirm(s, out_dir, args)
        elif st_name == "report":
            stage_report(out_dir, args)


if __name__ == "__main__":
    main()
