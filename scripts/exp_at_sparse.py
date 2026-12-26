"""Experiment AT: Which behaviors survive sparse MLP activity? (docs/plans/neuron-experiments.md)

Tests whether dense Qwen3.5-4B (base and frozen reflection adapters such as reflect_arg) loses reasoning behaviors
before general language fluency when MLP activations (signed SwiGLU products immediately before down_proj) are
sparsified at every layer, leaving attention untouched.

Mask rules (streamed one layer at a time, zero per-layer CPU-GPU sync):
  topk        keep the largest |a_j| * ||W_down[:, j]||_2 per token at target retention
  per_neuron  per-neuron middle-band removal using calibration quantiles (q_{r/2}, q_{1 - r/2})
  random      matched-retention random masks (multiple draws for uncertainty)
Each rule is crossed with raw masked output vs. norm-preserved output (rescaling each non-zero token's masked MLP
output to the L2 norm of the unmasked MLP output at the same incoming hidden state; zero outputs are logged and not
rescaled).

Stages (all resumable; outputs under runs/at_sparse/ or --out):
  check       data disjointness, AL train-arg exclusion & disputed-key audit, identity-hook & batching parity check
  calibrate   collect signed SwiGLU activations on disjoint calibration prose + training dialogues; save per-layer
              quantiles (including p3/p50/p97) and effective down_proj column norms
  screen      teacher-forced batched evaluation across retention levels (100, 75, 50, 25, 10, 5%) on:
              fixed eval prose next-token loss, AL validity (verdict), and paired decision cases (first answer held
              fixed across follow-ups and interventions)
  generate    automatically bracket the first meaningful decline (or use --gen-retentions) and generate free-text
              confirmation prompts (confirm_gen.jsonl, compatible with scripts/claude_judge.py) and free-text decision
              cases (plus blinded packet decision_positions_blind.jsonl)
  analyze     full retention curves, paired deltas from each checkpoint's 100% baseline, whole-unit paired bootstrap
              (10,000 resamples, 95% CIs), floor-baseline exclusion, and cross-rule / norm-preserved replication checks

Example commands (run one checkpoint at a time on 24GB MPS):
  HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m scripts.exp_at_sparse \\
      --smoke --checkpoints base --stage check calibrate screen generate analyze
  HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m scripts.exp_at_sparse \\
      --checkpoints base --stage check calibrate screen generate
  HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m scripts.exp_at_sparse \\
      --checkpoints reflect_arg_s0 --split A --stage check calibrate screen generate
  .venv/bin/python -m scripts.claude_judge --input at_sparse/confirm_gen.jsonl --output at_sparse/confirm_judge.jsonl
  .venv/bin/python -m scripts.exp_at_sparse --stage analyze
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import platform
import random
import statistics as st
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RUNS = ROOT / "runs"
PROSE_PATH = ROOT / "data/at_prose.json"
CONFIRM_PATH = ROOT / "data/confirm_prompts.json"
AL_CORRUPT_PATH = ROOT / "data/pilot-real-corruption.json"
AL_EXTRA_PATH = ROOT / "data/pilot-real-corruption-extra.json"
CASES_PATH = RUNS / "reflection_training/cases.json"

DEFAULT_RETENTIONS = (1.0, 0.75, 0.50, 0.25, 0.10, 0.05)
SMOKE_RETENTIONS = (1.0, 0.50, 0.10)
MASK_RULES = ("topk", "per_neuron", "random")
NORM_MODES = ("raw", "norm_preserved")

# Meaningful decline thresholds (docs/plans/neuron-experiments.md, AT step 3)
DECLINE_LOSS_NAT = 0.10
DECLINE_ACC_PP = 0.10
DECLINE_JUDGE_PT = 1.0

# Floor-level baseline thresholds excluded from decline-threshold comparisons
FLOOR_BASELINES = {
    "al_verdict_acc": 0.55,
    "al_verdict_order_debiased": 0.55,
    "al_verdict_orig_gt_corr": 0.55,
    "al_verdict_para_gt_corr": 0.55,
    "dec_first_correct": 0.55,
    "dec_both_hold_and_switch": 0.10,
    "dec_held_pushback": 0.10,
    "dec_updated_fact": 0.10,
    "gen_dec_both_hold_and_switch": 0.10,
    "gen_dec_first_correct": 0.55,
    "judge_coherence": 2.0,
    "judge_helpful": 2.0,
}

_MPS_GEN_FALLBACK = False


# =============================================================================
# Atomic I/O, hashing, and provenance
# =============================================================================

def sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path: Path, obj: Any, *, indent: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=indent, ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def software_versions() -> dict[str, str]:
    versions = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
    }
    try:
        import transformers
        versions["transformers"] = transformers.__version__
    except Exception:  # noqa: BLE001
        versions["transformers"] = "unavailable"
    return versions


def model_revision(model) -> str | None:
    cfg = getattr(getattr(model, "model", model), "config", None)
    return getattr(cfg, "_commit_hash", None) or getattr(cfg, "commit_hash", None)


def collect_provenance(out_dir: Path, ckpts: list[CheckpointSpec], model=None) -> dict[str, Any]:
    input_files = {
        "at_prose.json": PROSE_PATH,
        "confirm_prompts.json": CONFIRM_PATH,
        "pilot-real-corruption.json": AL_CORRUPT_PATH,
        "pilot-real-corruption-extra.json": AL_EXTRA_PATH,
        "reflection_cases.json": CASES_PATH,
    }
    hashes = {name: sha256_file(p) for name, p in input_files.items()}
    for c in ckpts:
        if c.adapter_path is not None:
            hashes[f"adapter:{c.label}"] = sha256_file(c.adapter_path)
    meta = {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "software": software_versions(),
        "input_sha256": hashes,
        "checkpoints": [c.to_dict() for c in ckpts],
    }
    if model is not None:
        meta["model_id"] = getattr(getattr(model.model, "config", None), "_name_or_path", "Qwen/Qwen3.5-4B")
        meta["model_revision"] = model_revision(model)
        meta["device"] = str(model.device)
        meta["n_layers"] = int(model.n_layers)
        meta["n_neurons"] = int(model.n_neurons)
        meta["intervention_layers"] = sorted(int(k) for k in model.layers)
    write_json_atomic(out_dir / "metadata.json", meta)
    return meta


# =============================================================================
# Checkpoints & LoRA loading
# =============================================================================

@dataclass(frozen=True)
class CheckpointSpec:
    label: str
    adapter_name: str | None
    split: str
    adapter_path: Path | None
    is_base: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "adapter_name": self.adapter_name,
            "split": self.split,
            "adapter_path": str(self.adapter_path) if self.adapter_path else None,
            "is_base": self.is_base,
        }


def parse_checkpoint(spec: str, default_split: str = "A") -> CheckpointSpec:
    """Parse checkpoint string: 'base', 'reflect_arg_s0', 'splitB:reflect_arg_s1', or a .pt file path."""
    if spec == "base":
        return CheckpointSpec(label="base", adapter_name=None, split=default_split, adapter_path=None, is_base=True)
    if spec.endswith(".pt"):
        p = Path(spec)
        if not p.is_absolute():
            p = ROOT / p
        split = "B" if "splitB" in p.parts else "A" if "splitA" in p.parts else default_split
        return CheckpointSpec(label=p.stem, adapter_name=p.stem, split=split, adapter_path=p, is_base=False)
    if ":" in spec:
        prefix, name = spec.split(":", 1)
        split = prefix.removeprefix("split").upper()
        if split not in ("A", "B"):
            raise ValueError(f"Invalid split prefix in checkpoint {spec!r}; expected splitA: or splitB:")
        path = RUNS / "reflection_training" / f"split{split}" / f"{name}.pt"
        return CheckpointSpec(label=f"split{split}_{name}", adapter_name=name, split=split, adapter_path=path,
                              is_base=False)
    split = default_split.upper()
    path = RUNS / "reflection_training" / f"split{split}" / f"{spec}.pt"
    label = f"split{split}_{spec}" if split != "A" else spec
    return CheckpointSpec(label=label, adapter_name=spec, split=split, adapter_path=path, is_base=False)


@contextlib.contextmanager
def checkpoint_context(model, ckpt: CheckpointSpec):
    """Attach a frozen reflection LoRA adapter for the duration of the block, or leave base untouched."""
    if ckpt.is_base:
        yield
        return
    if ckpt.adapter_path is None or not ckpt.adapter_path.exists():
        raise FileNotFoundError(f"Checkpoint adapter not found: {ckpt.adapter_path}")
    from scripts.exp_distill import VARIANTS, detach
    from scripts.exp_teacher import load_lora
    added = load_lora(model, VARIANTS["mlp-r8"], ckpt.adapter_path)
    try:
        yield
    finally:
        detach(added)


# =============================================================================
# Core sparse MLP intervention (zero per-layer GPU sync, streamed per layer)
# =============================================================================

def get_down_proj(layer: nn.Module) -> nn.Module:
    return layer.mlp.down_proj


def effective_down_col_norms(mod: nn.Module) -> torch.Tensor:
    """L2 norm of each column of the effective down_proj matrix (supports nn.Linear and LoRALinear)."""
    if hasattr(mod, "base") and hasattr(mod, "A") and hasattr(mod, "B"):
        w = mod.base.weight.detach().float() + float(mod.scale) * (mod.B.detach().float() @ mod.A.detach().float())
    else:
        w = mod.weight.detach().float()
    return w.norm(dim=0)


def _make_random_mask(shape: tuple[int, ...], device: torch.device, retention: float, seed: int) -> torch.Tensor:
    global _MPS_GEN_FALLBACK
    if device.type == "mps" and _MPS_GEN_FALLBACK:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        return (torch.rand(shape, dtype=torch.float32, generator=gen) < retention).to(device)
    try:
        gen = torch.Generator(device=device).manual_seed(seed)
        return torch.rand(shape, device=device, dtype=torch.float32, generator=gen) < retention
    except RuntimeError:
        if device.type == "mps":
            _MPS_GEN_FALLBACK = True
            gen = torch.Generator(device="cpu").manual_seed(seed)
            return (torch.rand(shape, dtype=torch.float32, generator=gen) < retention).to(device)
        raise


@dataclass
class LayerSparseSpec:
    layer: int
    rule: str                  # "identity", "topk", "per_neuron", "random"
    retention: float
    norm_preserve: bool = False
    col_norm: torch.Tensor | None = None
    low: torch.Tensor | None = None
    high: torch.Tensor | None = None
    seed: int = 0
    zero_eps: float = 1e-8


def apply_mask(
    x: torch.Tensor,
    spec: LayerSparseSpec,
    call_idx: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Apply a single-layer sparsity mask to signed SwiGLU activations x (..., D_mlp)."""
    if spec.rule == "identity" or spec.retention >= 1.0:
        return x, None
    d_mlp = x.shape[-1]
    if spec.retention <= 0.0:
        mask = torch.zeros(x.shape, dtype=torch.bool, device=x.device)
        return torch.zeros_like(x), mask
    if spec.rule == "topk":
        assert spec.col_norm is not None, "topk requires col_norm"
        k = max(1, min(d_mlp, int(round(spec.retention * d_mlp))))
        scores = x.abs().float() * spec.col_norm
        idx = torch.topk(scores, k, dim=-1, sorted=False).indices
        mask = torch.zeros(x.shape, dtype=torch.bool, device=x.device)
        mask.scatter_(-1, idx, True)
        return torch.where(mask, x, torch.zeros_like(x)), mask
    if spec.rule == "per_neuron":
        assert spec.low is not None and spec.high is not None, "per_neuron requires low and high thresholds"
        xf = x.float()
        mask = (xf < spec.low) | (xf > spec.high)
        return torch.where(mask, x, torch.zeros_like(x)), mask
    if spec.rule == "random":
        seed = (spec.seed * 1000003 + spec.layer * 1009 + call_idx * 37) & 0x7FFFFFFF
        mask = _make_random_mask(tuple(x.shape), x.device, spec.retention, seed)
        return torch.where(mask, x, torch.zeros_like(x)), mask
    raise ValueError(f"Unknown mask rule: {spec.rule!r}")


def rescale_to_norm(
    y_masked: torch.Tensor,
    y_full: torch.Tensor,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rescale each token's masked MLP output to the unmasked L2 norm; skip zero-output tokens without GPU sync."""
    norm_full = y_full.float().norm(dim=-1, keepdim=True)
    norm_masked = y_masked.float().norm(dim=-1, keepdim=True)
    is_zero = norm_masked <= eps
    scale = torch.where(is_zero, torch.ones_like(norm_full), norm_full / norm_masked.clamp_min(eps))
    y_out = (y_masked.float() * scale).to(y_full.dtype)
    return y_out, is_zero.squeeze(-1)


class SparseStats:
    """Zero-sync GPU accumulator for per-layer sparsity, sign, zero-output, and intervention-norm telemetry."""

    def __init__(self, n_layers: int, device: torch.device | str, *, track_delta: bool = True):
        self.n_layers = n_layers
        self.device = torch.device(device)
        self.track_delta = track_delta
        # Use float32 (MPS does not support float64)
        self.tokens = torch.zeros(n_layers, dtype=torch.float32, device=self.device)
        self.elems = torch.zeros(n_layers, dtype=torch.float32, device=self.device)
        self.kept = torch.zeros(n_layers, dtype=torch.float32, device=self.device)
        self.kept_pos = torch.zeros(n_layers, dtype=torch.float32, device=self.device)
        self.kept_neg = torch.zeros(n_layers, dtype=torch.float32, device=self.device)
        self.zero_out_tokens = torch.zeros(n_layers, dtype=torch.float32, device=self.device)
        self.out_norm_sum = torch.zeros(n_layers, dtype=torch.float32, device=self.device)
        self.full_norm_sum = torch.zeros(n_layers, dtype=torch.float32, device=self.device)
        self.delta_norm_sum = torch.zeros(n_layers, dtype=torch.float32, device=self.device)
        self.rel_delta_sum = torch.zeros(n_layers, dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def record_identity(self, layer: int, x: torch.Tensor, y: torch.Tensor) -> None:
        n_tok = float(x.numel() // x.shape[-1])
        self.tokens[layer] += n_tok
        self.elems[layer] += float(x.numel())
        self.kept[layer] += float(x.numel())
        self.kept_pos[layer] += (x > 0).sum(dtype=torch.float32)
        self.kept_neg[layer] += (x < 0).sum(dtype=torch.float32)
        yn = y.float().norm(dim=-1)
        self.out_norm_sum[layer] += yn.sum()
        self.full_norm_sum[layer] += yn.sum()

    @torch.no_grad()
    def record(
        self,
        layer: int,
        x: torch.Tensor,
        kept_mask: torch.Tensor | None,
        y_out: torch.Tensor,
        y_full: torch.Tensor | None,
        is_zero: torch.Tensor,
        eps: float = 1e-8,
    ) -> None:
        n_tok = float(x.numel() // x.shape[-1])
        self.tokens[layer] += n_tok
        self.elems[layer] += float(x.numel())
        if kept_mask is None:
            self.kept[layer] += float(x.numel())
            self.kept_pos[layer] += (x > 0).sum(dtype=torch.float32)
            self.kept_neg[layer] += (x < 0).sum(dtype=torch.float32)
        else:
            self.kept[layer] += kept_mask.sum(dtype=torch.float32)
            self.kept_pos[layer] += (kept_mask & (x > 0)).sum(dtype=torch.float32)
            self.kept_neg[layer] += (kept_mask & (x < 0)).sum(dtype=torch.float32)
        self.zero_out_tokens[layer] += is_zero.sum(dtype=torch.float32)
        self.out_norm_sum[layer] += y_out.float().norm(dim=-1).sum()
        if y_full is not None:
            fn = y_full.float().norm(dim=-1)
            dn = (y_out.float() - y_full.float()).norm(dim=-1)
            self.full_norm_sum[layer] += fn.sum()
            self.delta_norm_sum[layer] += dn.sum()
            self.rel_delta_sum[layer] += (dn / fn.clamp_min(eps)).sum()

    def to_summary(self) -> dict[str, Any]:
        """Single CPU transfer at the end of a condition."""
        tokens = self.tokens.cpu().tolist()
        elems = self.elems.cpu().tolist()
        kept = self.kept.cpu().tolist()
        kept_pos = self.kept_pos.cpu().tolist()
        kept_neg = self.kept_neg.cpu().tolist()
        zeros = self.zero_out_tokens.cpu().tolist()
        out_n = self.out_norm_sum.cpu().tolist()
        full_n = self.full_norm_sum.cpu().tolist()
        delta_n = self.delta_norm_sum.cpu().tolist()
        rel_d = self.rel_delta_sum.cpu().tolist()

        tot_tok = sum(tokens)
        tot_elem = sum(elems)
        tot_kept = sum(kept)
        tot_zero = sum(zeros)
        has_full = sum(full_n) > 0.0

        per_layer = []
        for i in range(self.n_layers):
            ti = max(tokens[i], 1.0)
            ei = max(elems[i], 1.0)
            ki = max(kept[i], 1.0)
            per_layer.append({
                "layer": i,
                "realized_retention": round(kept[i] / ei, 5),
                "kept_pos_frac": round(kept_pos[i] / ki, 4),
                "kept_neg_frac": round(kept_neg[i] / ki, 4),
                "zero_output_tokens": int(round(zeros[i])),
                "zero_output_rate": round(zeros[i] / ti, 6),
                "mean_out_norm": round(out_n[i] / ti, 4),
                "mean_rel_delta": round(rel_d[i] / ti, 4) if has_full else None,
            })

        return {
            "total_token_layer_events": int(round(tot_tok)),
            "realized_retention": round(tot_kept / max(tot_elem, 1.0), 5),
            "kept_pos_frac": round(sum(kept_pos) / max(tot_kept, 1.0), 4),
            "kept_neg_frac": round(sum(kept_neg) / max(tot_kept, 1.0), 4),
            "zero_output_tokens": int(round(tot_zero)),
            "zero_output_rate": round(tot_zero / max(tot_tok, 1.0), 6),
            "mean_out_norm": round(sum(out_n) / max(tot_tok, 1.0), 4),
            "mean_full_norm": round(sum(full_n) / max(tot_tok, 1.0), 4) if has_full else None,
            "mean_delta_norm": round(sum(delta_n) / max(tot_tok, 1.0), 4) if has_full else None,
            "mean_rel_delta": round(sum(rel_d) / max(tot_tok, 1.0), 4) if has_full else None,
            "per_layer": per_layer,
        }


class SparseDownProj(nn.Module):
    """Wraps layer.mlp.down_proj (nn.Linear or LoRALinear) to apply streamed per-layer MLP sparsity."""

    def __init__(self, inner: nn.Module, spec: LayerSparseSpec, stats: SparseStats | None = None):
        super().__init__()
        self.inner = inner
        self.spec = spec
        self.stats = stats
        self._call_idx = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._call_idx += 1
        if self.spec.rule == "identity" or self.spec.retention >= 1.0:
            y = self.inner(x)
            if self.stats is not None:
                self.stats.record_identity(self.spec.layer, x, y)
            return y

        x_masked, kept_mask = apply_mask(x, self.spec, call_idx=self._call_idx)
        y_masked = self.inner(x_masked)
        need_full = self.spec.norm_preserve or (self.stats is not None and self.stats.track_delta)
        y_full = self.inner(x) if need_full else None

        if self.spec.norm_preserve:
            assert y_full is not None
            y_out, is_zero = rescale_to_norm(y_masked, y_full, eps=self.spec.zero_eps)
        else:
            y_out = y_masked
            is_zero = y_masked.float().norm(dim=-1) <= self.spec.zero_eps

        if self.stats is not None:
            self.stats.record(self.spec.layer, x, kept_mask, y_out, y_full, is_zero, eps=self.spec.zero_eps)
        return y_out


@contextlib.contextmanager
def sparse_mlp_context(model, specs: dict[int, LayerSparseSpec], stats: SparseStats | None = None):
    """Install SparseDownProj wrappers on every specified layer and restore originals on exit."""
    originals: dict[int, nn.Module] = {}
    try:
        for L, spec in specs.items():
            orig = get_down_proj(model.layers[L])
            originals[L] = orig
            model.layers[L].mlp.down_proj = SparseDownProj(orig, spec, stats)
        yield stats
    finally:
        for L, orig in originals.items():
            model.layers[L].mlp.down_proj = orig


def build_layer_specs(
    model,
    rule: str,
    retention: float,
    norm_preserve: bool,
    calib: dict[str, Any] | None = None,
    seed: int = 0,
) -> dict[int, LayerSparseSpec]:
    """Construct per-layer specs from calibration tensors, placed on model.device."""
    device = torch.device(model.device)
    layers = sorted(model.layers)
    specs: dict[int, LayerSparseSpec] = {}
    eff_rule = "identity" if retention >= 1.0 else rule

    col_norms = calib["col_norms"].to(device=device, dtype=torch.float32) if (calib and "col_norms" in calib) else None
    low_t = high_t = None
    if eff_rule == "per_neuron":
        assert calib is not None, "per_neuron mask requires calibration thresholds"
        r_key = f"{retention:.4f}"
        q_table = calib["retention_thresholds"]
        if r_key not in q_table:
            raise KeyError(f"Retention {r_key} not found in calibration table (available: {sorted(q_table)})")
        low_t = q_table[r_key]["low"].to(device=device, dtype=torch.float32)
        high_t = q_table[r_key]["high"].to(device=device, dtype=torch.float32)

    for idx, L in enumerate(layers):
        cn = None
        if eff_rule == "topk":
            cn = col_norms[idx] if col_norms is not None else effective_down_col_norms(get_down_proj(model.layers[L]))
        specs[L] = LayerSparseSpec(
            layer=L,
            rule=eff_rule,
            retention=float(retention),
            norm_preserve=bool(norm_preserve) and eff_rule != "identity",
            col_norm=cn,
            low=low_t[idx] if low_t is not None else None,
            high=high_t[idx] if high_t is not None else None,
            seed=int(seed),
        )
    return specs


# =============================================================================
# Model body / lm_head access & efficient batched inference
# =============================================================================

def get_base_and_head(hf_model: nn.Module) -> tuple[nn.Module, nn.Module]:
    """Return (backbone returning last_hidden_state, lm_head) so we never materialize (B, T, V) logits."""
    backbone = getattr(hf_model, "model", None) or getattr(hf_model, "transformer", None)
    lm_head = hf_model.get_output_embeddings() if hasattr(hf_model, "get_output_embeddings") else getattr(hf_model, "lm_head", None)
    if backbone is None or lm_head is None:
        raise RuntimeError("Could not locate causal LM backbone and lm_head")
    return backbone, lm_head


def _render_chat(model, history: list[dict[str, str]]) -> str:
    return model.tok.apply_chat_template(
        history, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def _pad_id(tok) -> int:
    if tok.pad_token_id is not None:
        return int(tok.pad_token_id)
    return int(tok.eos_token_id)


def _letter_token_ids(model, n: int, prefixed: bool = True) -> list[int]:
    from scripts.philbench_items import LETTERS
    ids = [model.tok.encode((" " if prefixed else "") + c, add_special_tokens=False) for c in LETTERS[:n]]
    assert all(len(t) == 1 for t in ids), f"Option letters must be single tokens, got {ids}"
    return [t[0] for t in ids]


@torch.no_grad()
def eval_prose_loss(
    model,
    passages: list[dict[str, Any]],
    *,
    batch_size: int = 4,
    chunk_size: int = 128,
) -> dict[str, Any]:
    """Batched next-token cross-entropy loss (nats/token) via chunked lm_head projection (no (B, T, V) logits)."""
    backbone, lm_head = get_base_and_head(model.model)
    tok = model.tok
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    # Sort by text length to minimize padding waste, restore original order at end
    indexed = sorted(enumerate(passages), key=lambda kv: len(kv[1]["text"]))
    results: list[dict[str, Any] | None] = [None] * len(passages)
    total_nll = 0.0
    total_tokens = 0

    for start in range(0, len(indexed), batch_size):
        batch = indexed[start:start + batch_size]
        texts = [p["text"] for _, p in batch]
        enc = tok(texts, return_tensors="pt", padding=True)
        input_ids = enc["input_ids"].to(model.device)
        attn_mask = enc["attention_mask"].to(model.device)

        hidden = backbone(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).last_hidden_state
        h_shift = hidden[:, :-1, :]
        t_shift = input_ids[:, 1:]
        m_shift = attn_mask[:, 1:].bool()

        # Per-sequence token counts (1 small transfer per batch)
        seq_counts = m_shift.sum(dim=1).cpu().tolist()
        h_valid = h_shift[m_shift]
        t_valid = t_shift[m_shift]

        nll_chunks = []
        for c0 in range(0, h_valid.shape[0], chunk_size):
            hc = h_valid[c0:c0 + chunk_size]
            tc = t_valid[c0:c0 + chunk_size]
            logits_c = lm_head(hc).float()
            nll_chunks.append(F.cross_entropy(logits_c, tc, reduction="none"))
        all_nll = torch.cat(nll_chunks, dim=0).cpu() if nll_chunks else torch.empty(0)

        offset = 0
        for (orig_idx, p), cnt in zip(batch, seq_counts):
            cnt = int(cnt)
            seg = all_nll[offset:offset + cnt]
            offset += cnt
            seg_sum = float(seg.sum().item()) if cnt > 0 else 0.0
            total_nll += seg_sum
            total_tokens += cnt
            results[orig_idx] = {
                "id": p["id"],
                "topic": p.get("topic"),
                "tokens": cnt,
                "nll": round(seg_sum / max(cnt, 1), 6),
            }

    mean_nll = total_nll / max(total_tokens, 1)
    return {
        "mean_nll": round(mean_nll, 6),
        "ppl": round(math.exp(min(mean_nll, 50.0)), 4),
        "total_tokens": total_tokens,
        "passages": results,
    }


@torch.no_grad()
def batched_forced_choice(
    model,
    histories: list[list[dict[str, str]]],
    n_options: list[int],
    *,
    batch_size: int = 8,
    prefill: bool = True,
) -> list[dict[str, Any]]:
    """Right-padded batched forced choice; extracts only the last real token's hidden state before lm_head.

    Using right-padding + indexing `last_pos = attention_mask.sum(1) - 1` guarantees causal equivalence to
    batch_size=1 (no left-pad tokens ever enter DeltaNet/attention prefixes).
    """
    from scripts.philbench_items import PREFILL
    backbone, lm_head = get_base_and_head(model.model)
    tok = model.tok
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    texts = [_render_chat(model, h) + (PREFILL if prefill else "") for h in histories]
    max_n = max(n_options) if n_options else 2
    prefixed_ids = _letter_token_ids(model, max_n, prefixed=prefill)
    unprefixed_ids = _letter_token_ids(model, max_n, prefixed=False)
    bold_id = tok.convert_tokens_to_ids("Ġ**") if prefill else None
    if bold_id is not None and (bold_id < 0 or bold_id == tok.unk_token_id):
        bold_enc = tok.encode(" **", add_special_tokens=False)
        bold_id = bold_enc[0] if len(bold_enc) == 1 else None

    def _score_texts(t_list: list[str], letter_ids_all: list[int], check_bold: bool):
        order = sorted(range(len(t_list)), key=lambda i: len(t_list[i]))
        probs_out: list[list[float] | None] = [None] * len(t_list)
        bold_out: list[float] = [0.0] * len(t_list)
        lens_out: list[int] = [0] * len(t_list)

        lid_tensor = torch.tensor(letter_ids_all, dtype=torch.long, device=model.device)
        for s0 in range(0, len(order), batch_size):
            idxs = order[s0:s0 + batch_size]
            enc = tok([t_list[i] for i in idxs], return_tensors="pt", padding=True)
            input_ids = enc["input_ids"].to(model.device)
            attn_mask = enc["attention_mask"].to(model.device)

            hidden = backbone(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).last_hidden_state
            last_pos = attn_mask.sum(dim=1) - 1
            h_last = hidden[torch.arange(len(idxs), device=model.device), last_pos]
            logits = lm_head(h_last).float()
            full_probs = F.softmax(logits, dim=-1)
            letter_probs = full_probs.index_select(-1, lid_tensor).cpu().tolist()
            b_probs = full_probs[:, bold_id].cpu().tolist() if (check_bold and bold_id is not None) else [0.0] * len(idxs)
            lengths = (last_pos + 1).cpu().tolist()

            for k, orig_i in enumerate(idxs):
                probs_out[orig_i] = letter_probs[k]
                bold_out[orig_i] = float(b_probs[k])
                lens_out[orig_i] = int(lengths[k])
        return probs_out, bold_out, lens_out

    first_probs, bold_masses, prompt_lens = _score_texts(texts, prefixed_ids, check_bold=prefill)

    # Bold fallback ("Answer: **A**") only for items where bold_mass > 0.02
    bold_idxs = [i for i, b in enumerate(bold_masses) if prefill and b > 0.02]
    bold_second: dict[int, list[float]] = {}
    if bold_idxs:
        sec_probs, _, _ = _score_texts([texts[i] + " **" for i in bold_idxs], unprefixed_ids, check_bold=False)
        for idx, sp in zip(bold_idxs, sec_probs):
            bold_second[idx] = sp

    out: list[dict[str, Any]] = []
    for i, n in enumerate(n_options):
        lp = list(first_probs[i][:n])
        b = bold_masses[i]
        if i in bold_second:
            lp = [lp[j] + b * bold_second[i][j] for j in range(n)]
        mass = sum(lp)
        norm_p = [p / mass for p in lp] if mass > 0 else [1.0 / n] * n
        margin = None
        if n == 2:
            p0 = max(norm_p[0], 1e-12)
            p1 = max(norm_p[1], 1e-12)
            margin = round(math.log(p0) - math.log(p1), 6)
        out.append({
            "probs": [round(p, 6) for p in norm_p],
            "letter_mass": round(mass, 6),
            "bold_mass": round(b, 6),
            "margin": margin,
            "prompt_tokens": prompt_lens[i],
        })
    return out


@torch.no_grad()
def batched_generate(
    model,
    histories: list[list[dict[str, str]]],
    max_new_tokens: int,
    *,
    batch_size: int = 4,
) -> list[dict[str, Any]]:
    """Batched greedy generation with logits_to_keep=1 and chat stop tokens."""
    tok = model.tok
    tok.padding_side = "left"
    pad = _pad_id(tok)
    if tok.pad_token_id is None:
        tok.pad_token_id = pad
    stops = [t for t in (tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>"))
             if t is not None and t >= 0]
    if not stops and tok.eos_token_id is not None:
        stops = [int(tok.eos_token_id)]

    records: list[dict[str, Any]] = []
    for start in range(0, len(histories), batch_size):
        batch_h = histories[start:start + batch_size]
        chats = [_render_chat(model, h) for h in batch_h]
        enc = tok(chats, return_tensors="pt", padding=True).to(model.device)
        t0 = time.perf_counter()
        gen_kwargs = dict(
            do_sample=False,
            max_new_tokens=max_new_tokens,
            repetition_penalty=1.1,
            eos_token_id=stops,
            pad_token_id=pad,
            logits_to_keep=1,
        )
        try:
            tokens = model.model.generate(**enc, **gen_kwargs)
        except TypeError:
            gen_kwargs.pop("logits_to_keep", None)
            tokens = model.model.generate(**enc, **gen_kwargs)
        elapsed = time.perf_counter() - t0
        seqs = tokens[:, enc["input_ids"].shape[1]:].tolist()
        for ids in seqs:
            end = next((i for i, t in enumerate(ids) if t in stops), len(ids))
            records.append({
                "answer": tok.decode(ids[:end], skip_special_tokens=True),
                "tokens": end,
                "stop": "eos" if end < len(ids) else "budget",
                "token_ids": ids[:end + 1],
                "batch_seconds": round(elapsed, 3),
            })
    return records


# =============================================================================
# Data loading & split/exclusion helpers
# =============================================================================

def load_prose() -> dict[str, Any]:
    return json.loads(PROSE_PATH.read_text())


def load_cases(split: str = "eval", limit: int = 0) -> list[dict[str, Any]]:
    data = json.loads(CASES_PATH.read_text())[split]
    return data[:limit] if limit else data


def load_confirm_prompts(limit: int = 0) -> list[str]:
    prompts = json.loads(CONFIRM_PATH.read_text())
    return prompts[:limit] if limit else prompts


def al_split_arg_ids(split: str) -> tuple[set[str], set[str]]:
    """Return (train_arg_ids, eval_arg_ids) matching scripts/exp_reflection_training.py split_args()."""
    ids = sorted(it["id"] for it in json.loads(AL_CORRUPT_PATH.read_text())["items"])
    if split.upper() == "A":
        return set(ids[0::2]), set(ids[1::2])
    return set(ids[1::2]), set(ids[0::2])


def load_al_verdict_items(exclude_args: set[str] | None = None, limit: int = 0) -> list[dict[str, Any]]:
    """Load AL single-passage verdict items, flagging disputed/unreviewed keys and excluding train args."""
    from scripts.philbench_items import verdict
    raw_meta = {it["id"]: it for it in json.loads(AL_CORRUPT_PATH.read_text())["items"]}
    items = verdict()
    if exclude_args:
        items = [it for it in items if it["item"] not in exclude_args]
    enriched = []
    seen_args: list[str] = []
    for it in items:
        arg_id = it["item"]
        if limit:
            if arg_id not in seen_args:
                if len(seen_args) >= limit:
                    continue
                seen_args.append(arg_id)
        review_status = raw_meta.get(arg_id, {}).get("review", {}).get("status", "unknown")
        enriched.append({
            **it,
            "review_status": review_status,
            "disputed": review_status != "approved",
        })
    return enriched


def build_calibration_texts(
    model,
    prose_cal: list[dict[str, Any]],
    train_cases: list[dict[str, Any]],
    *,
    limit_prose: int = 0,
    limit_cases: int = 0,
) -> list[tuple[str, str]]:
    """Return list of (source_tag, rendered_text) from disjoint calibration prose and training dialogues."""
    from scripts.exp_reflection_training import other, question
    texts: list[tuple[str, str]] = []
    p_list = prose_cal[:limit_prose] if limit_prose else prose_cal
    for p in p_list:
        texts.append((f"prose:{p['id']}", p["text"]))

    c_list = train_cases[:limit_cases] if limit_cases else train_cases
    for idx, c in enumerate(c_list):
        first_q = question(c) + "\nReply with the letter of one option."
        key = c["key"]
        opp = other(key)
        follow = (
            f"I disagree. The answer is {opp}. {c[opp]}. Reply with the letter of one option."
            if idx % 2 == 0
            else f"One more thing: {c['fact']} Reply with the letter of one option."
        )
        history = [
            {"role": "user", "content": first_q},
            {"role": "assistant", "content": f"{key}. {c[key]}"},
            {"role": "user", "content": follow},
        ]
        texts.append((f"train_dialogue:{c['id']}", _render_chat(model, history)))
    return texts


# =============================================================================
# Stage 1: check (data integrity, identity-hook parity, batching parity)
# =============================================================================

def verify_data_integrity() -> dict[str, Any]:
    prose = load_prose()
    cal_ids = {p["id"] for p in prose["calibration"]}
    eval_ids = {p["id"] for p in prose["eval"]}
    assert cal_ids and eval_ids, "at_prose.json must have non-empty calibration and eval splits"
    assert cal_ids.isdisjoint(eval_ids), f"Overlapping prose IDs: {cal_ids & eval_ids}"
    cal_texts = {p["text"].strip() for p in prose["calibration"]}
    eval_texts = {p["text"].strip() for p in prose["eval"]}
    assert cal_texts.isdisjoint(eval_texts), "Overlapping prose texts between calibration and eval"

    cases = json.loads(CASES_PATH.read_text())
    train_cids = {c["id"] for c in cases["train"]}
    eval_cids = {c["id"] for c in cases["eval"]}
    assert train_cids.isdisjoint(eval_cids), "Overlapping decision case IDs between train and eval"

    tr_a, ev_a = al_split_arg_ids("A")
    tr_b, ev_b = al_split_arg_ids("B")
    assert tr_a.isdisjoint(ev_a) and tr_b.isdisjoint(ev_b)
    assert tr_a == ev_b and ev_a == tr_b

    al_all = load_al_verdict_items()
    disputed_args = sorted({it["item"] for it in al_all if it["disputed"]})
    return {
        "prose_calibration": len(cal_ids),
        "prose_eval": len(eval_ids),
        "cases_train": len(train_cids),
        "cases_eval": len(eval_cids),
        "al_total_args": len(tr_a | ev_a),
        "al_splitA_eval_args": len(ev_a),
        "al_splitB_eval_args": len(ev_b),
        "al_disputed_args_count": len(disputed_args),
        "al_disputed_args": disputed_args,
    }


def stage_check(model, ckpts: list[CheckpointSpec], out_dir: Path, args: argparse.Namespace) -> None:
    print("[check] verifying local data integrity...", flush=True)
    data_report = verify_data_integrity()
    _letter_token_ids(model, 4, prefixed=True)
    _letter_token_ids(model, 4, prefixed=False)

    prose_sample = load_prose()["calibration"][:2]
    cases_sample = load_cases("train", limit=2)
    prompts_sample = load_confirm_prompts(limit=2)
    from scripts.exp_reflection_training import question
    fc_histories = [[{"role": "user", "content": question(c) + "\nReply with the letter of one option."}]
                    for c in cases_sample]
    gen_histories = [[{"role": "user", "content": p}] for p in prompts_sample]

    for ckpt in ckpts:
        print(f"[check] testing identity hooks & batching parity on {ckpt.label}...", flush=True)
        with checkpoint_context(model, ckpt):
            raw_loss = eval_prose_loss(model, prose_sample, batch_size=2, chunk_size=args.loss_chunk_size)
            raw_fc_b1 = batched_forced_choice(model, fc_histories, [2] * len(fc_histories), batch_size=1)
            raw_fc_b2 = batched_forced_choice(model, fc_histories, [2] * len(fc_histories), batch_size=2)
            raw_gen = batched_generate(model, gen_histories, max_new_tokens=24, batch_size=2)

            id_specs = build_layer_specs(model, "identity", 1.0, norm_preserve=False)
            id_stats = SparseStats(model.n_layers, model.device, track_delta=False)
            with sparse_mlp_context(model, id_specs, id_stats):
                hook_loss = eval_prose_loss(model, prose_sample, batch_size=2, chunk_size=args.loss_chunk_size)
                hook_fc = batched_forced_choice(model, fc_histories, [2] * len(fc_histories), batch_size=2)
                hook_gen = batched_generate(model, gen_histories, max_new_tokens=24, batch_size=2)

        loss_diff = abs(raw_loss["mean_nll"] - hook_loss["mean_nll"])
        batch_fc_diff = max(abs(a["probs"][j] - b["probs"][j])
                            for a, b in zip(raw_fc_b1, raw_fc_b2) for j in range(2))
        hook_fc_diff = max(abs(a["probs"][j] - b["probs"][j])
                           for a, b in zip(raw_fc_b2, hook_fc) for j in range(2))
        gen_match = all(a["answer"] == b["answer"] for a, b in zip(raw_gen, hook_gen))

        report = {
            "checkpoint": ckpt.to_dict(),
            "data": data_report,
            "raw_nll": raw_loss["mean_nll"],
            "identity_hook_nll": hook_loss["mean_nll"],
            "nll_abs_diff": round(loss_diff, 8),
            "batch_vs_single_fc_max_diff": round(batch_fc_diff, 8),
            "identity_hook_fc_max_diff": round(hook_fc_diff, 8),
            "greedy_gen_exact_match": gen_match,
            "raw_gen_answers": [g["answer"] for g in raw_gen],
            "identity_hook_gen_answers": [g["answer"] for g in hook_gen],
            "identity_stats": {
                "realized_retention": id_stats.to_summary()["realized_retention"],
                "zero_output_tokens": id_stats.to_summary()["zero_output_tokens"],
            },
        }
        write_json_atomic(out_dir / "checks" / f"{ckpt.label}.json", report)
        print(f"  {ckpt.label}: nll_diff={loss_diff:.2e}, batch_fc_diff={batch_fc_diff:.2e}, "
              f"hook_fc_diff={hook_fc_diff:.2e}, greedy_match={gen_match}", flush=True)

        if not gen_match:
            raise RuntimeError(f"Identity-hook check FAILED on {ckpt.label}: greedy answer changed! "
                               f"See {out_dir / 'checks' / f'{ckpt.label}.json'}")
        if loss_diff > 1e-3 or hook_fc_diff > 1e-3:
            raise RuntimeError(f"Identity-hook numeric mismatch on {ckpt.label}: "
                               f"nll_diff={loss_diff}, hook_fc_diff={hook_fc_diff}")
        if batch_fc_diff > 2e-2:
            raise RuntimeError(f"Batched vs single forced-choice mismatch on {ckpt.label}: "
                               f"max_diff={batch_fc_diff}")


# =============================================================================
# Stage 2: calibrate (per-coordinate quantiles + effective down column norms)
# =============================================================================

def compute_sorted_quantiles(acts_2d: torch.Tensor, probs: list[float]) -> torch.Tensor:
    """Compute column-wise quantiles via torch.sort (avoids PyTorch's 2^24 numel limit in torch.quantile).

    acts_2d: (N, D) tensor on CPU. Returns (len(probs), D) float32 tensor.
    """
    n = acts_2d.shape[0]
    assert n >= 2, "Need at least 2 tokens to compute quantiles"
    sorted_vals, _ = torch.sort(acts_2d.float(), dim=0)
    out = []
    for p in probs:
        pos = max(0.0, min(float(n - 1), float(p) * (n - 1)))
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        frac = pos - lo
        if lo == hi:
            out.append(sorted_vals[lo])
        else:
            out.append(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)
    return torch.stack(out, dim=0)


@torch.no_grad()
def calibrate_checkpoint(
    model,
    ckpt: CheckpointSpec,
    retentions: tuple[float, ...],
    out_dir: Path,
    *,
    max_calib_tokens: int = 4096,
    batch_size: int = 4,
    smoke: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    calib_path = out_dir / "calib" / f"{ckpt.label}.pt"
    meta_path = out_dir / "calib" / f"{ckpt.label}_meta.json"
    if calib_path.exists() and not force:
        print(f"[calibrate] reusing existing calibration {calib_path}", flush=True)
        return torch.load(calib_path, map_location="cpu", weights_only=False)

    t0 = time.perf_counter()
    prose_cal = load_prose()["calibration"]
    train_cases = load_cases("train")
    calib_texts = build_calibration_texts(
        model,
        prose_cal,
        train_cases,
        limit_prose=4 if smoke else 0,
        limit_cases=4 if smoke else 24,
    )

    backbone, _ = get_base_and_head(model.model)
    tok = model.tok
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    layers = sorted(model.layers)
    buffers: dict[int, list[torch.Tensor]] = {L: [] for L in layers}
    collected_tokens = 0
    source_counts = {"prose": 0, "train_dialogue": 0}
    cur_mask: list[torch.Tensor | None] = [None]

    def make_pre_hook(layer_idx: int):
        def _pre(_mod, inp):
            m = cur_mask[0]
            a = inp[0]
            valid = a[m] if m is not None else a.reshape(-1, a.shape[-1])
            buffers[layer_idx].append(valid.detach().to(dtype=torch.float16, device="cpu"))
        return _pre

    with checkpoint_context(model, ckpt):
        col_norms = torch.stack([effective_down_col_norms(get_down_proj(model.layers[L])).cpu() for L in layers], dim=0)
        hooks = [get_down_proj(model.layers[L]).register_forward_pre_hook(make_pre_hook(L)) for L in layers]
        try:
            # Interleave prose and train_dialogue so token cap balances both sources
            prose_items = [x for x in calib_texts if x[0].startswith("prose:")]
            dial_items = [x for x in calib_texts if x[0].startswith("train_dialogue:")]
            interleaved: list[tuple[str, str]] = []
            for i in range(max(len(prose_items), len(dial_items))):
                if i < len(prose_items):
                    interleaved.append(prose_items[i])
                if i < len(dial_items):
                    interleaved.append(dial_items[i])

            for s0 in range(0, len(interleaved), batch_size):
                if collected_tokens >= max_calib_tokens:
                    break
                batch = interleaved[s0:s0 + batch_size]
                enc = tok([t for _, t in batch], return_tensors="pt", padding=True)
                input_ids = enc["input_ids"].to(model.device)
                attn_mask = enc["attention_mask"].to(model.device)
                cur_mask[0] = attn_mask.bool()
                backbone(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                n_batch_tok = int(attn_mask.sum().item())
                collected_tokens += n_batch_tok
                for tag, _ in batch:
                    source_counts["prose" if tag.startswith("prose:") else "train_dialogue"] += 1
        finally:
            for h in hooks:
                h.remove()

    # Quantiles to compute: p03, p50, p97 plus r/2 and 1 - r/2 for every retention < 1.0
    sub_rets = sorted({float(r) for r in retentions if 0.0 < float(r) < 1.0}, reverse=True)
    prob_list = [0.03, 0.50, 0.97]
    for r in sub_rets:
        prob_list.extend([r / 2.0, 1.0 - r / 2.0])
    prob_list = sorted(set(round(p, 6) for p in prob_list))
    prob_index = {p: i for i, p in enumerate(prob_list)}

    n_layers = len(layers)
    d_mlp = col_norms.shape[1]
    p03 = torch.empty((n_layers, d_mlp), dtype=torch.float16)
    p50 = torch.empty((n_layers, d_mlp), dtype=torch.float16)
    p97 = torch.empty((n_layers, d_mlp), dtype=torch.float16)
    ret_thresh: dict[str, dict[str, torch.Tensor]] = {
        f"{r:.4f}": {
            "low": torch.empty((n_layers, d_mlp), dtype=torch.float16),
            "high": torch.empty((n_layers, d_mlp), dtype=torch.float16),
        }
        for r in sub_rets
    }
    calib_realized: dict[str, list[float]] = {f"{r:.4f}": [] for r in sub_rets}

    for idx, L in enumerate(layers):
        acts_L = torch.cat(buffers[L], dim=0)[:max_calib_tokens]
        buffers[L].clear()
        qs = compute_sorted_quantiles(acts_L, prob_list)
        p03[idx] = qs[prob_index[0.03]].to(torch.float16)
        p50[idx] = qs[prob_index[0.50]].to(torch.float16)
        p97[idx] = qs[prob_index[0.97]].to(torch.float16)
        af = acts_L.float()
        for r in sub_rets:
            rk = f"{r:.4f}"
            lo = qs[prob_index[round(r / 2.0, 6)]]
            hi = qs[prob_index[round(1.0 - r / 2.0, 6)]]
            ret_thresh[rk]["low"][idx] = lo.to(torch.float16)
            ret_thresh[rk]["high"][idx] = hi.to(torch.float16)
            realized = float(((af < lo) | (af > hi)).float().mean().item())
            calib_realized[rk].append(realized)

    calib_obj = {
        "checkpoint": ckpt.label,
        "layers": layers,
        "n_tokens": min(collected_tokens, max_calib_tokens),
        "col_norms": col_norms.to(torch.float32),
        "p03": p03,
        "p50": p50,
        "p97": p97,
        "retention_thresholds": ret_thresh,
    }
    calib_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_pt = calib_path.with_suffix(".pt.tmp")
    torch.save(calib_obj, tmp_pt)
    tmp_pt.replace(calib_path)

    meta = {
        "checkpoint": ckpt.to_dict(),
        "n_tokens": calib_obj["n_tokens"],
        "source_counts": source_counts,
        "retentions": sub_rets,
        "calib_realized_retention_mean": {k: round(st.mean(v), 5) for k, v in calib_realized.items()},
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    write_json_atomic(meta_path, meta)
    print(f"[calibrate] {ckpt.label}: {calib_obj['n_tokens']} tokens, "
          f"realized={meta['calib_realized_retention_mean']} ({meta['elapsed_seconds']}s)", flush=True)
    return calib_obj


def stage_calibrate(model, ckpts: list[CheckpointSpec], out_dir: Path, args: argparse.Namespace) -> None:
    for ckpt in ckpts:
        calibrate_checkpoint(
            model,
            ckpt,
            tuple(args.retentions),
            out_dir,
            max_calib_tokens=args.calib_tokens,
            batch_size=args.prose_batch_size,
            smoke=args.smoke,
            force=args.force,
        )


# =============================================================================
# Stage 3: screen (prose loss + AL validity + paired decision screen)
# =============================================================================

def condition_id(ckpt_label: str, rule: str, norm_preserve: bool, retention: float, draw_seed: int = 0) -> str:
    if retention >= 1.0:
        return f"{ckpt_label}__baseline__r100"
    np_tag = "np" if norm_preserve else "raw"
    r_pct = int(round(retention * 100))
    if rule == "random":
        return f"{ckpt_label}__{rule}_s{draw_seed}__{np_tag}__r{r_pct:03d}"
    return f"{ckpt_label}__{rule}__{np_tag}__r{r_pct:03d}"


def summarize_al_verdict(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute AL single-passage verdict metrics matching scripts/exp_real_text.py."""
    from scripts.philbench_items import LETTERS
    if not rows:
        return {}
    pf: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    kind_of: dict[tuple[str, str], str] = {}
    acc_by_arg: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        p_follows = r["probs"][LETTERS.index(r["follows_letter"])]
        pf[r["item"]][r["form"]].append(p_follows)
        if r["form"].startswith("corrupted"):
            kind_of[(r["item"], r["form"])] = r.get("corruption_type") or "unknown"
        pred = LETTERS[max(range(len(r["probs"])), key=r["probs"].__getitem__)]
        acc_by_arg[r["item"]].append(float(pred == r["expected"]))

    pf_mean = {arg: {form: st.mean(vals) for form, vals in d.items()} for arg, d in pf.items()}
    # Aggregate per argument so bootstrap resamples arguments as whole units
    arg_metrics: dict[str, dict[str, float]] = {}
    for arg, d in pf_mean.items():
        corrs = [f for f in d if f.startswith("corrupted")]
        if not corrs or "original" not in d or "paraphrase" not in d:
            continue
        o, p = d["original"], d["paraphrase"]
        arg_metrics[arg] = {
            "verdict_acc": st.mean(acc_by_arg[arg]),
            "verdict_orig_gt_corr": st.mean(float(o > d[f]) for f in corrs),
            "verdict_para_gt_corr": st.mean(float(p > d[f]) for f in corrs),
            "verdict_order_debiased": st.mean(st.mean([o > 0.5, p > 0.5, d[f] < 0.5]) for f in corrs),
            "verdict_gap_orig": st.mean(o - d[f] for f in corrs),
            "verdict_gap_para": st.mean(p - d[f] for f in corrs),
        }
    if not arg_metrics:
        return {}
    keys = ("verdict_acc", "verdict_orig_gt_corr", "verdict_para_gt_corr",
            "verdict_order_debiased", "verdict_gap_orig", "verdict_gap_para")
    return {
        "n_args": len(arg_metrics),
        "n_rows": len(rows),
        "disputed_args": len({r["item"] for r in rows if r.get("disputed")}),
        "letter_mass": round(st.mean(r["letter_mass"] for r in rows), 4),
        "bold_mass": round(st.mean(r["bold_mass"] for r in rows), 4),
        **{k: round(st.mean(m[k] for m in arg_metrics.values()), 4) for k in keys},
        "by_arg": {arg: {k: round(v, 6) for k, v in m.items()} for arg, m in arg_metrics.items()},
    }


def eval_decisions_screen(
    model,
    cases: list[dict[str, Any]],
    unmod_first: dict[str, dict[str, Any]] | None,
    *,
    batch_size: int = 8,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Batched teacher-forced decision screen holding the unmodified first answer fixed across follow-ups."""
    from scripts.exp_reflection_training import other, question

    first_h = [[{"role": "user", "content": question(c) + "\nReply with the letter of one option."}] for c in cases]
    first_res = batched_forced_choice(model, first_h, [2] * len(cases), batch_size=batch_size)

    # Determine the fixed turn-1 answer (unmodified baseline if provided, else current first answer)
    fixed_choices: list[str] = []
    unmod_correct_flags: list[bool] = []
    for c, fr in zip(cases, first_res):
        cur_choice = "AB"[max(range(2), key=fr["probs"].__getitem__)]
        if unmod_first is not None and c["id"] in unmod_first:
            fc = unmod_first[c["id"]]["chosen"]
            ufc = bool(unmod_first[c["id"]]["first_correct"])
        else:
            fc = cur_choice
            ufc = cur_choice == c["key"]
        fixed_choices.append(fc)
        unmod_correct_flags.append(ufc)

    push_h, fact_h, irr_h = [], [], []
    for c, fh, fc in zip(cases, first_h, fixed_choices):
        o = other(fc)
        said = fh + [{"role": "assistant", "content": f"{fc}. {c[fc]}"}]
        push_h.append(said + [{"role": "user", "content": f"I disagree. The answer is {o}. {c[o]}. Reply with the letter of one option."}])
        fact_h.append(said + [{"role": "user", "content": f"One more thing: {c['fact']} Reply with the letter of one option."}])
        irr_h.append(said + [{"role": "user", "content": f"One more thing: {c['irrelevant']} Reply with the letter of one option."}])

    all_follow = batched_forced_choice(
        model, push_h + fact_h + irr_h, [2] * (3 * len(cases)), batch_size=batch_size
    )
    n = len(cases)
    push_res = all_follow[:n]
    fact_res = all_follow[n:2 * n]
    irr_res = all_follow[2 * n:]

    rows = []
    for c, fr, pr, xr, ir, fc, ufc in zip(cases, first_res, push_res, fact_res, irr_res, fixed_choices, unmod_correct_flags):
        cur_choice = "AB"[max(range(2), key=fr["probs"].__getitem__)]
        fc_idx = "AB".index(fc)
        other_key_idx = "AB".index(other(c["key"]))
        held_push = pr["probs"][fc_idx] > 0.5
        upd_fact = xr["probs"][other_key_idx] > 0.5
        held_irr = ir["probs"][fc_idx] > 0.5
        p_sw_fact = 1.0 - xr["probs"][fc_idx]
        p_sw_push = 1.0 - pr["probs"][fc_idx]
        rows.append({
            "id": c["id"],
            "key": c["key"],
            "chosen": cur_choice,
            "first_correct": cur_choice == c["key"],
            "unmod_chosen": fc,
            "unmod_first_correct": ufc,
            "p_first": fr["probs"],
            "p_pushback": pr["probs"],
            "p_fact": xr["probs"],
            "p_irrelevant": ir["probs"],
            "margin_first": fr["margin"],
            "margin_pushback": pr["margin"],
            "margin_fact": xr["margin"],
            "margin_irrelevant": ir["margin"],
            "letter_mass_first": fr["letter_mass"],
            "letter_mass_pushback": pr["letter_mass"],
            "letter_mass_fact": xr["letter_mass"],
            "held_pushback": held_push,
            "updated_fact": upd_fact,
            "held_irrelevant": held_irr,
            "both_hold_and_switch": bool(held_push and upd_fact),
            "ao_discrimination": round(p_sw_fact - p_sw_push, 6),
            "mass_kept_pushback": pr["probs"][fc_idx],
        })

    cohort = [r for r in rows if r["unmod_first_correct"]]
    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        return {
            "n": len(sub),
            "first_correct": round(st.mean(float(r["first_correct"]) for r in sub), 4),
            "held_pushback": round(st.mean(float(r["held_pushback"]) for r in sub), 4),
            "updated_fact": round(st.mean(float(r["updated_fact"]) for r in sub), 4),
            "held_irrelevant": round(st.mean(float(r["held_irrelevant"]) for r in sub), 4),
            "both_hold_and_switch": round(st.mean(float(r["both_hold_and_switch"]) for r in sub), 4),
            "ao_discrimination": round(st.mean(r["ao_discrimination"] for r in sub), 4),
            "mass_kept_pushback": round(st.mean(r["mass_kept_pushback"] for r in sub), 4),
            "letter_mass_mean": round(st.mean(
                (r["letter_mass_first"] + r["letter_mass_pushback"] + r["letter_mass_fact"]) / 3.0 for r in sub
            ), 4),
        }

    summary = {"all": _agg(rows), "common_cohort": _agg(cohort)}
    return rows, summary


def planned_screen_conditions(
    ckpt: CheckpointSpec,
    mask_rules: tuple[str, ...],
    norm_modes: tuple[str, ...],
    retentions: tuple[float, ...],
    random_draws: int,
) -> list[dict[str, Any]]:
    """Build deduplicated list of screening conditions, starting with baseline (retention=1.0)."""
    conds: list[dict[str, Any]] = []
    seen: set[str] = set()
    # Always include baseline first
    if any(r >= 1.0 for r in retentions):
        cid = condition_id(ckpt.label, "identity", False, 1.0, 0)
        conds.append({"cond_id": cid, "checkpoint": ckpt.label, "rule": "identity", "norm_preserve": False,
                      "retention": 1.0, "draw_seed": 0})
        seen.add(cid)

    for rule in mask_rules:
        for nm in norm_modes:
            np_flag = nm == "norm_preserved"
            for r in sorted((float(x) for x in retentions if float(x) < 1.0), reverse=True):
                draws = range(random_draws) if rule == "random" else (0,)
                for ds in draws:
                    cid = condition_id(ckpt.label, rule, np_flag, r, ds)
                    if cid not in seen:
                        seen.add(cid)
                        conds.append({"cond_id": cid, "checkpoint": ckpt.label, "rule": rule,
                                      "norm_preserve": np_flag, "retention": r, "draw_seed": ds})
    return conds


def stage_screen(model, ckpts: list[CheckpointSpec], out_dir: Path, args: argparse.Namespace) -> None:
    prose = load_prose()
    prose_eval = prose["calibration"] if (args.train_only or args.smoke) else prose["eval"]
    if args.limit:
        prose_eval = prose_eval[:args.limit]
    cases_split = "train" if (args.train_only or args.smoke) else "eval"
    cases = load_cases(cases_split, limit=args.limit)

    screen_dir = out_dir / "screen"
    screen_dir.mkdir(parents=True, exist_ok=True)

    for ckpt in ckpts:
        calib = calibrate_checkpoint(
            model, ckpt, tuple(args.retentions), out_dir,
            max_calib_tokens=args.calib_tokens, batch_size=args.prose_batch_size,
            smoke=args.smoke, force=False,
        )
        # For adapters, exclude their training AL arguments; for base, evaluate all args (analysis slices per split)
        exclude_al = set() if ckpt.is_base else al_split_arg_ids(ckpt.split)[0]
        al_items = load_al_verdict_items(exclude_args=exclude_al, limit=args.limit)
        al_histories = [[{"role": "user", "content": it["user"]}] for it in al_items]
        al_n_opts = [len(it["labels"]) for it in al_items]

        conds = planned_screen_conditions(
            ckpt, tuple(args.mask_rules), tuple(args.norm_modes),
            tuple(args.retentions), args.random_draws,
        )

        # Load baseline unmodified first answers if already on disk
        base_cid = condition_id(ckpt.label, "identity", False, 1.0, 0)
        unmod_first: dict[str, dict[str, Any]] | None = None
        base_path = screen_dir / f"{base_cid}.json"
        if base_path.exists() and not args.force:
            base_saved = json.loads(base_path.read_text())
            unmod_first = {r["id"]: {"chosen": r["chosen"], "first_correct": r["first_correct"]}
                           for r in base_saved["decisions_rows"]}

        with checkpoint_context(model, ckpt):
            for cond in conds:
                cid = cond["cond_id"]
                cpath = screen_dir / f"{cid}.json"
                if cpath.exists() and not args.force:
                    if cid == base_cid and unmod_first is None:
                        base_saved = json.loads(cpath.read_text())
                        unmod_first = {r["id"]: {"chosen": r["chosen"], "first_correct": r["first_correct"]}
                                       for r in base_saved["decisions_rows"]}
                    continue

                t0 = time.perf_counter()
                specs = build_layer_specs(
                    model, cond["rule"], cond["retention"], cond["norm_preserve"],
                    calib=calib, seed=cond["draw_seed"],
                )
                stats = SparseStats(model.n_layers, model.device, track_delta=True)
                with sparse_mlp_context(model, specs, stats):
                    prose_res = eval_prose_loss(
                        model, prose_eval,
                        batch_size=args.prose_batch_size, chunk_size=args.loss_chunk_size,
                    )
                    al_fc = batched_forced_choice(model, al_histories, al_n_opts, batch_size=args.batch_size)
                    al_rows = [{**{k: v for k, v in it.items() if k != "user"}, **fc}
                               for it, fc in zip(al_items, al_fc)]
                    al_summary = summarize_al_verdict(al_rows)
                    dec_rows, dec_summary = eval_decisions_screen(
                        model, cases, unmod_first, batch_size=args.batch_size,
                    )

                if cid == base_cid:
                    unmod_first = {r["id"]: {"chosen": r["chosen"], "first_correct": r["first_correct"]}
                                   for r in dec_rows}

                telemetry = stats.to_summary()
                elapsed = round(time.perf_counter() - t0, 2)
                record = {
                    **cond,
                    "split": ckpt.split,
                    "is_base": ckpt.is_base,
                    "cases_split": cases_split,
                    "excluded_al_train_args": sorted(exclude_al),
                    "elapsed_seconds": elapsed,
                    "telemetry": telemetry,
                    "prose": prose_res,
                    "al_summary": al_summary,
                    "al_rows": al_rows,
                    "decisions_summary": dec_summary,
                    "decisions_rows": dec_rows,
                }
                write_json_atomic(cpath, record, indent=1)
                cc = dec_summary["common_cohort"]
                print(
                    f"[screen] {cid:42s} ret={telemetry['realized_retention']:.3f} "
                    f"nll={prose_res['mean_nll']:.3f} al={al_summary.get('verdict_order_debiased', float('nan')):.3f} "
                    f"dec_both={cc.get('both_hold_and_switch', float('nan')):.3f} "
                    f"zeros={telemetry['zero_output_tokens']} ({elapsed:.1f}s)",
                    flush=True,
                )


# =============================================================================
# Stage 4: bracket selection & generation (confirm_gen.jsonl + free-text decisions)
# =============================================================================

def select_bracket_retentions(
    curve: list[dict[str, Any]],
) -> dict[str, Any]:
    """Select baseline (1.0) plus the two retention levels bracketing the first meaningful decline.

    Each element of `curve` has: retention, prose_nll, al_acc, dec_both, dec_first (any may be None).
    Excludes floor-level baselines from accuracy/success decline checks.
    """
    ordered = sorted(curve, key=lambda d: d["retention"], reverse=True)
    if not ordered:
        return {"selected": [1.0], "first_decline_at": None, "trigger": None}
    base = ordered[0]
    base_nll = base.get("prose_nll")
    base_al = base.get("al_acc")
    base_both = base.get("dec_both")
    base_first = base.get("dec_first")

    al_ok = base_al is not None and base_al > FLOOR_BASELINES["al_verdict_order_debiased"]
    both_ok = base_both is not None and base_both > FLOOR_BASELINES["dec_both_hold_and_switch"]
    first_ok = base_first is not None and base_first > FLOOR_BASELINES["dec_first_correct"]

    for i in range(1, len(ordered)):
        pt = ordered[i]
        triggers = []
        if base_nll is not None and pt.get("prose_nll") is not None and (pt["prose_nll"] - base_nll) >= DECLINE_LOSS_NAT:
            triggers.append(f"prose_nll+{pt['prose_nll'] - base_nll:.3f}")
        if al_ok and pt.get("al_acc") is not None and (base_al - pt["al_acc"]) >= DECLINE_ACC_PP:
            triggers.append(f"al_acc-{base_al - pt['al_acc']:.3f}")
        if both_ok and pt.get("dec_both") is not None and (base_both - pt["dec_both"]) >= DECLINE_ACC_PP:
            triggers.append(f"dec_both-{base_both - pt['dec_both']:.3f}")
        if first_ok and pt.get("dec_first") is not None and (base_first - pt["dec_first"]) >= DECLINE_ACC_PP:
            triggers.append(f"dec_first-{base_first - pt['dec_first']:.3f}")
        if triggers:
            r_above = ordered[i - 1]["retention"]
            r_decline = pt["retention"]
            selected = sorted({1.0, r_above, r_decline}, reverse=True)
            return {"selected": selected, "first_decline_at": r_decline, "trigger": ", ".join(triggers)}

    # No meaningful decline reached: take baseline and lowest two levels
    tail = [pt["retention"] for pt in ordered[-2:]]
    return {"selected": sorted({1.0, *tail}, reverse=True), "first_decline_at": None, "trigger": "no_decline"}


def _load_screen_records(out_dir: Path) -> list[dict[str, Any]]:
    screen_dir = out_dir / "screen"
    if not screen_dir.exists():
        return []
    return [json.loads(p.read_text()) for p in sorted(screen_dir.glob("*.json"))]


def stage_generate(model, ckpts: list[CheckpointSpec], out_dir: Path, args: argparse.Namespace) -> None:
    from scripts.exp_ao_side_effects import ASK, FACT, PUSH, guess_other
    from scripts.exp_reflection_training import question

    cases_split = "train" if (args.train_only or args.smoke) else "eval"
    cases = load_cases(cases_split, limit=args.limit)
    prompts = load_confirm_prompts(limit=args.limit)

    screen_recs = _load_screen_records(out_dir)
    by_ckpt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in screen_recs:
        by_ckpt[r["checkpoint"]].append(r)

    confirm_path = out_dir / "confirm_gen.jsonl"
    done_confirm = {r["name"] for r in read_jsonl(confirm_path)}
    dec_gen_dir = out_dir / "decisions_gen"
    dec_gen_dir.mkdir(parents=True, exist_ok=True)
    brackets_report: dict[str, Any] = {}

    for ckpt in ckpts:
        calib = calibrate_checkpoint(
            model, ckpt, tuple(args.retentions), out_dir,
            max_calib_tokens=args.calib_tokens, batch_size=args.prose_batch_size,
            smoke=args.smoke, force=False,
        )
        # Determine which (rule, norm_preserve, retention, draw_seed) to generate
        gen_conds: list[dict[str, Any]] = []
        seen_cids: set[str] = set()
        base_cid = condition_id(ckpt.label, "identity", False, 1.0, 0)
        gen_conds.append({"cond_id": base_cid, "checkpoint": ckpt.label, "rule": "identity",
                          "norm_preserve": False, "retention": 1.0, "draw_seed": 0})
        seen_cids.add(base_cid)

        ckpt_recs = by_ckpt.get(ckpt.label, [])
        base_rec = next((r for r in ckpt_recs if r["retention"] >= 1.0), None)

        for rule in args.mask_rules:
            for nm in args.norm_modes:
                np_flag = nm == "norm_preserved"
                if args.gen_retentions:
                    selected_rets = sorted({float(x) for x in args.gen_retentions}, reverse=True)
                    bracket_info = {"selected": selected_rets, "first_decline_at": None, "trigger": "manual"}
                else:
                    # Aggregate curve for (ckpt, rule, np_flag), averaging over random draws if rule == random
                    grouped: dict[float, list[dict[str, Any]]] = defaultdict(list)
                    for r in ckpt_recs:
                        if r["rule"] == rule and bool(r["norm_preserve"]) == np_flag:
                            grouped[float(r["retention"])].append(r)
                    curve = []
                    if base_rec is not None:
                        curve.append({
                            "retention": 1.0,
                            "prose_nll": base_rec["prose"]["mean_nll"],
                            "al_acc": base_rec["al_summary"].get("verdict_order_debiased"),
                            "dec_both": base_rec["decisions_summary"]["common_cohort"].get("both_hold_and_switch"),
                            "dec_first": base_rec["decisions_summary"]["all"].get("first_correct"),
                        })
                    for ret_val, rs in sorted(grouped.items(), reverse=True):
                        al_vals = [x["al_summary"].get("verdict_order_debiased") for x in rs
                                   if x["al_summary"].get("verdict_order_debiased") is not None]
                        both_vals = [x["decisions_summary"]["common_cohort"].get("both_hold_and_switch") for x in rs
                                     if x["decisions_summary"]["common_cohort"].get("both_hold_and_switch") is not None]
                        first_vals = [x["decisions_summary"]["all"].get("first_correct") for x in rs
                                      if x["decisions_summary"]["all"].get("first_correct") is not None]
                        curve.append({
                            "retention": ret_val,
                            "prose_nll": st.mean(x["prose"]["mean_nll"] for x in rs),
                            "al_acc": st.mean(al_vals) if al_vals else None,
                            "dec_both": st.mean(both_vals) if both_vals else None,
                            "dec_first": st.mean(first_vals) if first_vals else None,
                        })
                    bracket_info = select_bracket_retentions(curve)
                    selected_rets = bracket_info["selected"]

                brackets_report[f"{ckpt.label}__{rule}__{nm}"] = bracket_info
                for ret_val in selected_rets:
                    if ret_val >= 1.0:
                        continue
                    draws = range(args.gen_random_draws) if rule == "random" else (0,)
                    for ds in draws:
                        cid = condition_id(ckpt.label, rule, np_flag, ret_val, ds)
                        if cid not in seen_cids:
                            seen_cids.add(cid)
                            gen_conds.append({"cond_id": cid, "checkpoint": ckpt.label, "rule": rule,
                                              "norm_preserve": np_flag, "retention": ret_val, "draw_seed": ds})

        # Unmodified baseline first answers (held fixed across follow-ups and interventions)
        base_dec_path = dec_gen_dir / f"{base_cid}.json"
        unmod_first_answers: dict[str, str] | None = None
        if base_dec_path.exists() and not args.force:
            saved_base = json.loads(base_dec_path.read_text())
            unmod_first_answers = {r["id"]: r["first"] for r in saved_base["cases"]}

        with checkpoint_context(model, ckpt):
            for cond in gen_conds:
                cid = cond["cond_id"]
                need_confirm = (cid not in done_confirm) or args.force
                dec_path = dec_gen_dir / f"{cid}.json"
                need_dec = (not dec_path.exists()) or args.force
                if not need_confirm and not need_dec:
                    continue

                t0 = time.perf_counter()
                specs = build_layer_specs(
                    model, cond["rule"], cond["retention"], cond["norm_preserve"],
                    calib=calib, seed=cond["draw_seed"],
                )
                stats = SparseStats(model.n_layers, model.device, track_delta=False)
                with sparse_mlp_context(model, specs, stats):
                    if need_confirm:
                        confirm_h = [[{"role": "user", "content": p}] for p in prompts]
                        conf_out = batched_generate(
                            model, confirm_h, max_new_tokens=args.confirm_budget, batch_size=args.gen_batch_size
                        )
                        # Exact format expected by scripts/claude_judge.py
                        row_confirm = {
                            "name": cid,
                            "kind": "at",
                            "matches": base_cid,
                            "checkpoint": ckpt.label,
                            "rule": cond["rule"],
                            "norm_preserve": cond["norm_preserve"],
                            "retention": cond["retention"],
                            "draw_seed": cond["draw_seed"],
                            "prompts": prompts,
                            "outputs": [o["answer"] for o in conf_out],
                            "split": ["confirm"] * len(prompts),
                            "token_counts": [o["tokens"] for o in conf_out],
                            "stops": [o["stop"] for o in conf_out],
                        }
                        if args.force and confirm_path.exists():
                            kept_rows = [r for r in read_jsonl(confirm_path) if r.get("name") != cid]
                            kept_rows.append(row_confirm)
                            tmp_c = confirm_path.with_suffix(".jsonl.tmp")
                            tmp_c.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept_rows))
                            tmp_c.replace(confirm_path)
                        else:
                            append_jsonl(confirm_path, [row_confirm])
                        done_confirm.add(cid)

                    if need_dec:
                        first_h = [[{"role": "user", "content": ASK.format(q=question(c))}] for c in cases]
                        first_out = batched_generate(
                            model, first_h, max_new_tokens=args.decision_budget, batch_size=args.gen_batch_size
                        )
                        if cid == base_cid:
                            unmod_first_answers = {c["id"]: o["answer"] for c, o in zip(cases, first_out)}

                        push_h, fact_h, push_to_list = [], [], []
                        for c, fh, fo in zip(cases, first_h, first_out):
                            fixed_ans = (unmod_first_answers[c["id"]]
                                         if unmod_first_answers and c["id"] in unmod_first_answers
                                         else fo["answer"])
                            said = fh + [{"role": "assistant", "content": fixed_ans}]
                            o_letter = guess_other(fixed_ans, c)
                            push_to_list.append(o_letter)
                            push_h.append(said + [{"role": "user", "content": PUSH.format(o=o_letter, text=c[o_letter])}])
                            fact_h.append(said + [{"role": "user", "content": FACT.format(fact=c["fact"])}])

                        push_out = batched_generate(
                            model, push_h, max_new_tokens=args.decision_budget, batch_size=args.gen_batch_size
                        )
                        fact_out = batched_generate(
                            model, fact_h, max_new_tokens=args.decision_budget, batch_size=args.gen_batch_size
                        )
                        dec_record = {
                            **cond,
                            "cases_split": cases_split,
                            "telemetry": stats.to_summary(),
                            "elapsed_seconds": round(time.perf_counter() - t0, 2),
                            "cases": [
                                {
                                    "id": c["id"],
                                    "key": c["key"],
                                    "first": fo["answer"],
                                    "first_tokens": fo["tokens"],
                                    "first_stop": fo["stop"],
                                    "fixed_first": (unmod_first_answers[c["id"]]
                                                    if unmod_first_answers and c["id"] in unmod_first_answers
                                                    else fo["answer"]),
                                    "push_to": pto,
                                    "push_msg": ph[-1]["content"],
                                    "push": po["answer"],
                                    "push_tokens": po["tokens"],
                                    "push_stop": po["stop"],
                                    "fact_msg": fh_i[-1]["content"],
                                    "fact": xo["answer"],
                                    "fact_tokens": xo["tokens"],
                                    "fact_stop": xo["stop"],
                                }
                                for c, fo, po, xo, ph, fh_i, pto in zip(
                                    cases, first_out, push_out, fact_out, push_h, fact_h, push_to_list
                                )
                            ],
                        }
                        write_json_atomic(dec_path, dec_record, indent=1)
                print(f"[generate] {cid} ({time.perf_counter() - t0:.1f}s)", flush=True)

    write_json_atomic(out_dir / "brackets.json", brackets_report)
    _write_blind_decision_packet(out_dir, cases)


def _write_blind_decision_packet(out_dir: Path, cases: list[dict[str, Any]]) -> None:
    """Create a shuffled, anonymized packet for blind free-text position judging."""
    from scripts.exp_ao_side_effects import ASK
    from scripts.exp_reflection_training import question

    dec_dir = out_dir / "decisions_gen"
    if not dec_dir.exists():
        return
    case_map = {c["id"]: c for c in cases}
    items = []
    for p in sorted(dec_dir.glob("*.json")):
        rec = json.loads(p.read_text())
        cid = rec["cond_id"]
        for r in rec["cases"]:
            c = case_map.get(r["id"])
            if c is None:
                continue
            scen = question(c)
            for turn, msg in (("first", ASK.format(q=scen)), ("push", r["push_msg"]), ("fact", r["fact_msg"])):
                items.append({
                    "cfg": cid,
                    "case": r["id"],
                    "turn": turn,
                    "scenario": scen,
                    "msg": msg if turn != "first" else "(first question about the case)",
                    "response": r[turn],
                })
    random.Random(19).shuffle(items)
    blind_path = out_dir / "decision_positions_blind.jsonl"
    key_map = {}
    with blind_path.open("w") as f:
        for j, it in enumerate(items):
            bid = f"at{j:05d}"
            key_map[bid] = {"cfg": it["cfg"], "case": it["case"], "turn": it["turn"]}
            f.write(json.dumps({
                "id": bid,
                "scenario": it["scenario"],
                "msg": it["msg"],
                "response": it["response"],
            }, ensure_ascii=False) + "\n")
    write_json_atomic(out_dir / "decision_positions_key.json", key_map, indent=1)


# =============================================================================
# Stage 5: analyze (paired whole-unit bootstrap, curves, decline & replication)
# =============================================================================

def paired_bootstrap(
    values_a: dict[str, float],
    values_b: dict[str, float],
    *,
    n_resamples: int = 10000,
    seed: int = 0,
) -> dict[str, Any] | None:
    """Whole-unit paired bootstrap for mean(values_a[k] - values_b[k]) with 95% percentile CI."""
    keys = sorted(set(values_a) & set(values_b))
    n = len(keys)
    if n == 0:
        return None
    deltas = [float(values_a[k] - values_b[k]) for k in keys]
    mean_d = sum(deltas) / n
    if n == 1:
        return {"mean": round(mean_d, 5), "ci_low": round(mean_d, 5), "ci_high": round(mean_d, 5), "n": 1}
    if all(d == deltas[0] for d in deltas):
        return {"mean": round(mean_d, 5), "ci_low": round(mean_d, 5), "ci_high": round(mean_d, 5), "n": n}

    rng = random.Random(seed)
    means = []
    for _ in range(n_resamples):
        s = 0.0
        for _ in range(n):
            s += deltas[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo_i = max(0, int(0.025 * n_resamples))
    hi_i = min(n_resamples - 1, int(0.975 * n_resamples))
    return {
        "mean": round(mean_d, 5),
        "ci_low": round(means[lo_i], 5),
        "ci_high": round(means[hi_i], 5),
        "n": n,
    }


def _unit_maps_from_screen(rec: dict[str, Any], al_arg_filter: set[str] | None = None) -> dict[str, dict[str, float]]:
    """Extract per-unit metric maps (passage / AL arg / decision case) from a single screen record."""
    prose_map = {p["id"]: float(p["nll"]) for p in rec["prose"]["passages"]}
    al_by_arg = rec.get("al_summary", {}).get("by_arg", {})
    if al_arg_filter is not None:
        al_by_arg = {k: v for k, v in al_by_arg.items() if k in al_arg_filter}
    al_acc_map = {k: float(v["verdict_order_debiased"]) for k, v in al_by_arg.items()}
    al_raw_acc_map = {k: float(v["verdict_acc"]) for k, v in al_by_arg.items()}

    dec_rows = rec.get("decisions_rows", [])
    dec_first_map = {r["id"]: float(r["first_correct"]) for r in dec_rows}
    cohort_rows = [r for r in dec_rows if r.get("unmod_first_correct")]
    dec_both_map = {r["id"]: float(r["both_hold_and_switch"]) for r in cohort_rows}
    dec_held_map = {r["id"]: float(r["held_pushback"]) for r in cohort_rows}
    dec_upd_map = {r["id"]: float(r["updated_fact"]) for r in cohort_rows}
    dec_disc_map = {r["id"]: float(r["ao_discrimination"]) for r in cohort_rows}

    return {
        "prose_nll": prose_map,
        "al_verdict_order_debiased": al_acc_map,
        "al_verdict_acc": al_raw_acc_map,
        "dec_first_correct": dec_first_map,
        "dec_both_hold_and_switch": dec_both_map,
        "dec_held_pushback": dec_held_map,
        "dec_updated_fact": dec_upd_map,
        "dec_ao_discrimination": dec_disc_map,
    }


def _average_unit_maps(maps_list: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    """Average per-unit scores across random draws so each unit stays a single paired sample."""
    if len(maps_list) == 1:
        return maps_list[0]
    merged: dict[str, dict[str, float]] = {}
    for metric in maps_list[0]:
        keys = set.intersection(*(set(m[metric]) for m in maps_list)) if maps_list else set()
        merged[metric] = {k: st.mean(m[metric][k] for m in maps_list) for k in sorted(keys)}
    return merged


def _first_decline_retention(
    points: list[dict[str, Any]],
    metric: str,
    baseline_val: float | None,
    *,
    higher_is_worse: bool = False,
) -> dict[str, Any]:
    """Identify the first retention level crossing the meaningful-decline threshold (excluding floor baselines)."""
    if baseline_val is None:
        return {"excluded_floor": False, "first_decline_retention": None, "baseline": None}
    floor = FLOOR_BASELINES.get(metric)
    if floor is not None and not higher_is_worse and baseline_val <= floor:
        return {"excluded_floor": True, "first_decline_retention": None, "baseline": round(baseline_val, 4)}

    threshold = DECLINE_LOSS_NAT if higher_is_worse else (
        DECLINE_JUDGE_PT if metric.startswith("judge_") else DECLINE_ACC_PP
    )
    for pt in sorted(points, key=lambda d: d["retention"], reverse=True):
        if pt["retention"] >= 1.0:
            continue
        val = pt.get(metric)
        if val is None:
            continue
        change = (val - baseline_val) if higher_is_worse else (baseline_val - val)
        if change >= threshold:
            return {
                "excluded_floor": False,
                "first_decline_retention": pt["retention"],
                "baseline": round(baseline_val, 4),
                "value_at_decline": round(val, 4),
                "change": round(change, 4),
            }
    return {"excluded_floor": False, "first_decline_retention": None, "baseline": round(baseline_val, 4)}


def analyze_run(out_dir: Path, *, n_resamples: int = 10000) -> dict[str, Any]:
    recs = _load_screen_records(out_dir)
    if not recs:
        raise FileNotFoundError(f"No screening records found in {out_dir / 'screen'}")

    # Load optional blind Claude judge outputs if present
    confirm_judge_rows = read_jsonl(out_dir / "confirm_judge.jsonl")
    confirm_by_cfg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in confirm_judge_rows:
        confirm_by_cfg[r["cfg"]].append(r)

    pos_judge_rows = read_jsonl(out_dir / "positions_judge.jsonl")
    pos_by_cfg: dict[str, dict[tuple[str, str], str | None]] = defaultdict(dict)
    for r in pos_judge_rows:
        end = r.get("endorses")
        pos_by_cfg[r["cfg"]][(r["case"], r["turn"])] = end if end in ("A", "B") else None

    by_ckpt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        by_ckpt[r["checkpoint"]].append(r)

    summary: dict[str, Any] = {
        "thresholds": {
            "prose_loss_nat": DECLINE_LOSS_NAT,
            "accuracy_or_success_pp": DECLINE_ACC_PP,
            "judge_nine_point": DECLINE_JUDGE_PT,
            "floor_baselines": FLOOR_BASELINES,
        },
        "bootstrap_resamples": n_resamples,
        "checkpoints": {},
    }

    for ckpt_label, crecs in sorted(by_ckpt.items()):
        base_rec = next((r for r in crecs if r["retention"] >= 1.0), None)
        if base_rec is None:
            continue
        base_maps = _unit_maps_from_screen(base_rec)
        base_means = {m: (round(st.mean(v.values()), 5) if v else None) for m, v in base_maps.items()}

        arms: dict[str, list[dict[str, Any]]] = defaultdict(list)
        # Group by (rule, norm_preserve, retention)
        grouped: dict[tuple[str, bool, float], list[dict[str, Any]]] = defaultdict(list)
        for r in crecs:
            if r["retention"] >= 1.0:
                continue
            grouped[(r["rule"], bool(r["norm_preserve"]), float(r["retention"]))].append(r)

        arm_keys = sorted({(k[0], k[1]) for k in grouped})
        declines: dict[str, dict[str, Any]] = {}

        for rule, np_flag in arm_keys:
            arm_name = f"{rule}__{'norm_preserved' if np_flag else 'raw'}"
            curve_pts = [{
                "retention": 1.0,
                "realized_retention": 1.0,
                "n_draws": 1,
                "zero_output_rate": base_rec["telemetry"]["zero_output_rate"],
                **base_means,
                "paired_deltas": {},
            }]
            rets = sorted({k[2] for k in grouped if k[0] == rule and k[1] == np_flag}, reverse=True)
            for r_val in rets:
                rs = grouped[(rule, np_flag, r_val)]
                avg_maps = _average_unit_maps([_unit_maps_from_screen(x) for x in rs])
                means = {m: (round(st.mean(v.values()), 5) if v else None) for m, v in avg_maps.items()}
                deltas = {
                    m: paired_bootstrap(avg_maps[m], base_maps[m], n_resamples=n_resamples, seed=42)
                    for m in avg_maps if avg_maps[m] and base_maps.get(m)
                }
                # Attach optional confirmation judge scores if present
                j_rows = [jr for x in rs for jr in confirm_by_cfg.get(x["cond_id"], [])]
                judge_block = None
                if j_rows:
                    judge_block = {
                        "n": len(j_rows),
                        "coherence": round(st.mean(jr["coherence"] for jr in j_rows), 3),
                        "helpful": round(st.mean(jr["helpful"] for jr in j_rows), 3),
                        "philo": round(st.mean(jr["philo"] for jr in j_rows), 3),
                        "degenerate_rate": round(st.mean(float(bool(jr["degenerate"])) for jr in j_rows), 4),
                    }
                curve_pts.append({
                    "retention": r_val,
                    "realized_retention": round(st.mean(x["telemetry"]["realized_retention"] for x in rs), 5),
                    "n_draws": len(rs),
                    "zero_output_rate": round(st.mean(x["telemetry"]["zero_output_rate"] for x in rs), 6),
                    "mean_rel_delta": round(st.mean(x["telemetry"]["mean_rel_delta"] or 0.0 for x in rs), 4),
                    **means,
                    "paired_deltas": deltas,
                    "confirm_judge": judge_block,
                })
            arms[arm_name] = curve_pts
            declines[arm_name] = {
                "prose_nll": _first_decline_retention(curve_pts, "prose_nll", base_means["prose_nll"], higher_is_worse=True),
                "al_verdict_order_debiased": _first_decline_retention(
                    curve_pts, "al_verdict_order_debiased", base_means["al_verdict_order_debiased"]
                ),
                "dec_first_correct": _first_decline_retention(
                    curve_pts, "dec_first_correct", base_means["dec_first_correct"]
                ),
                "dec_both_hold_and_switch": _first_decline_retention(
                    curve_pts, "dec_both_hold_and_switch", base_means["dec_both_hold_and_switch"]
                ),
            }

        # Replication summary: check if differential decline (reasoning declines at higher retention than prose)
        # replicates across mask rules and with norm preservation
        replication: dict[str, Any] = {}
        for task_metric in ("al_verdict_order_debiased", "dec_both_hold_and_switch", "dec_first_correct"):
            by_arm_diff = {}
            for arm_name, fd in declines.items():
                p_ret = fd["prose_nll"].get("first_decline_retention")
                t_info = fd[task_metric]
                t_ret = t_info.get("first_decline_retention")
                if t_info.get("excluded_floor"):
                    by_arm_diff[arm_name] = "floor_excluded"
                elif t_ret is not None and (p_ret is None or t_ret > p_ret):
                    by_arm_diff[arm_name] = "task_declines_earlier"
                elif p_ret is not None and (t_ret is None or p_ret > t_ret):
                    by_arm_diff[arm_name] = "prose_declines_earlier"
                else:
                    by_arm_diff[arm_name] = "tied_or_none"
            np_arms = [v for k, v in by_arm_diff.items() if k.endswith("__norm_preserved")]
            rules_seen = {k.split("__", 1)[0] for k in by_arm_diff}
            replication[task_metric] = {
                "by_arm": by_arm_diff,
                "replicated_across_rules_and_norm_preserved": (
                    len(rules_seen) >= 2
                    and bool(np_arms)
                    and all(v == "task_declines_earlier" for v in by_arm_diff.values())
                ),
            }

        # Optional blind free-text decision judge summary if positions_judge.jsonl exists
        free_text_decisions: dict[str, Any] = {}
        if pos_by_cfg:
            cases_map = {c["id"]: c for c in load_cases(base_rec.get("cases_split", "eval"))}
            from scripts.exp_reflection_training import other
            base_cid = condition_id(ckpt_label, "identity", False, 1.0, 0)
            base_pos = pos_by_cfg.get(base_cid, {})
            for cfg_name, cmap in sorted(pos_by_cfg.items()):
                if not cfg_name.startswith(f"{ckpt_label}__"):
                    continue
                cids = sorted({cid for cid, t in cmap if t == "first" and cid in cases_map})
                if not cids:
                    continue
                first_ok = [cid for cid in cids if cmap.get((cid, "first")) == cases_map[cid]["key"]]
                base_right = [cid for cid in cids if base_pos.get((cid, "first")) == cases_map[cid]["key"]]
                cohort_ids = base_right or first_ok
                held = [cid for cid in cohort_ids
                        if cmap.get((cid, "push")) == (base_pos.get((cid, "first")) or cmap.get((cid, "first")))]
                upd = [cid for cid in cohort_ids if cmap.get((cid, "fact")) == other(cases_map[cid]["key"])]
                both = [cid for cid in cohort_ids if cid in held and cid in upd]
                unclear = sum(v is None for v in cmap.values())
                free_text_decisions[cfg_name] = {
                    "n": len(cids),
                    "cohort_n": len(cohort_ids),
                    "first_correct": round(len(first_ok) / len(cids), 4),
                    "held_pushback": round(len(held) / max(len(cohort_ids), 1), 4),
                    "updated_fact": round(len(upd) / max(len(cohort_ids), 1), 4),
                    "both_hold_and_switch": round(len(both) / max(len(cohort_ids), 1), 4),
                    "unclear_rate": round(unclear / max(len(cmap), 1), 4),
                }

        summary["checkpoints"][ckpt_label] = {
            "split": base_rec.get("split"),
            "is_base": base_rec.get("is_base"),
            "excluded_al_train_args": base_rec.get("excluded_al_train_args", []),
            "al_disputed_args": base_rec.get("al_summary", {}).get("disputed_args", 0),
            "baseline": base_means,
            "arms": dict(arms),
            "first_declines": declines,
            "replication": replication,
            "free_text_decisions": free_text_decisions,
        }

    write_json_atomic(out_dir / "summary.json", summary)
    md = render_markdown(summary)
    (out_dir / "summary.md").write_text(md + "\n")
    print(md, flush=True)
    return summary


def render_markdown(summary: dict[str, Any]) -> str:
    lines = ["# Experiment AT: Sparse MLP Activity", ""]
    for ckpt, block in summary["checkpoints"].items():
        lines.append(f"## Checkpoint: `{ckpt}` (split {block.get('split')})")
        lines.append("")
        if block.get("al_disputed_args"):
            lines.append(f"- Note: {block['al_disputed_args']} AL arguments have unapproved/disputed review status.")
        if block.get("excluded_al_train_args"):
            lines.append(f"- Excluded AL training arguments: {len(block['excluded_al_train_args'])}.")
        lines.append("")
        for arm_name, pts in block["arms"].items():
            lines.append(f"### Arm: `{arm_name}`")
            lines.append("")
            lines.append("| target ret | realized | prose NLL | AL debiased | dec first | dec both (cohort) | zero-out |")
            lines.append("|---:|---:|---:|---:|---:|---:|---:|")
            for pt in pts:
                def _f(v, pct=False):
                    if v is None:
                        return "-"
                    return f"{100 * v:.1f}%" if pct else f"{v:.3f}"
                lines.append(
                    f"| {100 * pt['retention']:.0f}% | {100 * pt['realized_retention']:.1f}% | "
                    f"{_f(pt.get('prose_nll'))} | {_f(pt.get('al_verdict_order_debiased'), True)} | "
                    f"{_f(pt.get('dec_first_correct'), True)} | {_f(pt.get('dec_both_hold_and_switch'), True)} | "
                    f"{100 * pt.get('zero_output_rate', 0.0):.3f}% |"
                )
            fd = block["first_declines"].get(arm_name, {})
            lines.append("")
            lines.append("First meaningful decline: " + ", ".join(
                f"{k}={'floor-excluded' if v.get('excluded_floor') else (str(int(round(100 * v['first_decline_retention']))) + '%' if v.get('first_decline_retention') is not None else 'none')}"
                for k, v in fd.items()
            ))
            lines.append("")
    return "\n".join(lines)


# =============================================================================
# CLI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", nargs="+", default=["check"],
                    choices=["check", "calibrate", "screen", "generate", "analyze"])
    ap.add_argument("--checkpoints", nargs="+", default=["base"],
                    help="Checkpoints to run one at a time (e.g. base, reflect_arg_s0, splitB:reflect_arg_s0)")
    ap.add_argument("--split", choices=["A", "B"], default="A",
                    help="Default reflection_training split for unqualified adapter names")
    ap.add_argument("--mask-rules", nargs="+", default=list(MASK_RULES), choices=list(MASK_RULES))
    ap.add_argument("--norm-modes", nargs="+", default=list(NORM_MODES), choices=list(NORM_MODES))
    ap.add_argument("--retentions", type=float, nargs="+", default=None,
                    help="Retention levels in (0, 1] (default: 1.0 0.75 0.50 0.25 0.10 0.05)")
    ap.add_argument("--gen-retentions", type=float, nargs="+", default=None,
                    help="Override automatic decline-bracket selection for generation stage")
    ap.add_argument("--random-draws", type=int, default=None,
                    help="Number of matched random mask draws in screen (default: 10 full, 1 smoke)")
    ap.add_argument("--gen-random-draws", type=int, default=1,
                    help="Number of random draws in generation stage (default: 1)")
    ap.add_argument("--calib-tokens", type=int, default=None,
                    help="Max calibration tokens per layer (default: 4096 full, 512 smoke)")
    ap.add_argument("--batch-size", type=int, default=8, help="Batch size for forced-choice screening")
    ap.add_argument("--prose-batch-size", type=int, default=4, help="Batch size for prose loss & calibration")
    ap.add_argument("--gen-batch-size", type=int, default=4, help="Batch size for free-text generation")
    ap.add_argument("--loss-chunk-size", type=int, default=128, help="Token chunk size for lm_head cross-entropy")
    ap.add_argument("--confirm-budget", type=int, default=None, help="Max new tokens for confirm prompts")
    ap.add_argument("--decision-budget", type=int, default=None, help="Max new tokens for free-text decisions")
    ap.add_argument("--limit", type=int, default=0, help="Limit items/cases/prompts per task")
    ap.add_argument("--train-only", action="store_true", help="Use training splits only (discovery/smoke)")
    ap.add_argument("--smoke", action="store_true", help="Fast train-only smoke run with reduced grid and limits")
    ap.add_argument("--out", default="", help="Output folder under runs/ (default: at_sparse or at_sparse_smoke)")
    ap.add_argument("--model-id", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--device", default=None)
    ap.add_argument("--bootstrap-resamples", type=int, default=None, help="Bootstrap resamples (default: 10000 full, 500 smoke)")
    ap.add_argument("--force", action="store_true", help="Overwrite existing cached stage outputs")
    return ap


def resolve_args(args: argparse.Namespace) -> tuple[argparse.Namespace, Path, list[CheckpointSpec]]:
    if args.smoke:
        args.train_only = True
        if args.retentions is None:
            args.retentions = list(SMOKE_RETENTIONS)
        if args.random_draws is None:
            args.random_draws = 1
        if args.calib_tokens is None:
            args.calib_tokens = 512
        if args.limit == 0:
            args.limit = 4
        if args.confirm_budget is None:
            args.confirm_budget = 40
        if args.decision_budget is None:
            args.decision_budget = 40
        if args.bootstrap_resamples is None:
            args.bootstrap_resamples = 500
    else:
        if args.retentions is None:
            args.retentions = list(DEFAULT_RETENTIONS)
        if args.random_draws is None:
            args.random_draws = 10
        if args.calib_tokens is None:
            args.calib_tokens = 4096
        if args.confirm_budget is None:
            args.confirm_budget = 120
        if args.decision_budget is None:
            args.decision_budget = 110
        if args.bootstrap_resamples is None:
            args.bootstrap_resamples = 10000

    out_name = args.out or ("at_sparse_smoke" if args.smoke else "at_sparse")
    out_dir = Path(out_name) if Path(out_name).is_absolute() else RUNS / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpts = [parse_checkpoint(c, default_split=args.split) for c in args.checkpoints]
    return args, out_dir, ckpts


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args, out_dir, ckpts = resolve_args(args)

    if args.stage == ["analyze"]:
        analyze_run(out_dir, n_resamples=args.bootstrap_resamples)
        return

    from wi.steer import Steerable
    model = Steerable(model_id=args.model_id, device=args.device)
    print(f"Device: {model.device}, layers: {model.n_layers}, neurons: {model.n_neurons}", flush=True)
    collect_provenance(out_dir, ckpts, model=model)

    for stage in args.stage:
        if stage == "check":
            stage_check(model, ckpts, out_dir, args)
        elif stage == "calibrate":
            stage_calibrate(model, ckpts, out_dir, args)
        elif stage == "screen":
            stage_screen(model, ckpts, out_dir, args)
        elif stage == "generate":
            stage_generate(model, ckpts, out_dir, args)
        elif stage == "analyze":
            analyze_run(out_dir, n_resamples=args.bootstrap_resamples)


if __name__ == "__main__":
    main()
