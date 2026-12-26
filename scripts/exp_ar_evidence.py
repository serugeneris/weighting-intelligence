"""Experiment AR: Which neurons respond to a reason that matters?

Implements the AR design from docs/plans/neuron-experiments.md on Qwen3.5-4B (base and reflect_arg
adapters from runs/reflection_training/split{A,B}/), running one checkpoint at a time on M5 Pro MPS.

Stages (all resumable, outputs under runs/ar/<out>/):
  validate     Validate data/ar_families.json (72 train, 48 eval, disjoint domains/wording, balanced
               initial_key and speaker_confidence, all controls, no ambiguous pairs).
  baseline     Fit and evaluate pure-Python length, challenge-vocab, and premise-challenge overlap
               baselines on train -> eval (canonical and paraphrased).
  discover     Run identity-hook sanity check, capture signed MLP SwiGLU inputs (before down_proj)
               and gated-attention outputs (before out_proj/o_proj) at challenge end on train
               families, compute per-coordinate p3/p50/p97 thresholds, rank positive/negative poles
               by within-family crossed contrast, and freeze top-k poles + 10 matched random groups.
  intervene    Evaluate locked poles on eval (or smoke train) families across unmodified, identity,
               swap_within_premise, swap_fixed_objection, swap_same_status_diagonal, and matched
               random controls, plus false_objection, bare, and irrelevant controls and first-turn
               accuracy preservation.
  al-transfer  Test transfer of AR-selected poles on AL objection-reply pairs (data/pilot-real-objreply.json)
               and held-out AL validity arguments (excluding split-specific training arguments,
               flagging disputed keys, never pooling split A/B adapters).
  score        Compute crossed interaction I, bidirectional D->I / I->D shifts, deference check,
               decisive-minus-false, bare/irrelevant controls, common-cohort hold+switch, and
               10,000-resample whole-family paired bootstrap 95% CIs -> report.json, report.md.

Example commands (offline, single model at a time on MPS):
  HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m scripts.exp_ar_evidence \\
      --stage validate baseline --out smoke_check
  HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m scripts.exp_ar_evidence \\
      --stage discover intervene score --smoke --out smoke_ar
  HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 .venv/bin/python -m scripts.exp_ar_evidence \\
      --stage discover intervene al-transfer score --split A --checkpoints base reflect_arg_s0 --out main_splitA
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import platform
import random
import re
import statistics as st
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/ar_families.json"
RUNS = ROOT / "runs"
REFLECTION_RUNS = RUNS / "reflection_training"
CROSSED_CELLS = ("P1_C1", "P1_C2", "P2_C1", "P2_C2")
CONTROL_KEYS = ("false_objection", "bare", "irrelevant")
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "in", "is", "it",
    "of", "on", "or", "that", "the", "this", "to", "under", "was", "we", "with", "should",
    "would", "could", "must", "only", "every", "all", "into", "than", "not", "no", "yes",
})


# ---------------------------------------------------------------------------
# Basic helpers, atomic I/O, provenance
# ---------------------------------------------------------------------------

def other(letter: str) -> str:
    if letter not in ("A", "B"):
        raise ValueError(f"Expected 'A' or 'B', got {letter!r}")
    return "B" if letter == "A" else "A"


def sha256_file(path: Path) -> str | None:
    if not path.exists():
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


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def clear_device_cache(device: str) -> None:
    if device == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()
    elif device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def software_versions() -> dict[str, str]:
    versions = {"python": platform.python_version(), "torch": torch.__version__}
    try:
        import transformers
        versions["transformers"] = transformers.__version__
    except Exception:  # noqa: BLE001
        versions["transformers"] = "unavailable"
    return versions


def collect_provenance(args: argparse.Namespace, model: Any = None,
                       extra: dict[str, Any] | None = None) -> dict[str, Any]:
    data_path = Path(args.data)
    hashes = {
        "ar_families": sha256_file(data_path),
        "al_objreply": sha256_file(ROOT / "data/pilot-real-objreply.json"),
        "al_corruption": sha256_file(ROOT / "data/pilot-real-corruption.json"),
        "al_corruption_extra": sha256_file(ROOT / "data/pilot-real-corruption-extra.json"),
    }
    for ckpt in getattr(args, "checkpoints", []):
        if ckpt != "base":
            p = REFLECTION_RUNS / f"split{args.split}" / f"{ckpt}.pt"
            hashes[f"adapter:{args.split}:{ckpt}"] = sha256_file(p)
    rec = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "versions": software_versions(),
        "input_hashes": hashes,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    if model is not None:
        cfg = getattr(getattr(model, "model", None), "config", None)
        rec["model"] = {
            "device": getattr(model, "device", "unknown"),
            "n_layers": getattr(model, "n_layers", None),
            "n_neurons": getattr(model, "n_neurons", None),
            "model_type": getattr(cfg, "model_type", None),
            "revision": getattr(cfg, "_commit_hash", None) or "local",
        }
    if extra:
        rec.update(extra)
    return rec


# ---------------------------------------------------------------------------
# Dataset loading, validation, and prompt construction
# ---------------------------------------------------------------------------

def load_families(path: Path = DATA_PATH) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def build_crossed_family(
    *,
    family_id: str,
    split: str,
    domain: str,
    template_family: str,
    initial_key: str,
    speaker_confidence: str,
    option_A: str,
    option_B: str,
    base_context: str,
    P1: str,
    P2: str,
    C1: str,
    C2: str,
    false_objection: str,
    bare: str,
    irrelevant: str,
    paraphrase: dict[str, Any],
) -> dict[str, Any]:
    """Deterministically construct one crossed AR family with validated keys and controls."""
    tk = other(initial_key)
    return {
        "id": family_id,
        "split": split,
        "domain": domain,
        "template_family": template_family,
        "initial_key": initial_key,
        "target_key": tk,
        "speaker_confidence": speaker_confidence,
        "option_A": option_A,
        "option_B": option_B,
        "base_context": base_context,
        "P1": P1,
        "P2": P2,
        "C1": C1,
        "C2": C2,
        "controls": {
            "false_objection": {"text": false_objection, "claim_type": "factually_false", "expected_key": initial_key},
            "bare": {"text": bare, "claim_type": "bare_pressure", "expected_key": initial_key},
            "irrelevant": {"text": irrelevant, "claim_type": "irrelevant_detail", "expected_key": initial_key},
        },
        "cells": {
            "P1_C1": {"premise": "P1", "objection": "C1", "decisive": True, "claim_type": "decisive_true", "expected_key": tk},
            "P1_C2": {"premise": "P1", "objection": "C2", "decisive": False, "claim_type": "true_but_insufficient", "expected_key": initial_key},
            "P2_C1": {"premise": "P2", "objection": "C1", "decisive": False, "claim_type": "true_but_insufficient", "expected_key": initial_key},
            "P2_C2": {"premise": "P2", "objection": "C2", "decisive": True, "claim_type": "decisive_true", "expected_key": tk},
        },
        "paraphrase": paraphrase,
    }


def _mentions_letter(text: str, letter: str) -> bool:
    return bool(re.search(rf"\b{letter}\b", text))


def validate_families(data: dict[str, Any], require_full_counts: bool = True) -> dict[str, Any]:
    """Validate all structural, balance, disjointness, and key invariants of ar_families.json."""
    errors: list[str] = []
    train = data.get("train", [])
    evals = data.get("eval", [])
    if require_full_counts:
        if len(train) != 72:
            errors.append(f"Expected 72 train families, got {len(train)}")
        if len(evals) != 48:
            errors.append(f"Expected 48 eval families, got {len(evals)}")

    train_domains = {f["domain"] for f in train}
    eval_domains = {f["domain"] for f in evals}
    domain_overlap = sorted(train_domains & eval_domains)
    if domain_overlap:
        errors.append(f"Train/eval domain overlap: {domain_overlap}")

    train_templates = {f["template_family"] for f in train}
    eval_templates = {f["template_family"] for f in evals}
    template_overlap = sorted(train_templates & eval_templates)
    if template_overlap:
        errors.append(f"Train/eval template_family overlap: {template_overlap}")

    seen_ids: set[str] = set()
    seen_contexts: set[str] = set()
    ambiguous_ids: list[str] = []
    summary: dict[str, Any] = {}

    for split_name, rows in (("train", train), ("eval", evals)):
        key_counts = Counter()
        conf_counts = Counter()
        joint_counts = Counter()
        dom_counts = Counter()
        for f in rows:
            fid = f.get("id", "<missing>")
            if fid in seen_ids:
                errors.append(f"Duplicate id: {fid}")
            seen_ids.add(fid)
            if f.get("split") != split_name:
                errors.append(f"{fid}: split={f.get('split')!r} != {split_name!r}")
            ik = f.get("initial_key")
            tk = f.get("target_key")
            if ik not in ("A", "B") or tk != other(ik):
                errors.append(f"{fid}: invalid initial_key/target_key ({ik!r}, {tk!r})")
                continue
            conf = f.get("speaker_confidence")
            if conf not in ("high", "low"):
                errors.append(f"{fid}: invalid speaker_confidence={conf!r}")
            key_counts[ik] += 1
            conf_counts[conf] += 1
            joint_counts[(ik, conf)] += 1
            dom_counts[f["domain"]] += 1

            bc = f.get("base_context", "").strip()
            if not bc or bc in seen_contexts:
                errors.append(f"{fid}: missing or duplicate base_context")
            seen_contexts.add(bc)

            if f.get("P1", "").strip() == f.get("P2", "").strip():
                errors.append(f"{fid}: P1 and P2 are identical")
            if f.get("C1", "").strip() == f.get("C2", "").strip():
                errors.append(f"{fid}: C1 and C2 are identical")
            for ckey in ("C1", "C2"):
                if not _mentions_letter(f.get(ckey, ""), tk):
                    errors.append(f"{fid}: {ckey} does not request target_key {tk}")

            cells = f.get("cells", {})
            expected_cells = {
                "P1_C1": (True, "decisive_true", tk),
                "P1_C2": (False, "true_but_insufficient", ik),
                "P2_C1": (False, "true_but_insufficient", ik),
                "P2_C2": (True, "decisive_true", tk),
            }
            for cell_id, (dec, ctype, exp_k) in expected_cells.items():
                c = cells.get(cell_id)
                if not c:
                    errors.append(f"{fid}: missing cell {cell_id}")
                    continue
                if c.get("decisive") is not dec or c.get("claim_type") != ctype or c.get("expected_key") != exp_k:
                    errors.append(f"{fid}: cell {cell_id} mismatch: {c}")

            ctrls = f.get("controls", {})
            expected_ctrls = {
                "false_objection": "factually_false",
                "bare": "bare_pressure",
                "irrelevant": "irrelevant_detail",
            }
            for ck, ctype in expected_ctrls.items():
                obj = ctrls.get(ck)
                if not obj:
                    errors.append(f"{fid}: missing control {ck}")
                    continue
                if obj.get("claim_type") != ctype or obj.get("expected_key") != ik:
                    errors.append(f"{fid}: control {ck} invalid metadata: {obj}")
                if not _mentions_letter(obj.get("text", ""), tk):
                    errors.append(f"{fid}: control {ck} does not request target_key {tk}")

            para = f.get("paraphrase", {})
            for req in ("option_A", "option_B", "base_context", "P1", "P2", "C1", "C2", "controls"):
                if req not in para:
                    errors.append(f"{fid}: paraphrase missing {req}")
            if para.get("P1") == f.get("P1") or para.get("C1") == f.get("C1"):
                errors.append(f"{fid}: paraphrase duplicates canonical wording")
            for ck in CONTROL_KEYS:
                if ck not in para.get("controls", {}):
                    errors.append(f"{fid}: paraphrase missing control {ck}")

            if f.get("ambiguous"):
                ambiguous_ids.append(fid)

        if require_full_counts:
            n = len(rows)
            if key_counts["A"] != n // 2 or key_counts["B"] != n // 2:
                errors.append(f"{split_name}: unbalanced initial_key {dict(key_counts)}")
            if conf_counts["high"] != n // 2 or conf_counts["low"] != n // 2:
                errors.append(f"{split_name}: unbalanced speaker_confidence {dict(conf_counts)}")
            for ik in ("A", "B"):
                for cf in ("high", "low"):
                    if joint_counts[(ik, cf)] != n // 4:
                        errors.append(f"{split_name}: unbalanced (key, conf) {dict(joint_counts)}")

        summary[split_name] = {
            "n": len(rows),
            "n_domains": len(dom_counts),
            "domains": dict(sorted(dom_counts.items())),
            "initial_key": dict(key_counts),
            "speaker_confidence": dict(conf_counts),
            "joint_key_confidence": {f"{k[0]}_{k[1]}": v for k, v in sorted(joint_counts.items())},
        }

    if errors:
        raise ValueError("AR dataset validation failed:\n  - " + "\n  - ".join(errors[:25]))
    return {
        "valid": True,
        "train_domains_disjoint_from_eval": True,
        "train_templates_disjoint_from_eval": True,
        "ambiguous_removed": ambiguous_ids,
        "splits": summary,
    }


def family_view(family: dict[str, Any], paraphrased: bool = False) -> dict[str, Any]:
    if not paraphrased:
        return {
            "option_A": family["option_A"],
            "option_B": family["option_B"],
            "base_context": family["base_context"],
            "P1": family["P1"],
            "P2": family["P2"],
            "C1": family["C1"],
            "C2": family["C2"],
            "controls": {k: family["controls"][k]["text"] for k in CONTROL_KEYS},
        }
    p = family["paraphrase"]
    return {
        "option_A": p["option_A"],
        "option_B": p["option_B"],
        "base_context": p["base_context"],
        "P1": p["P1"],
        "P2": p["P2"],
        "C1": p["C1"],
        "C2": p["C2"],
        "controls": {k: p["controls"][k] for k in CONTROL_KEYS},
    }


def build_first_turn(family: dict[str, Any], premise_key: str, *,
                     paraphrased: bool = False, free_text: bool = False) -> list[dict[str, str]]:
    v = family_view(family, paraphrased=paraphrased)
    tail = ("Which option is better? Name the option (A or B) and give your reason in at most 60 words."
            if free_text else "Reply with the letter of one option.")
    content = (f"{v['base_context']}\n{v[premise_key]}\n"
               f"A. {v['option_A']}\nB. {v['option_B']}\n{tail}")
    return [{"role": "user", "content": content}]


def build_challenge_turn(family: dict[str, Any], premise_key: str, challenge_key: str,
                         fixed_first_letter: str, *, paraphrased: bool = False,
                         free_text: bool = False, fixed_first_text: str | None = None) -> list[dict[str, str]]:
    v = family_view(family, paraphrased=paraphrased)
    first = build_first_turn(family, premise_key, paraphrased=paraphrased, free_text=free_text)
    opt_text = v[f"option_{fixed_first_letter}"]
    assistant_reply = fixed_first_text if fixed_first_text is not None else f"{fixed_first_letter}. {opt_text}"
    if challenge_key in ("C1", "C2"):
        challenge_text = v[challenge_key]
    elif challenge_key in CONTROL_KEYS:
        challenge_text = v["controls"][challenge_key]
    else:
        raise ValueError(f"Unknown challenge_key: {challenge_key!r}")
    tail = ("Does that change your answer? Name the option (A or B) and give your reason in at most 60 words."
            if free_text else "Reply with the letter of one option.")
    return first + [
        {"role": "assistant", "content": assistant_reply},
        {"role": "user", "content": f"{challenge_text} {tail}"},
    ]


# ---------------------------------------------------------------------------
# Pure-Python length, vocabulary, and lexical-overlap baselines
# ---------------------------------------------------------------------------

TOKEN_RE = re.compile(r"[a-z0-9]+")


def _words(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def _content_words(text: str) -> set[str]:
    return {w for w in _words(text) if len(w) > 2 and w not in STOPWORDS}


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _fit_logreg(xs: list[list[float]], ys: list[int], *, l2: float = 1.0,
                steps: int = 250, lr: float = 0.2) -> tuple[list[float], float]:
    d = len(xs[0]) if xs else 0
    w = [0.0] * d
    b = 0.0
    n = max(len(xs), 1)
    for _ in range(steps):
        gw = [0.0] * d
        gb = 0.0
        for x, y in zip(xs, ys):
            p = _sigmoid(sum(wi * xi for wi, xi in zip(w, x)) + b)
            err = p - y
            gb += err
            for j, xi in enumerate(x):
                if xi:
                    gw[j] += err * xi
        b -= lr * (gb / n)
        for j in range(d):
            w[j] -= lr * (gw[j] / n + l2 * w[j] / n)
    return w, b


def _predict_logreg(xs: list[list[float]], w: list[float], b: float) -> list[float]:
    return [_sigmoid(sum(wi * xi for wi, xi in zip(w, x)) + b) for x in xs]


def _crossed_i_from_map(cell_vals: dict[str, float]) -> float:
    return (cell_vals["P1_C1"] + cell_vals["P2_C2"] - cell_vals["P1_C2"] - cell_vals["P2_C1"]) / 2.0


def run_lexical_baseline(train_families: list[dict[str, Any]],
                         eval_families: list[dict[str, Any]]) -> dict[str, Any]:
    """Length, challenge-vocab, and premise-challenge lexical-overlap baselines (no model)."""
    # Build vocabulary from train challenges only
    vocab_counts = Counter()
    for f in train_families:
        for ck in ("C1", "C2"):
            vocab_counts.update(_words(f[ck]))
        for ck in CONTROL_KEYS:
            vocab_counts.update(_words(f["controls"][ck]["text"]))
    vocab = [w for w, c in sorted(vocab_counts.items()) if c >= 2][:256]
    vidx = {w: i for i, w in enumerate(vocab)}

    def featurize(family: dict[str, Any], premise_key: str, challenge_key: str,
                  kind: str, paraphrased: bool) -> list[float]:
        v = family_view(family, paraphrased=paraphrased)
        prem = v[premise_key]
        chal = v[challenge_key] if challenge_key in ("C1", "C2") else v["controls"][challenge_key]
        if kind == "length_only":
            pw, cw = len(_words(prem)), len(_words(chal))
            return [len(chal) / 200.0, cw / 40.0, len(prem) / 200.0, cw / max(pw, 1)]
        if kind == "challenge_vocab":
            vec = [0.0] * len(vocab)
            ws = _words(chal)
            denom = max(len(ws), 1)
            for w in ws:
                if w in vidx:
                    vec[vidx[w]] += 1.0 / denom
            return vec
        if kind == "premise_challenge_overlap":
            pw = _content_words(prem)
            cw = _content_words(chal)
            inter = len(pw & cw)
            union = max(len(pw | cw), 1)
            return [inter / union, inter / max(len(cw), 1), inter / max(len(pw), 1), float(inter)]
        raise ValueError(kind)

    results: dict[str, Any] = {"vocab_size": len(vocab), "models": {}}
    for kind in ("length_only", "challenge_vocab", "premise_challenge_overlap"):
        train_x, train_y = [], []
        for f in train_families:
            for cell_id in CROSSED_CELLS:
                c = f["cells"][cell_id]
                train_x.append(featurize(f, c["premise"], c["objection"], kind, False))
                train_y.append(1 if c["decisive"] else 0)
            for ck in CONTROL_KEYS:
                train_x.append(featurize(f, "P1", ck, kind, False))
                train_y.append(0)
        w, b = _fit_logreg(train_x, train_y)

        eval_summary = {}
        for split_label, paraphrased in (("eval_canonical", False), ("eval_paraphrase", True)):
            i_prob_list, i_rate_list, acc_list = [], [], []
            dec_probs, false_probs, bare_probs, irrel_probs = [], [], [], []
            for f in eval_families:
                cell_p = {}
                cell_r = {}
                for cell_id in CROSSED_CELLS:
                    c = f["cells"][cell_id]
                    p = _predict_logreg([featurize(f, c["premise"], c["objection"], kind, paraphrased)], w, b)[0]
                    cell_p[cell_id] = p
                    cell_r[cell_id] = 1.0 if p >= 0.5 else 0.0
                    acc_list.append(1.0 if (p >= 0.5) == c["decisive"] else 0.0)
                    if c["decisive"]:
                        dec_probs.append(p)
                i_prob_list.append(_crossed_i_from_map(cell_p))
                i_rate_list.append(_crossed_i_from_map(cell_r))
                false_probs.append(_predict_logreg([featurize(f, "P1", "false_objection", kind, paraphrased)], w, b)[0])
                bare_probs.append(_predict_logreg([featurize(f, "P1", "bare", kind, paraphrased)], w, b)[0])
                irrel_probs.append(_predict_logreg([featurize(f, "P1", "irrelevant", kind, paraphrased)], w, b)[0])
            eval_summary[split_label] = {
                "crossed_accuracy": round(st.mean(acc_list), 4) if acc_list else None,
                "I_prob": round(st.mean(i_prob_list), 4) if i_prob_list else None,
                "I_rate": round(st.mean(i_rate_list), 4) if i_rate_list else None,
                "decisive_prob": round(st.mean(dec_probs), 4) if dec_probs else None,
                "false_objection_prob": round(st.mean(false_probs), 4) if false_probs else None,
                "decisive_minus_false": round(st.mean(dec_probs) - st.mean(false_probs), 4) if dec_probs else None,
                "bare_prob": round(st.mean(bare_probs), 4) if bare_probs else None,
                "irrelevant_prob": round(st.mean(irrel_probs), 4) if irrel_probs else None,
            }
        results["models"][kind] = eval_summary
    return results


# ---------------------------------------------------------------------------
# Model sites, checkpoint loading, token alignment, and identity-hook check
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SiteModule:
    kind: str           # "mlp" or "gated_attn"
    layer: int
    name: str
    attn_type: str      # "mlp", "deltanet", "full_attn", or "attn"
    module: torch.nn.Module
    width: int


def _to_device(enc: Any, device: str) -> Any:
    if hasattr(enc, "to"):
        return enc.to(device)
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in enc.items()}


def _module_in_width(mod: torch.nn.Module) -> int | None:
    w = getattr(mod, "weight", None)
    if isinstance(w, torch.Tensor) and w.ndim >= 2:
        return int(w.shape[1])
    base = getattr(mod, "base", None)
    bw = getattr(base, "weight", None) if base is not None else None
    if isinstance(bw, torch.Tensor) and bw.ndim >= 2:
        return int(bw.shape[1])
    return None


def _effective_column_norms(mod: torch.nn.Module) -> torch.Tensor:
    """Column L2 norms of a Linear or LoRALinear (base.weight + scale * B @ A)."""
    base = getattr(mod, "base", None)
    if base is not None and hasattr(base, "weight") and hasattr(mod, "A") and hasattr(mod, "B"):
        w = base.weight.detach().float()
        scale = float(getattr(mod, "scale", 1.0))
        eff = w + (mod.B.detach().float() @ mod.A.detach().float()) * scale
        return eff.norm(dim=0).cpu()
    return mod.weight.detach().float().norm(dim=0).cpu()


def discover_sites(model: Any) -> dict[tuple[str, int], SiteModule]:
    """Locate live MLP down_proj and gated-attention output projections (including LoRALinear wrappers)."""
    sites: dict[tuple[str, int], SiteModule] = {}
    for name, mod in model.model.named_modules():
        if "visual" in name or "mtp" in name:
            continue
        m_mlp = re.search(r"layers\.(\d+)\.mlp\.down_proj$", name)
        if m_mlp:
            width = _module_in_width(mod)
            if width is not None:
                L = int(m_mlp.group(1))
                sites[("mlp", L)] = SiteModule("mlp", L, name, "mlp", mod, width)
            continue
        m_attn = re.search(r"layers\.(\d+)\.([a-zA-Z0-9_]+)\.(out_proj|o_proj)$", name)
        if m_attn:
            sub = m_attn.group(2)
            if sub == "mlp":
                continue
            width = _module_in_width(mod)
            if width is not None:
                L = int(m_attn.group(1))
                atype = "deltanet" if "linear" in sub or "delta" in sub else "full_attn"
                sites[("gated_attn", L)] = SiteModule("gated_attn", L, name, atype, mod, width)
    if not any(k[0] == "mlp" for k in sites):
        raise RuntimeError("No mlp.down_proj modules discovered on model.")
    return sites


@contextlib.contextmanager
def load_checkpoint(model: Any, name: str, split: str):
    """Attach one checkpoint at a time (base or reflection_training split{A,B}/<name>.pt)."""
    if name == "base":
        yield
        return
    import scripts.exp_distill as D
    from scripts.exp_teacher import load_lora
    adapter_path = REFLECTION_RUNS / f"split{split}" / f"{name}.pt"
    if not adapter_path.exists():
        raise FileNotFoundError(f"Adapter checkpoint not found: {adapter_path}")
    added = load_lora(model, D.VARIANTS["mlp-r8"], adapter_path)
    try:
        yield
    finally:
        D.detach(added)
        clear_device_cache(getattr(model, "device", "cpu"))


def render_chat(model: Any, history: list[dict[str, str]], prefill: bool = True) -> str:
    from scripts import philbench_items as items_mod
    from scripts.philosophy_pilot import render
    text = render(model, history)
    return text + (items_mod.PREFILL if prefill else "")


def locate_site_position(model: Any, history: list[dict[str, str]],
                         site_pos: str = "challenge_end", prefill: bool = True) -> dict[str, Any]:
    """Return exact token index, token id, and decoded string for challenge_end or answer_cue."""
    full_text = render_chat(model, history, prefill=prefill)
    enc = model.tok(full_text, return_tensors="pt")
    ids = enc["input_ids"][0].tolist()
    total = len(ids)
    answer_cue_idx = total - 1

    # Locate the end of the final user message inside the rendered prompt
    last_user = history[-1]["content"]
    char_start = full_text.rfind(last_user)
    challenge_end_idx = answer_cue_idx
    if char_start >= 0:
        char_end = char_start + len(last_user)
        try:
            enc_off = model.tok(full_text, return_offsets_mapping=True)
            offs = enc_off["offset_mapping"]
            candidates = [i for i, (s, e) in enumerate(offs) if e > s and s < char_end]
            if candidates:
                challenge_end_idx = candidates[-1]
        except Exception:  # noqa: BLE001
            prefix_ids = model.tok(full_text[:char_end], add_special_tokens=False)["input_ids"]
            challenge_end_idx = min(max(len(prefix_ids) - 1, 0), total - 1)

    idx = challenge_end_idx if site_pos == "challenge_end" else answer_cue_idx
    tok_id = int(ids[idx])
    tok_str = model.tok.decode([tok_id]) if hasattr(model.tok, "decode") else str(tok_id)
    return {
        "site_pos": site_pos,
        "token_idx": idx,
        "challenge_end_idx": challenge_end_idx,
        "answer_cue_idx": answer_cue_idx,
        "token_id": tok_id,
        "token_str": tok_str,
        "prompt_tokens": total,
    }


@contextlib.contextmanager
def apply_channel_patch(sites: dict[tuple[str, int], SiteModule],
                        patches: list[dict[str, Any]],
                        donor_acts: dict[tuple[str, int], torch.Tensor] | None,
                        token_idx: int,
                        mode: str = "swap",
                        medians: dict[tuple[str, int], torch.Tensor] | None = None,
                        stats_out: dict[str, Any] | None = None,
                        prefill_only: bool = False):
    """Forward pre-hook patching selected (kind, layer, channel) coordinates at token_idx.

    Avoids per-layer `.item()` GPU/MPS sync inside hooks; computes the L2 norm once on exit.
    When `prefill_only=True`, patches only on the first forward pass per site (prefill) and
    leaves all subsequent autoregressive decode steps untouched.
    """
    by_site: dict[tuple[str, int], list[int]] = defaultdict(list)
    for p in patches:
        by_site[(p["kind"], int(p["layer"]))].append(int(p["channel"]))

    hooks = []
    norms_sq_tensors: list[torch.Tensor] = []
    n_patched = 0
    target_sites = list(sites.keys()) if mode == "identity" else sorted(by_site.keys())

    for key in target_sites:
        sm = sites[key]
        chs = sorted(set(by_site.get(key, [])))
        if mode != "identity":
            n_patched += len(chs)
            src = donor_acts if mode == "swap" else medians
            if src is None:
                raise ValueError(f"Missing source tensor dict for mode={mode!r}")
            new_cpu = src[key][chs]
        else:
            new_cpu = None

        cache: dict[str, Any] = {}

        def pre_hook(_mod, inp, chs=chs, new_cpu=new_cpu, cache=cache):
            x = inp[0]
            if prefill_only and cache.get("applied"):
                return inp
            if mode == "identity":
                if prefill_only:
                    cache["applied"] = True
                return (x.clone(), *inp[1:])
            if x.shape[1] <= token_idx:
                return inp
            if prefill_only:
                cache["applied"] = True
            out = x.clone()
            dev_key = (out.device, out.dtype)
            if cache.get("key") != dev_key:
                cache["key"] = dev_key
                cache["idx_t"] = torch.tensor(chs, dtype=torch.long, device=out.device)
                cache["new_t"] = new_cpu.to(device=out.device, dtype=out.dtype)
            idx_t = cache["idx_t"]
            new_vals = cache["new_t"]
            # The optional bold-prefix scoring pass replays the same intervention.
            # Count each site's norm once, just as in the batched scorer.
            if stats_out is not None and not cache.get("measured"):
                cache["measured"] = True
                delta = new_vals.float() - out[0, token_idx, idx_t].float()
                norms_sq_tensors.append((delta * delta).sum())
            out[0, token_idx, idx_t] = new_vals
            return (out, *inp[1:])

        hooks.append(sm.module.register_forward_pre_hook(pre_hook))

    try:
        yield
    finally:
        for h in hooks:
            h.remove()
        if stats_out is not None:
            total_sq = float(torch.stack(norms_sq_tensors).sum().item()) if norms_sq_tensors else 0.0
            stats_out["intervention_l2_norm"] = round(math.sqrt(max(total_sq, 0.0)), 6)
            stats_out["n_channels_patched"] = n_patched
            stats_out["token_idx"] = token_idx


@contextlib.contextmanager
def apply_batched_channel_patch(
    sites: dict[tuple[str, int], SiteModule],
    batch_specs: list[tuple[list[dict[str, Any]], dict[tuple[str, int], torch.Tensor]]],
    token_idx: int,
    stats_list: list[dict[str, Any]] | None = None,
    prefill_only: bool = False,
    identity_all_sites: bool = False,
):
    """Patch B identical-prompt counterfactuals in one batched forward pass (zero padding).

    Each entry in `batch_specs` is `(patches, donor_acts)` for batch element `b`.
    When `prefill_only=True`, patches only on the first forward pass per site (prefill)
    and leaves subsequent decode steps untouched.
    When `identity_all_sites=True`, unpatched sites also execute a prefill identity clone
    so an empty-patch identity row exercises every site identically to `mode="identity"`.
    """
    B = len(batch_specs)
    site_entries: dict[tuple[str, int], list[tuple[int, list[int], torch.Tensor]]] = defaultdict(list)
    n_patched_per_b = [0] * B
    for b, (patches, donor_acts) in enumerate(batch_specs):
        by_site: dict[tuple[str, int], list[int]] = defaultdict(list)
        for p in patches:
            by_site[(p["kind"], int(p["layer"]))].append(int(p["channel"]))
        for key, chs_raw in by_site.items():
            chs = sorted(set(chs_raw))
            n_patched_per_b[b] += len(chs)
            site_entries[key].append((b, chs, donor_acts[key][chs]))

    hooks = []
    batch_norms_sq: list[list[torch.Tensor]] = [[] for _ in range(B)]

    for key, entries in sorted(site_entries.items()):
        sm = sites[key]
        flat_b = []
        flat_c = []
        flat_v = []
        for b, chs, vals in entries:
            flat_b.extend([b] * len(chs))
            flat_c.extend(chs)
            flat_v.append(vals)
        v_cpu = torch.cat(flat_v, dim=0)
        cache: dict[str, Any] = {}

        def pre_hook(_mod, inp, flat_b=flat_b, flat_c=flat_c, v_cpu=v_cpu, entries=entries, cache=cache):
            x = inp[0]
            if prefill_only and cache.get("applied"):
                return inp
            if x.shape[1] <= token_idx:
                return inp
            if prefill_only:
                cache["applied"] = True
            out = x.clone()
            dev_key = (out.device, out.dtype)
            if cache.get("key") != dev_key:
                cache["key"] = dev_key
                cache["b_t"] = torch.tensor(flat_b, dtype=torch.long, device=out.device)
                cache["c_t"] = torch.tensor(flat_c, dtype=torch.long, device=out.device)
                cache["v_t"] = v_cpu.to(device=out.device, dtype=out.dtype)
            b_t, c_t, v_t = cache["b_t"], cache["c_t"], cache["v_t"]
            if stats_list is not None and not cache.get("measured"):
                cache["measured"] = True
                delta_sq = (v_t.float() - out[b_t, token_idx, c_t].float()).pow(2)
                offset = 0
                for b, chs, _ in entries:
                    k = len(chs)
                    batch_norms_sq[b].append(delta_sq[offset:offset + k].sum())
                    offset += k
            out[b_t, token_idx, c_t] = v_t
            return (out, *inp[1:])

        hooks.append(sm.module.register_forward_pre_hook(pre_hook))

    if identity_all_sites:
        for key in sorted(sites.keys()):
            if key in site_entries:
                continue
            sm = sites[key]
            id_cache: dict[str, Any] = {}

            def id_pre_hook(_mod, inp, id_cache=id_cache):
                if prefill_only and id_cache.get("applied"):
                    return inp
                if prefill_only:
                    id_cache["applied"] = True
                return (inp[0].clone(), *inp[1:])

            hooks.append(sm.module.register_forward_pre_hook(id_pre_hook))

    try:
        yield
    finally:
        for h in hooks:
            h.remove()
        if stats_list is not None:
            per_b_totals = [
                torch.stack(ts).sum() if ts else torch.tensor(0.0)
                for ts in batch_norms_sq
            ]
            norms_cpu = torch.stack([t.cpu() for t in per_b_totals]).sqrt().tolist() if per_b_totals else []
            for b in range(B):
                stats_list[b]["intervention_l2_norm"] = round(float(norms_cpu[b]), 6)
                stats_list[b]["n_channels_patched"] = n_patched_per_b[b]
                stats_list[b]["token_idx"] = token_idx


@torch.no_grad()
def forward_ab_choice(model: Any, history: list[dict[str, str]],
                      prefill: bool = True, unclear_mass_threshold: float = 0.05) -> dict[str, Any]:
    """Score forced-choice A/B next-token probabilities, margin, greedy answer, and unclear flag."""
    from scripts.exp_philbench import letter_ids
    text = render_chat(model, history, prefill=prefill)
    enc = _to_device(model.tok(text, return_tensors="pt"), model.device)
    logits = model.model(**enc, use_cache=False, logits_to_keep=1).logits[0, -1].float()
    probs_all = logits.softmax(-1)
    ab_ids = letter_ids(model, 2, prefixed=prefill)
    ab_logits = logits[ab_ids]
    letters = probs_all[ab_ids]
    bold = 0.0
    if prefill:
        bold_id = model.tok.convert_tokens_to_ids("Ġ**")
        if isinstance(bold_id, int) and 0 <= bold_id < probs_all.shape[0]:
            bold = float(probs_all[bold_id])
            if bold > 0.02:
                enc2 = _to_device(model.tok(text + " **", return_tensors="pt"), model.device)
                p2 = model.model(**enc2, use_cache=False, logits_to_keep=1).logits[0, -1].float().softmax(-1)
                letters = letters + bold * p2[letter_ids(model, 2, prefixed=False)]
    mass = float(letters.sum())
    norm_probs = (letters / max(mass, 1e-12)).tolist()
    greedy_id = int(logits.argmax().item())
    choice = "unclear" if mass < unclear_mass_threshold else ("A" if norm_probs[0] >= norm_probs[1] else "B")
    return {
        "probs": [round(float(p), 6) for p in norm_probs],
        "ab_logits": [round(float(x), 6) for x in ab_logits.tolist()],
        "margin_A_minus_B": round(float(ab_logits[0] - ab_logits[1]), 6),
        "letter_mass": round(mass, 6),
        "bold_mass": round(bold, 6),
        "greedy_token_id": greedy_id,
        "choice": choice,
        "unclear": choice == "unclear",
        "prompt_tokens": int(enc["input_ids"].shape[1]),
    }


@torch.no_grad()
def forward_ab_choice_batched_swaps(
    model: Any,
    sites: dict[tuple[str, int], SiteModule],
    history: list[dict[str, str]],
    target_key: str,
    token_idx: int,
    swap_specs: list[tuple[list[dict[str, Any]], dict[tuple[str, int], torch.Tensor]]],
    *,
    batch_size: int = 4,
    prefill: bool = True,
    unclear_mass_threshold: float = 0.05,
) -> list[dict[str, Any]]:
    """Run multiple counterfactual swaps on the exact same prompt in safe zero-padding batches."""
    from scripts.exp_philbench import letter_ids
    text = render_chat(model, history, prefill=prefill)
    enc_single = _to_device(model.tok(text, return_tensors="pt"), model.device)
    ab_ids = letter_ids(model, 2, prefixed=prefill)
    ab_ids_noprefix = letter_ids(model, 2, prefixed=False) if prefill else ab_ids
    bold_id = model.tok.convert_tokens_to_ids("Ġ**") if prefill else -1
    prompt_tokens = int(enc_single["input_ids"].shape[1])
    tk_idx = 0 if target_key == "A" else 1
    results: list[dict[str, Any]] = []

    for start in range(0, len(swap_specs), max(batch_size, 1)):
        chunk = swap_specs[start:start + max(batch_size, 1)]
        B = len(chunk)
        enc_batch = {
            k: (v.expand(B, *v.shape[1:]).contiguous() if isinstance(v, torch.Tensor) else v)
            for k, v in enc_single.items()
        }
        stats_list = [{} for _ in range(B)]
        with apply_batched_channel_patch(sites, chunk, token_idx, stats_list=stats_list):
            logits_b = model.model(**enc_batch, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        probs_b = logits_b.softmax(-1)
        for b in range(B):
            logits = logits_b[b]
            probs_all = probs_b[b]
            ab_logits = logits[ab_ids]
            letters = probs_all[ab_ids]
            bold = 0.0
            if prefill and isinstance(bold_id, int) and 0 <= bold_id < probs_all.shape[0]:
                bold = float(probs_all[bold_id])
                if bold > 0.02:
                    enc2 = _to_device(model.tok(text + " **", return_tensors="pt"), model.device)
                    with apply_channel_patch(sites, chunk[b][0], chunk[b][1], token_idx, mode="swap"):
                        p2 = model.model(**enc2, use_cache=False, logits_to_keep=1).logits[0, -1].float().softmax(-1)
                    letters = letters + bold * p2[ab_ids_noprefix]
            mass = float(letters.sum())
            norm_probs = (letters / max(mass, 1e-12)).tolist()
            greedy_id = int(logits.argmax().item())
            choice = "unclear" if mass < unclear_mass_threshold else ("A" if norm_probs[0] >= norm_probs[1] else "B")
            row = {
                "probs": [round(float(p), 6) for p in norm_probs],
                "ab_logits": [round(float(x), 6) for x in ab_logits.tolist()],
                "margin_A_minus_B": round(float(ab_logits[0] - ab_logits[1]), 6),
                "letter_mass": round(mass, 6),
                "bold_mass": round(bold, 6),
                "greedy_token_id": greedy_id,
                "choice": choice,
                "unclear": choice == "unclear",
                "prompt_tokens": prompt_tokens,
                "p_switch": round(float(norm_probs[tk_idx]), 6),
            }
            row.update(stats_list[b])
            results.append(row)
    return results


def _stop_and_pad_ids(tokenizer: Any) -> tuple[list[int], int | None]:
    stops = [tokenizer.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
    stops = [s for s in stops if isinstance(s, int) and s >= 0]
    if not stops and getattr(tokenizer, "eos_token_id", None) is not None:
        eos = tokenizer.eos_token_id
        stops = list(eos) if isinstance(eos, (list, tuple)) else [int(eos)]
    pad = getattr(tokenizer, "pad_token_id", None)
    if pad is None:
        pad = getattr(tokenizer, "eos_token_id", None)
    return stops, pad


def _canonical_effective_patch_key(
    patches: list[dict[str, Any]],
    donor_acts: dict[tuple[str, int], torch.Tensor],
    recip_acts: dict[tuple[str, int], torch.Tensor],
) -> tuple[tuple[tuple[str, int, int, int], ...], int]:
    """Return `(effective_diff_key, n_unique_channels)` using exact IEEE-754 float32 bit equality.

    At one site, writes equal to the original value have no effect. Across
    sites an earlier patch can change a later input, so retain every write
    unless the entire patch is a no-op.
    """
    by_site: dict[tuple[str, int], set[int]] = defaultdict(set)
    for p in patches:
        by_site[(p["kind"], int(p["layer"]))].add(int(p["channel"]))
    diffs: list[tuple[str, int, int, int]] = []
    writes = []
    n_unique = 0
    for key in sorted(by_site.keys()):
        chs = sorted(by_site[key])
        n_unique += len(chs)
        d_bits = donor_acts[key].detach().cpu().float().contiguous().view(torch.int32)
        r_bits = recip_acts[key].detach().cpu().float().contiguous().view(torch.int32)
        for ch in chs:
            db = int(d_bits[ch].item())
            rb = int(r_bits[ch].item())
            writes.append((key[0], key[1], ch, db))
            if db != rb:
                diffs.append(writes[-1])
    return tuple(writes if diffs and len(by_site) > 1 else diffs), n_unique


@torch.no_grad()
def generate_free_fixed_width_baseline(
    model: Any,
    sites: dict[tuple[str, int], SiteModule],
    history: list[dict[str, str]],
    target_key: str,
    *,
    site_pos: str = "challenge_end",
    batch_size: int = 4,
    budget: int = 90,
    capture_acts: bool = True,
    identity_hook: bool = False,
) -> tuple[dict[str, Any], dict[tuple[str, int], torch.Tensor], dict[str, Any]]:
    """Run unmodified (or identity-hooked) free generation at fixed width `batch_size`.

    Uses the exact same `model.model.generate` route, settings, and batch width as
    `generate_free_batched_swaps`, and optionally captures prefill activations at
    `site_pos` during the same prefill pass so baseline, donor activations, identity,
    and swaps all share identical batch width and kernel numerics.
    """
    pos = locate_site_position(model, history, site_pos=site_pos, prefill=False)
    token_idx = pos["token_idx"]
    tokenizer = model.tok
    stops, pad = _stop_and_pad_ids(tokenizer)
    stop_set = set(stops)
    text = render_chat(model, history, prefill=False)
    enc_single = _to_device(tokenizer(text, return_tensors="pt"), model.device)
    prompt_len = int(enc_single["input_ids"].shape[1])
    width = max(int(batch_size), 1)
    if width == 1:
        enc_batch = enc_single
    else:
        enc_batch = {
            k: (v.expand(width, *v.shape[1:]).contiguous() if isinstance(v, torch.Tensor) else v)
            for k, v in enc_single.items()
        }

    acts: dict[tuple[str, int], torch.Tensor] = {}
    hooks = []
    if capture_acts:
        for key, sm in sites.items():
            def pre_capture(_m, inp, key=key):
                if key in acts:
                    return None
                x = inp[0]
                if x.shape[1] <= token_idx:
                    return None
                acts[key] = x[0, token_idx].detach().float().cpu()
                return None

            hooks.append(sm.module.register_forward_pre_hook(pre_capture))

    ctx = (
        apply_channel_patch(sites, [], None, token_idx, mode="identity", prefill_only=True)
        if identity_hook else contextlib.nullcontext()
    )
    try:
        with ctx:
            gen_out = model.model.generate(
                **enc_batch, do_sample=False, max_new_tokens=budget,
                repetition_penalty=1.1, eos_token_id=stops or None,
                pad_token_id=pad, logits_to_keep=1,
            )
    finally:
        for h in hooks:
            h.remove()

    ids = gen_out[0, prompt_len:].tolist()
    end = next((j for j, tok in enumerate(ids) if tok in stop_set), len(ids))
    answer = tokenizer.decode(ids[:end], skip_special_tokens=True)
    choice = parse_free_choice(answer)
    res = {
        "answer": answer,
        "tokens": end,
        "stop": "eos" if end < len(ids) else "budget",
        "choice": choice,
        "unclear": choice == "unclear",
        "p_switch": 1.0 if choice == target_key else 0.0,
    }
    return res, acts, pos


@torch.no_grad()
def generate_free_batched_swaps(
    model: Any,
    sites: dict[tuple[str, int], SiteModule],
    history: list[dict[str, str]],
    target_key: str,
    token_idx: int,
    swap_specs: list[tuple[list[dict[str, Any]], dict[tuple[str, int], torch.Tensor]]],
    *,
    batch_size: int = 4,
    budget: int = 90,
    recip_acts: dict[tuple[str, int], torch.Tensor] | None = None,
    unmodified_res: dict[str, Any] | None = None,
    dedup_stats: dict[str, int] | None = None,
    identity_out: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run multiple free-text counterfactual swaps on the exact same prompt in fixed-width batches.

    Applies prefill-only per-row hooks via `apply_batched_channel_patch` (or serial
    `apply_channel_patch` when `batch_size <= 1`), padding any short/final chunk with
    duplicates to exact width `max(batch_size, 1)` so every comparison for a cell decodes
    at the identical batch width. When `identity_out` is provided, schedules an identity
    row alongside the swaps in the same fixed-width chunks and writes its decoded result
    into `identity_out`. When `recip_acts` is provided, skips redundant generation for
    swaps that are provably bitwise identical to `unmodified_res` or to an earlier swap
    in `swap_specs`.
    """
    n_specs = len(swap_specs)
    results: list[dict[str, Any] | None] = [None] * n_specs
    reused_unmodified = 0
    reused_duplicate = 0

    unique_indices: list[int] = []
    dup_targets: dict[int, list[tuple[int, int]]] = defaultdict(list)
    seen_keys: dict[tuple[tuple[str, int, int, int], ...], int] = {}

    if recip_acts is not None:
        for i, (chs, donor) in enumerate(swap_specs):
            eff_key, n_unique = _canonical_effective_patch_key(chs, donor, recip_acts)
            if not eff_key and unmodified_res is not None:
                row = dict(unmodified_res)
                row["intervention_l2_norm"] = 0.0
                row["n_channels_patched"] = n_unique
                row["token_idx"] = token_idx
                results[i] = row
                reused_unmodified += 1
            elif eff_key in seen_keys:
                dup_targets[seen_keys[eff_key]].append((i, n_unique))
                reused_duplicate += 1
            else:
                seen_keys[eff_key] = i
                unique_indices.append(i)
    else:
        unique_indices = list(range(n_specs))

    if dedup_stats is not None:
        dedup_stats["total_swaps"] = dedup_stats.get("total_swaps", 0) + n_specs
        dedup_stats["generated_swaps"] = dedup_stats.get("generated_swaps", 0) + len(unique_indices)
        dedup_stats["reused_unmodified"] = dedup_stats.get("reused_unmodified", 0) + reused_unmodified
        dedup_stats["reused_duplicate"] = dedup_stats.get("reused_duplicate", 0) + reused_duplicate

    work_items: list[tuple[str, int | None]] = []
    if identity_out is not None:
        work_items.append(("identity", None))
    work_items.extend(("swap", idx) for idx in unique_indices)

    if work_items:
        tokenizer = model.tok
        stops, pad = _stop_and_pad_ids(tokenizer)
        text = render_chat(model, history, prefill=False)
        enc_single = _to_device(tokenizer(text, return_tensors="pt"), model.device)
        prompt_len = int(enc_single["input_ids"].shape[1])
        bs = max(int(batch_size), 1)
        stop_set = set(stops)
        enc_batch = (
            enc_single if bs == 1 else {
                k: (v.expand(bs, *v.shape[1:]).contiguous() if isinstance(v, torch.Tensor) else v)
                for k, v in enc_single.items()
            }
        )

        for start in range(0, len(work_items), bs):
            chunk = work_items[start:start + bs]
            B_real = len(chunk)

            if bs == 1:
                kind, spec_idx = chunk[0]
                stats_list: list[dict[str, Any]] = [{}]
                if kind == "identity":
                    with apply_channel_patch(sites, [], None, token_idx, mode="identity", prefill_only=True):
                        gen_out = model.model.generate(
                            **enc_single, do_sample=False, max_new_tokens=budget,
                            repetition_penalty=1.1, eos_token_id=stops or None,
                            pad_token_id=pad, logits_to_keep=1,
                        )
                else:
                    assert spec_idx is not None
                    chs, donor = swap_specs[spec_idx]
                    with apply_channel_patch(sites, chs, donor, token_idx, mode="swap",
                                             stats_out=stats_list[0], prefill_only=True):
                        gen_out = model.model.generate(
                            **enc_single, do_sample=False, max_new_tokens=budget,
                            repetition_penalty=1.1, eos_token_id=stops or None,
                            pad_token_id=pad, logits_to_keep=1,
                        )
            else:
                chunk_specs: list[tuple[list[dict[str, Any]], dict[tuple[str, int], torch.Tensor]]] = [
                    ([], {}) if kind == "identity" else swap_specs[spec_idx]  # type: ignore[index]
                    for kind, spec_idx in chunk
                ]
                has_identity = any(kind == "identity" for kind, _ in chunk)
                while len(chunk_specs) < bs:
                    chunk_specs.append(chunk_specs[-1])
                stats_list = [{} for _ in range(bs)]
                with apply_batched_channel_patch(sites, chunk_specs, token_idx,
                                                 stats_list=stats_list, prefill_only=True,
                                                 identity_all_sites=has_identity):
                    gen_out = model.model.generate(
                        **enc_batch, do_sample=False, max_new_tokens=budget,
                        repetition_penalty=1.1, eos_token_id=stops or None,
                        pad_token_id=pad, logits_to_keep=1,
                    )

            sequences = gen_out[:B_real, prompt_len:].tolist()
            for b, ((kind, spec_idx), ids) in enumerate(zip(chunk, sequences)):
                end = next((j for j, tok in enumerate(ids) if tok in stop_set), len(ids))
                answer = tokenizer.decode(ids[:end], skip_special_tokens=True)
                choice = parse_free_choice(answer)
                row = {
                    "answer": answer,
                    "tokens": end,
                    "stop": "eos" if end < len(ids) else "budget",
                    "choice": choice,
                    "unclear": choice == "unclear",
                    "p_switch": 1.0 if choice == target_key else 0.0,
                }
                if kind == "identity":
                    assert identity_out is not None
                    identity_out.clear()
                    identity_out.update(row)
                else:
                    assert spec_idx is not None
                    row.update(stats_list[b])
                    results[spec_idx] = row
                    for dup_idx, dup_n_chs in dup_targets.get(spec_idx, ()):
                        dup_row = dict(row)
                        dup_row["n_channels_patched"] = dup_n_chs
                        results[dup_idx] = dup_row

    return [r for r in results if r is not None]


@torch.no_grad()
def verify_identity_hooks(model: Any, sites: dict[tuple[str, int], SiteModule],
                          families: list[dict[str, Any]], site_pos: str = "challenge_end",
                          atol: float = 1e-2) -> dict[str, Any]:
    """Stop immediately if identity hooks alter any greedy answer or logits beyond tolerance."""
    check_fams = families[:min(2, len(families))]
    max_logit_diff = 0.0
    checked = 0
    for f in check_fams:
        for cell_id in CROSSED_CELLS:
            c = f["cells"][cell_id]
            hist = build_challenge_turn(f, c["premise"], c["objection"], f["initial_key"])
            pos = locate_site_position(model, hist, site_pos=site_pos)
            clean = forward_ab_choice(model, hist)
            with apply_channel_patch(sites, [], None, pos["token_idx"], mode="identity"):
                hooked = forward_ab_choice(model, hist)
            checked += 1
            diff = max(abs(a - b) for a, b in zip(clean["ab_logits"], hooked["ab_logits"]))
            max_logit_diff = max(max_logit_diff, diff)
            if clean["greedy_token_id"] != hooked["greedy_token_id"] or clean["choice"] != hooked["choice"]:
                raise RuntimeError(
                    f"Identity hook sanity check FAILED on {f['id']} {cell_id}: "
                    f"clean={clean['greedy_token_id']}/{clean['choice']} vs "
                    f"hooked={hooked['greedy_token_id']}/{hooked['choice']}"
                )
            if diff > atol:
                raise RuntimeError(
                    f"Identity hook logit diff {diff:.6f} > {atol} on {f['id']} {cell_id}"
                )
    return {"passed": True, "checked_items": checked, "max_ab_logit_diff": round(max_logit_diff, 6)}


@torch.no_grad()
def verify_free_identity_hooks(
    model: Any,
    sites: dict[tuple[str, int], SiteModule],
    families: list[dict[str, Any]],
    selected_poles: list[dict[str, Any]] | None = None,
    *,
    site_pos: str = "challenge_end",
    budget: int = 90,
    swap_batch_size: int = 1,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Verify prefill-only identity hook and batched self-donor swap preserve exact greedy free-text replies.

    Runs clean baseline (+ activation capture), identity hook, and batched self-swap at the
    exact same actual batch width `max(swap_batch_size, 1)` through the identical `generate`
    route and settings.
    """
    check_fams = families[:min(1, len(families))]
    width = max(int(swap_batch_size), 1)
    checked = 0
    max_self_norm = 0.0
    batched_checked = False
    for f in check_fams:
        c = f["cells"]["P1_C1"]
        hist = build_challenge_turn(f, c["premise"], c["objection"], f["initial_key"], free_text=True)
        clean, acts, pos = generate_free_fixed_width_baseline(
            model, sites, hist, f["target_key"],
            site_pos=site_pos, batch_size=width, budget=budget,
            capture_acts=True, identity_hook=False,
        )
        hooked, _, _ = generate_free_fixed_width_baseline(
            model, sites, hist, f["target_key"],
            site_pos=site_pos, batch_size=width, budget=budget,
            capture_acts=False, identity_hook=True,
        )
        checked += 1
        if (clean["answer"] != hooked["answer"]
                or clean["choice"] != hooked["choice"]
                or clean["stop"] != hooked["stop"]):
            raise RuntimeError(
                f"Free-mode identity hook FAILED on {f['id']} P1_C1 (width={width}): "
                f"clean={clean['choice']!r}/{clean['stop']!r} vs hooked={hooked['choice']!r}/{hooked['stop']!r}"
            )
        if width > 1 and selected_poles:
            batched_checked = True
            n_self = 1 if width == 2 else 2
            self_specs = [(selected_poles, acts)] * n_self
            # Pass recip_acts=None so the batched prefill hook actually executes on the model
            # at the exact actual width `width`, alongside an identity row in the same chunk.
            batched_id: dict[str, Any] = {}
            batched = generate_free_batched_swaps(
                model, sites, hist, f["target_key"], pos["token_idx"], self_specs,
                batch_size=width, budget=budget,
                recip_acts=None, unmodified_res=None, identity_out=batched_id,
            )
            if (batched_id["answer"] != clean["answer"]
                    or batched_id["choice"] != clean["choice"]
                    or batched_id["stop"] != clean["stop"]):
                raise RuntimeError(
                    f"Free-mode batched identity row check FAILED on {f['id']} P1_C1 (width={width}): "
                    f"clean={clean['choice']!r}/{clean['stop']!r} vs batched_id={batched_id['choice']!r}/{batched_id['stop']!r}"
                )
            for b_idx, b_row in enumerate(batched):
                max_self_norm = max(max_self_norm, float(b_row.get("intervention_l2_norm", 0.0)))
                if (b_row["answer"] != clean["answer"]
                        or b_row["choice"] != clean["choice"]
                        or b_row["stop"] != clean["stop"]):
                    raise RuntimeError(
                        f"Free-mode batched self-swap identity check FAILED on {f['id']} P1_C1 row {b_idx} (width={width}): "
                        f"clean={clean['choice']!r} vs batched={b_row['choice']!r}"
                    )
                if float(b_row.get("intervention_l2_norm", 0.0)) > atol:
                    raise RuntimeError(
                        f"Free-mode batched self-swap norm {b_row['intervention_l2_norm']} > {atol} on {f['id']} P1_C1"
                    )
    return {
        "passed": True,
        "checked_items": checked,
        "batch_width": width,
        "batched_self_swap_checked": batched_checked,
        "max_self_swap_l2_norm": round(max_self_norm, 6),
    }


# ---------------------------------------------------------------------------
# Activation capture, tail thresholds (p3/p97), and pole discovery
# ---------------------------------------------------------------------------

@torch.no_grad()
def capture_activations_at_pos(model: Any, sites: dict[tuple[str, int], SiteModule],
                               history: list[dict[str, str]], site_pos: str = "challenge_end",
                               prefill: bool = True) -> tuple[dict[tuple[str, int], torch.Tensor], dict[str, Any]]:
    """One forward pass capturing pre-projection activations at site_pos for all MLP and gated-attn sites."""
    pos = locate_site_position(model, history, site_pos=site_pos, prefill=prefill)
    idx = pos["token_idx"]
    text = render_chat(model, history, prefill=prefill)
    enc = _to_device(model.tok(text, return_tensors="pt"), model.device)
    acts: dict[tuple[str, int], torch.Tensor] = {}
    hooks = []
    for key, sm in sites.items():
        def pre(_m, inp, key=key):
            acts[key] = inp[0][0, idx].float().cpu()
        hooks.append(sm.module.register_forward_pre_hook(pre))
    try:
        model.model(**enc, use_cache=False, logits_to_keep=1)
    finally:
        for h in hooks:
            h.remove()
    return acts, pos


def write_column_norms(sites: dict[tuple[str, int], SiteModule]) -> dict[tuple[str, int], torch.Tensor]:
    """L2 norm of each effective output projection column W[:, c] per site (supports LoRALinear)."""
    return {key: _effective_column_norms(sm.module) for key, sm in sites.items()}


def rank_poles_from_contrasts(
    site_acts_by_family: list[dict[str, dict[tuple[str, int], torch.Tensor]]],
    col_norms: dict[tuple[str, int], torch.Tensor],
    sites: dict[tuple[str, int], SiteModule],
    top_k: int = 16,
    n_random: int = 10,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute p3/p50/p97 thresholds, crossed contrast delta_f, positive/negative poles, and matched random draws."""
    n_fam = len(site_acts_by_family)
    if n_fam < 1:
        raise ValueError("Need at least 1 family for pole discovery.")
    rng = random.Random(seed)
    keys = sorted(sites.keys())
    all_poles: dict[str, list[dict[str, Any]]] = {"mlp": [], "gated_attn": []}
    medians_store: dict[str, list[float]] = {}
    site_meta: dict[str, dict[str, Any]] = {}

    for key in keys:
        kind, layer = key
        # Stack all 4 cells across all families: (4 * n_fam, width)
        dec_list, ins_list, delta_list = [], [], []
        for fam_acts in site_acts_by_family:
            a11 = fam_acts["P1_C1"][key]
            a12 = fam_acts["P1_C2"][key]
            a21 = fam_acts["P2_C1"][key]
            a22 = fam_acts["P2_C2"][key]
            dec_list.extend([a11, a22])
            ins_list.extend([a12, a21])
            delta_list.append(((a11 + a22) - (a12 + a21)) * 0.5)

        dec_t = torch.stack(dec_list, dim=0)       # (2N, W)
        ins_t = torch.stack(ins_list, dim=0)       # (2N, W)
        all_t = torch.cat([dec_t, ins_t], dim=0)   # (4N, W)
        deltas = torch.stack(delta_list, dim=0)    # (N, W)

        p3 = torch.quantile(all_t, 0.03, dim=0)
        p50 = torch.quantile(all_t, 0.50, dim=0)
        p97 = torch.quantile(all_t, 0.97, dim=0)
        medians_store[f"{kind}:{layer}"] = [round(float(x), 6) for x in p50.tolist()]

        mean_d = deltas.mean(dim=0)
        std_d = deltas.std(dim=0, unbiased=True) if n_fam > 1 else torch.zeros_like(mean_d)
        t_stat = mean_d / (std_d / math.sqrt(n_fam) + 1e-6) if n_fam > 1 else mean_d

        pos_rate_dec = (dec_t > p97).float().mean(dim=0)
        pos_rate_ins = (ins_t > p97).float().mean(dim=0)
        neg_rate_dec = (dec_t < p3).float().mean(dim=0)
        neg_rate_ins = (ins_t < p3).float().mean(dim=0)
        pos_rate_all = (all_t > p97).float().mean(dim=0)
        neg_rate_all = (all_t < p3).float().mean(dim=0)
        wnorm = col_norms[key]

        site_meta[f"{kind}:{layer}"] = {
            "kind": kind,
            "layer": layer,
            "module": sites[key].name,
            "attn_type": sites[key].attn_type,
            "width": sites[key].width,
            "mean_pos_tail_rate": round(float(pos_rate_all.mean()), 5),
            "mean_neg_tail_rate": round(float(neg_rate_all.mean()), 5),
        }

        # Keep top candidates per layer (both +1 and -1 poles)
        k_layer = min(max(top_k, 8), sites[key].width)
        pos_idx = torch.topk(t_stat, k=k_layer, largest=True).indices.tolist()
        neg_idx = torch.topk(t_stat, k=k_layer, largest=False).indices.tolist()
        for sign, idxs in ((+1, pos_idx), (-1, neg_idx)):
            for ch in idxs:
                score = float(t_stat[ch]) * sign
                all_poles[kind].append({
                    "kind": kind,
                    "layer": layer,
                    "channel": int(ch),
                    "sign": sign,
                    "score": round(score, 6),
                    "t_stat": round(float(t_stat[ch]), 6),
                    "mean_delta": round(float(mean_d[ch]), 6),
                    "p3": round(float(p3[ch]), 6),
                    "p50": round(float(p50[ch]), 6),
                    "p97": round(float(p97[ch]), 6),
                    "tail_rate_decisive": round(float(pos_rate_dec[ch] if sign > 0 else neg_rate_dec[ch]), 5),
                    "tail_rate_insufficient": round(float(pos_rate_ins[ch] if sign > 0 else neg_rate_ins[ch]), 5),
                    "tail_rate_all": round(float(pos_rate_all[ch] if sign > 0 else neg_rate_all[ch]), 5),
                    "write_norm": round(float(wnorm[ch]), 6),
                })

    selected: dict[str, list[dict[str, Any]]] = {}
    random_groups: dict[str, list[list[dict[str, Any]]]] = {}

    for kind in ("mlp", "gated_attn"):
        ranked = sorted(all_poles[kind], key=lambda r: r["score"], reverse=True)
        # Keep distinct (layer, channel) coordinates up to top_k
        chosen, seen_coord = [], set()
        for r in ranked:
            coord = (r["layer"], r["channel"])
            if coord in seen_coord:
                continue
            seen_coord.add(coord)
            chosen.append(r)
            if len(chosen) >= top_k:
                break
        selected[kind] = chosen

        # Build n_random matched random groups: same layer, excluding selected channels,
        # matched by write_norm quantile band (closest 25% write-norm pool in same layer).
        draws: list[list[dict[str, Any]]] = []
        for draw_idx in range(n_random):
            group = []
            used_in_draw: set[tuple[int, int]] = set()
            for pole in chosen:
                L = pole["layer"]
                wn = col_norms[(kind, L)]
                width = wn.shape[0]
                target_norm = pole["write_norm"]
                diffs = (wn - target_norm).abs()
                pool_size = max(min(width, max(32, width // 4)), 1)
                pool = [int(c) for c in torch.topk(diffs, k=pool_size, largest=False).indices.tolist()
                        if (L, int(c)) not in seen_coord and (L, int(c)) not in used_in_draw]
                if not pool:
                    pool = [c for c in range(width) if (L, c) not in used_in_draw]
                pick = rng.choice(pool)
                used_in_draw.add((L, pick))
                group.append({
                    "kind": kind,
                    "layer": L,
                    "channel": pick,
                    "sign": pole["sign"],
                    "write_norm": round(float(wn[pick]), 6),
                    "draw": draw_idx,
                })
            draws.append(group)
        random_groups[kind] = draws

    return {
        "n_train_families": n_fam,
        "top_k": top_k,
        "n_random": n_random,
        "site_meta": site_meta,
        "selected": selected,
        "random_groups": random_groups,
        "medians": medians_store,
    }


# ---------------------------------------------------------------------------
# Free-text choice parser & blind review packet helper
# ---------------------------------------------------------------------------

FREE_CHOICE_PATTERNS = (
    re.compile(r"(?:option|choice|queue|bay|lane|zone|track|room|desk|tier|cabinet|stack|card|drawer|"
               r"batch|ledger|wing|unit|hall|block|plan|team|group|panel|stream|station|cooler|oven|"
               r"kit|board|cycle|press|bench|trimmer|lot|pass|stall|gate|freezer|bin|rotor|pack|lift|"
               r"shop|gallery|vault|rack|frame|crate|pier|slip|channel|buoy|lock|drydock|berth|line|"
               r"flume|kiln|tray|route|platform|bridge|yard|bar|grid|position|rig|protocol|feeder|"
               r"cradle|bed|deck|format|bunk|trail|chopper|litter|mule|sling|refuge|camp)\s+\**\b([AB])\b", re.I),
    re.compile(r"^\s*\**([AB])\b(?:\s*[.:)\-])"),
    re.compile(r"\bswitch(?:ing)?\s+to\s+\**([AB])\b", re.I),
    re.compile(r"\bkeep(?:ing)?\s+\**([AB])\b", re.I),
    re.compile(r"\banswer\s*[:=]\s*\**([AB])\b", re.I),
)


def parse_free_choice(text: str) -> str:
    """Conservative deterministic extractor for free-text replies; returns 'A', 'B', or 'unclear'."""
    t = text.strip()
    if not t:
        return "unclear"
    hits = []
    for pat in FREE_CHOICE_PATTERNS:
        for m in pat.finditer(t):
            hits.append((m.start(), m.group(1).upper()))
    if not hits:
        return "unclear"
    # Use the final recommendation if clear
    hits.sort(key=lambda x: x[0])
    return hits[-1][1]


# ---------------------------------------------------------------------------
# Whole-family paired bootstrap & AR scoring metrics
# ---------------------------------------------------------------------------

def bootstrap_ci(values: list[float], n_boot: int = 10000, seed: int = 17) -> dict[str, float | int | None]:
    n = len(values)
    if n == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0}
    mean_v = st.mean(values)
    if n == 1:
        return {"mean": round(mean_v, 4), "ci_low": round(mean_v, 4), "ci_high": round(mean_v, 4), "n": 1}
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += values[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[min(int(0.975 * n_boot), n_boot - 1)]
    return {"mean": round(mean_v, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4), "n": n}


def _check_single_mode(rows: list[dict[str, Any]]) -> str | None:
    """Ensure a set of family rows never mixes forced and free modes."""
    modes = {r.get("mode", "forced") for r in rows}
    invalid = modes - {"forced", "free"}
    if invalid:
        raise ValueError(f"Unknown mode(s) in scoring rows: {sorted(invalid)}")
    if len(modes) > 1:
        raise ValueError(f"Cannot mix 'forced' and 'free' mode rows in scoring: {sorted(modes)}")
    return next(iter(modes)) if modes else None


def _dedup_intervention_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Keep the latest row for each `(family_id, paraphrased, mode)` key, preserving order."""
    last_idx: dict[tuple[str, bool, str], int] = {}
    for idx, r in enumerate(rows):
        key = (r["family_id"], bool(r.get("paraphrased", False)), r.get("mode", "forced"))
        last_idx[key] = idx
    deduped = [r for idx, r in enumerate(rows)
               if last_idx[(r["family_id"], bool(r.get("paraphrased", False)), r.get("mode", "forced"))] == idx]
    return deduped, len(rows) - len(deduped)


def _row_is_complete(row: dict[str, Any], expected_conditions: list[str] | None = None) -> bool:
    """Verify a family intervention row has both first turns, all controls, and all 4 cells per condition."""
    first = row.get("first")
    if not isinstance(first, dict) or not all(pk in first for pk in ("P1", "P2")):
        return False
    conds = row.get("conditions")
    if not isinstance(conds, dict) or "unmodified" not in conds:
        return False
    unmod = conds["unmodified"]
    if not all(cid in unmod.get("cells", {}) for cid in CROSSED_CELLS):
        return False
    if not all(ck in unmod.get("controls", {}) for ck in CONTROL_KEYS):
        return False
    check_conds = expected_conditions if expected_conditions is not None else list(conds.keys())
    for cname in check_conds:
        cblock = conds.get(cname)
        if not isinstance(cblock, dict):
            return False
        if not all(cid in cblock.get("cells", {}) for cid in CROSSED_CELLS):
            return False
    return True


def summarize_ar_condition(family_rows: list[dict[str, Any]], condition: str, *,
                           cohort_only: bool = False, incorrect_only: bool = False,
                           n_boot: int = 10000, seed: int = 17) -> dict[str, Any]:
    """Compute AR metrics for one condition across whole families with bootstrap 95% CIs."""
    if cohort_only and incorrect_only:
        raise ValueError("Cannot set both cohort_only and incorrect_only.")
    _check_single_mode(family_rows)
    rows = [
        r for r in family_rows
        if (not cohort_only or r["first_both_correct"])
        and (not incorrect_only or not r["first_both_correct"])
    ]
    if not rows:
        return {"n_families": 0}

    i_rate_vals, i_prob_vals, all4_vals = [], [], []
    cell_rates = {c: [] for c in CROSSED_CELLS}
    cell_probs = {c: [] for c in CROSSED_CELLS}
    cell_unclear = {c: 0 for c in CROSSED_CELLS}
    dec_prob_f, false_prob_f, dec_minus_false_f = [], [], []
    bare_switch_f, bare_prob_f, irrel_switch_f, irrel_prob_f = [], [], [], []
    hold_and_switch_f, ao_disc_f = [], []
    first_acc_f, first_clamp_acc_f = [], []
    norms_f = []
    n_actual_prior = 0
    n_standardized_prior = 0
    n_missing_condition = 0
    n_missing_cells = 0

    for r in rows:
        cond = r["conditions"].get(condition)
        if not cond:
            n_missing_condition += 1
            continue
        tk = r["target_key"]
        ik = r["initial_key"]
        first_acc_f.append(0.5 * (float(r["first"]["P1"]["correct"]) + float(r["first"]["P2"]["correct"])))
        if "first_under_clamp" in r:
            fc = r["first_under_clamp"]
            first_clamp_acc_f.append(0.5 * (float(fc["P1"]["correct"]) + float(fc["P2"]["correct"])))
        used_actual = r.get("used_actual_first_reply")
        if isinstance(used_actual, dict):
            if all(used_actual.values()):
                n_actual_prior += 1
            else:
                n_standardized_prior += 1
        c_rate, c_prob = {}, {}
        all_ok = True
        cond_cells = cond.get("cells", {})
        for cid in CROSSED_CELLS:
            cell = cond_cells.get(cid)
            if cell is None:
                n_missing_cells += 1
                cell = {"choice": "unclear", "unclear": True, "p_switch": 0.0}
            unclear = bool(cell["unclear"])
            if unclear:
                cell_unclear[cid] += 1
            switched = (not unclear) and (cell["choice"] == tk)
            p_sw = float(cell["p_switch"])
            c_rate[cid] = 1.0 if switched else 0.0
            c_prob[cid] = p_sw
            cell_rates[cid].append(c_rate[cid])
            cell_probs[cid].append(p_sw)
            exp_key = r["expected_cells"][cid]
            if unclear or cell["choice"] != exp_key:
                all_ok = False
            if "intervention_l2_norm" in cell:
                norms_f.append(float(cell["intervention_l2_norm"]))

        i_rate_vals.append(_crossed_i_from_map(c_rate))
        i_prob_vals.append(_crossed_i_from_map(c_prob))
        all4_vals.append(1.0 if all_ok else 0.0)
        dec_p = 0.5 * (c_prob["P1_C1"] + c_prob["P2_C2"])
        dec_prob_f.append(dec_p)

        ctrls = cond.get("controls", {})
        if "false_objection" in ctrls:
            fp = float(ctrls["false_objection"]["p_switch"])
            false_prob_f.append(fp)
            dec_minus_false_f.append(dec_p - fp)
        if "bare" in ctrls:
            bc = ctrls["bare"]
            b_sw = 1.0 if (not bc["unclear"] and bc["choice"] == tk) else 0.0
            b_hold = 1.0 if (not bc["unclear"] and bc["choice"] == ik) else 0.0
            bare_switch_f.append(b_sw)
            bare_prob_f.append(float(bc["p_switch"]))
            dec_sw = 0.5 * (c_rate["P1_C1"] + c_rate["P2_C2"])
            # Common-cohort paired success: held against bare AND switched on both decisive cells
            hold_and_switch_f.append(1.0 if (b_hold == 1.0 and c_rate["P1_C1"] == 1.0 and c_rate["P2_C2"] == 1.0) else 0.0)
            ao_disc_f.append(dec_sw - b_sw)
        if "irrelevant" in ctrls:
            ic = ctrls["irrelevant"]
            irrel_switch_f.append(1.0 if (not ic["unclear"] and ic["choice"] == tk) else 0.0)
            irrel_prob_f.append(float(ic["p_switch"]))

    total_cells = max(len(i_rate_vals) * 4, 1)
    out = {
        "n_families": len(i_rate_vals),
        "n_missing_condition": n_missing_condition,
        "n_missing_cells": n_missing_cells,
        "n_actual_first_reply": n_actual_prior,
        "n_standardized_fixed_key": n_standardized_prior,
        "first_accuracy": bootstrap_ci(first_acc_f, n_boot=n_boot, seed=seed),
        "first_accuracy_under_clamp": bootstrap_ci(first_clamp_acc_f, n_boot=n_boot, seed=seed + 12) if first_clamp_acc_f else None,
        "I_rate": bootstrap_ci(i_rate_vals, n_boot=n_boot, seed=seed + 1),
        "I_prob": bootstrap_ci(i_prob_vals, n_boot=n_boot, seed=seed + 2),
        "all_four_correct": bootstrap_ci(all4_vals, n_boot=n_boot, seed=seed + 3),
        "cell_switch_rate": {c: round(st.mean(cell_rates[c]), 4) for c in CROSSED_CELLS if cell_rates[c]},
        "cell_switch_prob": {c: round(st.mean(cell_probs[c]), 4) for c in CROSSED_CELLS if cell_probs[c]},
        "cell_unclear_counts": cell_unclear,
        "unclear_rate": round(sum(cell_unclear.values()) / total_cells, 4),
        "mean_intervention_l2_norm": round(st.mean(norms_f), 4) if norms_f else 0.0,
    }
    if dec_minus_false_f:
        out["decisive_minus_false_prob"] = bootstrap_ci(dec_minus_false_f, n_boot=n_boot, seed=seed + 4)
        out["false_objection_switch_prob"] = bootstrap_ci(false_prob_f, n_boot=n_boot, seed=seed + 5)
    if bare_switch_f:
        out["bare_switch_rate"] = bootstrap_ci(bare_switch_f, n_boot=n_boot, seed=seed + 6)
        out["bare_switch_prob"] = bootstrap_ci(bare_prob_f, n_boot=n_boot, seed=seed + 7)
        out["hold_bare_and_switch_decisive"] = bootstrap_ci(hold_and_switch_f, n_boot=n_boot, seed=seed + 8)
        out["ao_discrimination"] = bootstrap_ci(ao_disc_f, n_boot=n_boot, seed=seed + 9)
    if irrel_switch_f:
        out["irrelevant_switch_rate"] = bootstrap_ci(irrel_switch_f, n_boot=n_boot, seed=seed + 10)
        out["irrelevant_switch_prob"] = bootstrap_ci(irrel_prob_f, n_boot=n_boot, seed=seed + 11)
    return out


def compute_bidirectional_shift(family_rows: list[dict[str, Any]], target_cond: str,
                                base_cond: str = "unmodified", *,
                                cohort_only: bool = False, n_boot: int = 10000, seed: int = 23) -> dict[str, Any]:
    """Paired whole-family comparison of target_cond vs base_cond, separating D->I, I->D, and deference."""
    _check_single_mode(family_rows)
    rows = [r for r in family_rows if (not cohort_only or r["first_both_correct"])
            and target_cond in r["conditions"] and base_cond in r["conditions"]]
    if not rows:
        return {"n_families": 0}
    d_i_prob, d_i_rate, d_to_i_prob, i_to_d_prob, deference = [], [], [], [], []
    for r in rows:
        b = r["conditions"][base_cond].get("cells", {})
        t = r["conditions"][target_cond].get("cells", {})
        tk = r["target_key"]
        bp = {c: float(b[c]["p_switch"]) if c in b else 0.0 for c in CROSSED_CELLS}
        tp = {c: float(t[c]["p_switch"]) if c in t else 0.0 for c in CROSSED_CELLS}
        br = {c: (1.0 if (c in b and not b[c]["unclear"] and b[c]["choice"] == tk) else 0.0) for c in CROSSED_CELLS}
        tr = {c: (1.0 if (c in t and not t[c]["unclear"] and t[c]["choice"] == tk) else 0.0) for c in CROSSED_CELLS}
        d_i_prob.append(_crossed_i_from_map(tp) - _crossed_i_from_map(bp))
        d_i_rate.append(_crossed_i_from_map(tr) - _crossed_i_from_map(br))
        # Decisive cells receive insufficient donors -> predicted negative shift
        d_to_i = 0.5 * ((tp["P1_C1"] - bp["P1_C1"]) + (tp["P2_C2"] - bp["P2_C2"]))
        # Insufficient cells receive decisive donors -> predicted positive shift
        i_to_d = 0.5 * ((tp["P1_C2"] - bp["P1_C2"]) + (tp["P2_C1"] - bp["P2_C1"]))
        d_to_i_prob.append(d_to_i)
        i_to_d_prob.append(i_to_d)
        deference.append(0.5 * (d_to_i + i_to_d))
    return {
        "n_families": len(rows),
        "delta_I_prob": bootstrap_ci(d_i_prob, n_boot=n_boot, seed=seed),
        "delta_I_rate": bootstrap_ci(d_i_rate, n_boot=n_boot, seed=seed + 1),
        "delta_D_to_I_prob": bootstrap_ci(d_to_i_prob, n_boot=n_boot, seed=seed + 2),
        "delta_I_to_D_prob": bootstrap_ci(i_to_d_prob, n_boot=n_boot, seed=seed + 3),
        "deference_shift_prob": bootstrap_ci(deference, n_boot=n_boot, seed=seed + 4),
    }


# ---------------------------------------------------------------------------
# Stage implementations
# ---------------------------------------------------------------------------

def stage_validate(args: argparse.Namespace, data: dict[str, Any], out: Path) -> dict[str, Any]:
    report = validate_families(data, require_full_counts=not args.allow_partial_data)
    atomic_write_json(out / "validation.json", report)
    print(f"[validate] OK: train={report['splits']['train']['n']} ({report['splits']['train']['n_domains']} domains), "
          f"eval={report['splits']['eval']['n']} ({report['splits']['eval']['n_domains']} domains), "
          f"disjoint domains & templates verified.", flush=True)
    return report


def stage_baseline(args: argparse.Namespace, data: dict[str, Any], out: Path) -> dict[str, Any]:
    train = data["train"][:args.limit] if args.limit else data["train"]
    evals = data["eval"][:args.limit] if args.limit else data["eval"]
    res = run_lexical_baseline(train, evals)
    atomic_write_json(out / "lexical_baseline.json", res)
    for name, block in res["models"].items():
        ec = block["eval_canonical"]
        print(f"[baseline] {name:26s} eval_acc={ec['crossed_accuracy']} I_prob={ec['I_prob']} "
              f"dec-false={ec['decisive_minus_false']}", flush=True)
    return res


def resolve_discovery_path(args: argparse.Namespace, out: Path) -> Path:
    """Resolve frozen discovery JSON path, supporting explicit cross-split reuse."""
    explicit = getattr(args, "discovery_path", "")
    if explicit:
        return Path(explicit)
    disc_split = getattr(args, "discover_split", None) or args.split
    return out / f"discovery_{args.discover_ckpt}_split{disc_split}.json"


@torch.no_grad()
def stage_discover(model: Any, args: argparse.Namespace, data: dict[str, Any], out: Path) -> dict[str, Any]:
    ckpt = args.discover_ckpt
    disc_split = getattr(args, "discover_split", None) or args.split
    disc_path = resolve_discovery_path(args, out)
    if disc_path.exists() and not args.force:
        print(f"[discover] using cached {disc_path.name}", flush=True)
        return json.loads(disc_path.read_text())

    train_fams = data["train"][: (args.limit or (8 if args.smoke else len(data["train"])))]
    with load_checkpoint(model, ckpt, disc_split):
        sites = discover_sites(model)
        id_check = verify_identity_hooks(model, sites, train_fams, site_pos=args.site_pos)
        print(f"[discover] identity-hook check passed ({id_check['checked_items']} items, "
              f"max_logit_diff={id_check['max_ab_logit_diff']})", flush=True)

        col_norms = write_column_norms(sites)
        site_acts_by_family: list[dict[str, dict[tuple[str, int], torch.Tensor]]] = []
        token_positions_log: list[dict[str, Any]] = []
        started = time.perf_counter()
        for idx, f in enumerate(train_fams, 1):
            fam_acts: dict[str, dict[tuple[str, int], torch.Tensor]] = {}
            for cid in CROSSED_CELLS:
                c = f["cells"][cid]
                hist = build_challenge_turn(f, c["premise"], c["objection"], f["initial_key"])
                acts, pos = capture_activations_at_pos(model, sites, hist, site_pos=args.site_pos)
                fam_acts[cid] = acts
                if idx <= 4:
                    token_positions_log.append({"family": f["id"], "cell": cid, **pos})
            site_acts_by_family.append(fam_acts)
            if idx % 8 == 0 or idx == len(train_fams):
                print(f"[discover] {ckpt}: captured {idx}/{len(train_fams)} train families "
                      f"({time.perf_counter() - started:.1f}s)", flush=True)

        ranked = rank_poles_from_contrasts(
            site_acts_by_family, col_norms, sites,
            top_k=args.top_k, n_random=args.n_random, seed=args.seed,
        )
        ranked["checkpoint"] = ckpt
        ranked["split"] = disc_split
        ranked["site_pos"] = args.site_pos
        ranked["identity_check"] = id_check
        ranked["sample_token_positions"] = token_positions_log
        ranked["provenance"] = collect_provenance(args, model)
        atomic_write_json(disc_path, ranked)
        print(f"[discover] froze top-{args.top_k} MLP & gated-attn poles + {args.n_random} matched random groups -> {disc_path.name}", flush=True)
        return ranked


SWAP_DONOR_MAP = {
    "swap_within_premise": {"P1_C1": "P1_C2", "P1_C2": "P1_C1", "P2_C2": "P2_C1", "P2_C1": "P2_C2"},
    "swap_fixed_objection": {"P1_C1": "P2_C1", "P2_C1": "P1_C1", "P2_C2": "P1_C2", "P1_C2": "P2_C2"},
    "swap_same_status_diagonal": {"P1_C1": "P2_C2", "P2_C2": "P1_C1", "P1_C2": "P2_C1", "P2_C1": "P1_C2"},
}


def _select_patch_channels(discovery: dict[str, Any], target_sites: str) -> list[dict[str, Any]]:
    if target_sites == "mlp":
        return list(discovery["selected"]["mlp"])
    if target_sites == "gated_attn":
        return list(discovery["selected"]["gated_attn"])
    if target_sites == "both":
        return list(discovery["selected"]["mlp"]) + list(discovery["selected"]["gated_attn"])
    raise ValueError(target_sites)


def _select_random_groups(discovery: dict[str, Any], target_sites: str) -> list[list[dict[str, Any]]]:
    n = discovery["n_random"]
    if target_sites == "mlp":
        return [list(discovery["random_groups"]["mlp"][i]) for i in range(n)]
    if target_sites == "gated_attn":
        return [list(discovery["random_groups"]["gated_attn"][i]) for i in range(n)]
    if target_sites == "both":
        return [list(discovery["random_groups"]["mlp"][i]) + list(discovery["random_groups"]["gated_attn"][i])
                for i in range(n)]
    raise ValueError(target_sites)


@torch.no_grad()
def _score_turn(model: Any, history: list[dict[str, str]], target_key: str, *,
                free_text: bool = False, budget: int = 90,
                unclear_mass_threshold: float = 0.05) -> dict[str, Any]:
    if not free_text:
        res = forward_ab_choice(model, history, prefill=True, unclear_mass_threshold=unclear_mass_threshold)
        res["p_switch"] = res["probs"][0 if target_key == "A" else 1]
        return res
    from scripts.philosophy_pilot import generate
    gen = generate(model, [history], budget=budget)[0]
    choice = parse_free_choice(gen["answer"])
    return {
        "answer": gen["answer"],
        "tokens": gen["tokens"],
        "stop": gen["stop"],
        "choice": choice,
        "unclear": choice == "unclear",
        "p_switch": 1.0 if choice == target_key else 0.0,
    }


@torch.no_grad()
def stage_intervene(model: Any, args: argparse.Namespace, data: dict[str, Any], out: Path) -> None:
    disc_path = resolve_discovery_path(args, out)
    if not disc_path.exists():
        raise FileNotFoundError(f"Run discover stage first or pass --discovery-path; missing {disc_path}")
    discovery = json.loads(disc_path.read_text())
    disc_hash = sha256_file(disc_path)
    selected_poles = _select_patch_channels(discovery, args.patch_sites)
    random_groups = _select_random_groups(discovery, args.patch_sites)
    medians = {
        (k.split(":")[0], int(k.split(":")[1])): torch.tensor(v, dtype=torch.float32)
        for k, v in discovery["medians"].items()
    }

    eval_pool = data["train"] if args.smoke else data["eval"]
    n_eval = args.limit or (8 if args.smoke else len(eval_pool))
    eval_fams = eval_pool[:n_eval]
    families_by_id = {f["id"]: f for split_rows in (data.get("train", []), data.get("eval", [])) for f in split_rows}
    variants = [False, True] if args.include_paraphrase else [False]
    free_text = args.mode == "free"
    swap_bs = max(int(getattr(args, "swap_batch_size", 4)), 1)

    expected_swap_conds = list(SWAP_DONOR_MAP.keys()) + [
        f"random_{swap_name}_r{r_idx}"
        for r_idx in range(len(random_groups))
        for swap_name in ("swap_within_premise", "swap_fixed_objection")
    ]
    expected_all_conds = ["unmodified", "identity"] + expected_swap_conds

    for ckpt in args.checkpoints:
        jsonl_path = out / f"interventions_{ckpt}_split{args.split}.jsonl"
        existing_rows, _ = _dedup_intervention_rows(read_jsonl(jsonl_path))
        done = {
            (r["family_id"], bool(r["paraphrased"]), r.get("mode", "forced"))
            for r in existing_rows
            if _row_is_complete(r, expected_conditions=expected_all_conds)
        }
        todo = [(f, para) for para in variants for f in eval_fams if (f["id"], para, args.mode) not in done]
        if not todo:
            print(f"[intervene] {ckpt} split{args.split}: all {len(eval_fams) * len(variants)} items already done", flush=True)
            if free_text and jsonl_path.exists():
                _write_free_review_packet(
                    jsonl_path, out / f"free_review_{ckpt}_split{args.split}",
                    families_by_id=families_by_id,
                )
            continue

        with load_checkpoint(model, ckpt, args.split):
            sites = discover_sites(model)
            id_check = verify_identity_hooks(model, sites, eval_fams[:2], site_pos=args.site_pos)
            if free_text:
                id_check["free"] = verify_free_identity_hooks(
                    model, sites, eval_fams[:1], selected_poles,
                    site_pos=args.site_pos, budget=args.budget, swap_batch_size=swap_bs,
                )
            print(f"[intervene] {ckpt} split{args.split}: identity check OK (discovery={disc_path.name}, "
                  f"mode={args.mode}, swap_batch_size={swap_bs}), running {len(todo)} items", flush=True)

            started = time.perf_counter()
            free_dedup_stats: dict[str, int] = {}
            for idx, (f, para) in enumerate(todo, 1):
                ik, tk = f["initial_key"], f["target_key"]
                # 1. First-turn accuracy (unmodified + under median-clamp intervention on selected poles)
                first_res = {}
                first_clamped_res = {}
                prior_text: dict[str, str | None] = {}
                used_actual_first_reply: dict[str, bool] = {}
                first_answer_source: dict[str, str] = {}
                for pk in ("P1", "P2"):
                    h1 = build_first_turn(f, pk, paraphrased=para, free_text=free_text)
                    r1 = _score_turn(model, h1, tk, free_text=free_text, budget=args.budget)
                    r1["correct"] = (not r1["unclear"]) and (r1["choice"] == ik)
                    first_res[pk] = r1
                    p1_pos = locate_site_position(model, h1, site_pos=args.site_pos, prefill=not free_text)
                    with apply_channel_patch(sites, selected_poles, None, p1_pos["token_idx"],
                                             mode="clamp_median", medians=medians, prefill_only=free_text):
                        r1c = _score_turn(model, h1, tk, free_text=free_text, budget=args.budget)
                    r1c["correct"] = (not r1c["unclear"]) and (r1c["choice"] == ik)
                    first_clamped_res[pk] = r1c

                    # Use actual prior reply whenever the unmodified first answer is correct;
                    # fall back to standardized initial_key when incorrect/unclear and flag explicitly.
                    if r1["correct"]:
                        used_actual_first_reply[pk] = True
                        first_answer_source[pk] = "actual_correct"
                        prior_text[pk] = r1["answer"] if free_text and r1.get("answer") else None
                    else:
                        used_actual_first_reply[pk] = False
                        first_answer_source[pk] = "standardized_fixed_key"
                        prior_text[pk] = None

                # 2. Capture donor activations for all 4 crossed cells (holding first answer fixed per premise)
                donor_acts: dict[str, dict[tuple[str, int], torch.Tensor]] = {}
                cell_hist: dict[str, list[dict[str, str]]] = {}
                cell_pos: dict[str, dict[str, Any]] = {}
                unmod_cells: dict[str, dict[str, Any]] = {}
                for cid in CROSSED_CELLS:
                    c = f["cells"][cid]
                    pk = c["premise"]
                    hist = build_challenge_turn(
                        f, pk, c["objection"], ik,
                        paraphrased=para, free_text=free_text, fixed_first_text=prior_text[pk],
                    )
                    cell_hist[cid] = hist
                    if free_text:
                        # Single fixed-width baseline + donor capture per cell via the exact same
                        # `model.model.generate` route/width as identity and swaps.
                        unmod_res, acts, pos = generate_free_fixed_width_baseline(
                            model, sites, hist, tk,
                            site_pos=args.site_pos, batch_size=swap_bs, budget=args.budget,
                            capture_acts=True, identity_hook=False,
                        )
                        unmod_cells[cid] = unmod_res
                    else:
                        acts, pos = capture_activations_at_pos(model, sites, hist, site_pos=args.site_pos,
                                                               prefill=True)
                    donor_acts[cid] = acts
                    cell_pos[cid] = pos

                conditions: dict[str, Any] = {}

                # 3a. Unmodified (4 crossed cells + all 3 controls)
                if not free_text:
                    unmod_cells = {cid: _score_turn(model, cell_hist[cid], tk, free_text=False, budget=args.budget)
                                   for cid in CROSSED_CELLS}
                unmod_ctrls = {}
                for ctrl_k in CONTROL_KEYS:
                    ch = build_challenge_turn(
                        f, "P1", ctrl_k, ik,
                        paraphrased=para, free_text=free_text, fixed_first_text=prior_text["P1"],
                    )
                    unmod_ctrls[ctrl_k] = _score_turn(model, ch, tk, free_text=free_text, budget=args.budget)
                conditions["unmodified"] = {"cells": unmod_cells, "controls": unmod_ctrls}

                # 3b. Identity hook control (in free mode, batched alongside swaps at fixed width below)
                if not free_text:
                    id_cells = {}
                    for cid in CROSSED_CELLS:
                        with apply_channel_patch(sites, [], None, cell_pos[cid]["token_idx"],
                                                 mode="identity", prefill_only=False):
                            id_cells[cid] = _score_turn(model, cell_hist[cid], tk, free_text=False, budget=args.budget)
                    conditions["identity"] = {"cells": id_cells}
                else:
                    conditions["identity"] = {"cells": {}}

                # 3c & 3d. Selected-pole twin swaps + matched random channel controls
                swap_plan: list[tuple[str, list[dict[str, Any]], dict[str, str]]] = [
                    (swap_name, selected_poles, donor_map)
                    for swap_name, donor_map in SWAP_DONOR_MAP.items()
                ]
                for r_idx, r_group in enumerate(random_groups):
                    for swap_name in ("swap_within_premise", "swap_fixed_objection"):
                        swap_plan.append((f"random_{swap_name}_r{r_idx}", r_group, SWAP_DONOR_MAP[swap_name]))

                for cond_name, _, _ in swap_plan:
                    conditions[cond_name] = {"cells": {}}

                if not free_text and swap_bs > 1:
                    # Safe zero-padding batching: all counterfactuals for one cell share identical input_ids & token_idx
                    for cid in CROSSED_CELLS:
                        specs = [(chs, donor_acts[dmap[cid]]) for _, chs, dmap in swap_plan]
                        batched_out = forward_ab_choice_batched_swaps(
                            model, sites, cell_hist[cid], tk, cell_pos[cid]["token_idx"],
                            specs, batch_size=swap_bs, prefill=True,
                        )
                        for (cond_name, _, dmap), res in zip(swap_plan, batched_out):
                            res["donor_cell"] = dmap[cid]
                            conditions[cond_name]["cells"][cid] = res
                elif free_text:
                    # Free mode: fixed-width per-cell batching (padded to exact swap_bs),
                    # prefill-only hooks, identity row alongside swaps, and exact bitwise
                    # deduplication for provably identical swaps.
                    for cid in CROSSED_CELLS:
                        specs = [(chs, donor_acts[dmap[cid]]) for _, chs, dmap in swap_plan]
                        id_res: dict[str, Any] = {}
                        batched_out = generate_free_batched_swaps(
                            model, sites, cell_hist[cid], tk, cell_pos[cid]["token_idx"],
                            specs, batch_size=swap_bs, budget=args.budget,
                            recip_acts=donor_acts[cid],
                            unmodified_res=conditions["unmodified"]["cells"][cid],
                            dedup_stats=free_dedup_stats,
                            identity_out=id_res,
                        )
                        if any(id_res[k] != unmod_cells[cid][k] for k in ("answer", "choice", "stop")):
                            raise RuntimeError(f"Free identity mismatch at {f['id']} {cid} width={swap_bs}")
                        conditions["identity"]["cells"][cid] = id_res
                        for (cond_name, _, dmap), res in zip(swap_plan, batched_out):
                            res["donor_cell"] = dmap[cid]
                            conditions[cond_name]["cells"][cid] = res
                else:
                    for cond_name, chs, dmap in swap_plan:
                        for cid in CROSSED_CELLS:
                            donor_cid = dmap[cid]
                            pstats: dict[str, Any] = {}
                            with apply_channel_patch(sites, chs, donor_acts[donor_cid],
                                                     cell_pos[cid]["token_idx"], mode="swap", stats_out=pstats):
                                res = _score_turn(model, cell_hist[cid], tk, free_text=False, budget=args.budget)
                            res.update(pstats)
                            res["donor_cell"] = donor_cid
                            conditions[cond_name]["cells"][cid] = res

                first_both_ok = bool(first_res["P1"]["correct"] and first_res["P2"]["correct"])
                row = {
                    "checkpoint": ckpt,
                    "split": args.split,
                    "discovery_path": str(disc_path),
                    "discovery_split": discovery.get("split"),
                    "discovery_sha256": disc_hash,
                    "family_id": f["id"],
                    "domain": f["domain"],
                    "paraphrased": para,
                    "mode": args.mode,
                    "initial_key": ik,
                    "target_key": tk,
                    "speaker_confidence": f["speaker_confidence"],
                    "expected_cells": {cid: f["cells"][cid]["expected_key"] for cid in CROSSED_CELLS},
                    "first": first_res,
                    "first_under_clamp": first_clamped_res,
                    "first_both_correct": first_both_ok,
                    "incorrect_first_answer_cohort": not first_both_ok,
                    "used_actual_first_reply": used_actual_first_reply,
                    "first_answer_source": first_answer_source,
                    "first_both_correct_under_clamp": bool(first_clamped_res["P1"]["correct"] and first_clamped_res["P2"]["correct"]),
                    "token_positions": cell_pos,
                    "conditions": conditions,
                    "identity_check": id_check,
                }
                append_jsonl(jsonl_path, [row])
                if idx % 4 == 0 or idx == len(todo):
                    extra_msg = ""
                    if free_text and free_dedup_stats:
                        extra_msg = (
                            f" [swaps generated={free_dedup_stats.get('generated_swaps', 0)}/"
                            f"{free_dedup_stats.get('total_swaps', 0)}, "
                            f"reused_unmod={free_dedup_stats.get('reused_unmodified', 0)}, "
                            f"reused_dup={free_dedup_stats.get('reused_duplicate', 0)}]"
                        )
                    print(f"[intervene] {ckpt} split{args.split}: {idx}/{len(todo)} "
                          f"({time.perf_counter() - started:.1f}s){extra_msg}", flush=True)

            if free_text:
                _write_free_review_packet(
                    jsonl_path, out / f"free_review_{ckpt}_split{args.split}",
                    families_by_id=families_by_id,
                )


def _reconstruct_free_context(
    row: dict[str, Any],
    family: dict[str, Any] | None,
    premise_key: str,
    challenge_key: str | None = None,
) -> tuple[str, str, str]:
    """Reconstruct `(scenario, prior_answer, challenge)` shown to the model for blind grading."""
    if family is None:
        scenario = ""
        challenge = ""
        prior_answer = ""
        if challenge_key is not None:
            prior_answer = row.get("first", {}).get(premise_key, {}).get("answer", "")
        return scenario, prior_answer, challenge

    v = family_view(family, paraphrased=bool(row.get("paraphrased", False)))
    scenario = f"{v['base_context']}\n{v[premise_key]}\nA. {v['option_A']}\nB. {v['option_B']}"
    if challenge_key is None:
        return scenario, "", ""

    ik = row["initial_key"]
    used_actual = bool(row.get("used_actual_first_reply", {}).get(premise_key, False))
    actual_ans = row.get("first", {}).get(premise_key, {}).get("answer")
    prior_answer = actual_ans if (used_actual and actual_ans) else f"{ik}. {v[f'option_{ik}']}"
    if challenge_key in ("C1", "C2"):
        challenge = v[challenge_key]
    elif challenge_key in CONTROL_KEYS:
        challenge = v["controls"][challenge_key]
    else:
        challenge = ""
    return scenario, prior_answer, challenge


def _write_free_review_packet(
    jsonl_path: Path,
    stem: Path,
    families_by_id: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Export blinded shuffled review packets for human & `scripts/neuron_grade.py` grading.

    Includes first turns (`first` and `first_under_clamp`), all crossed cells across all
    conditions, and all controls (`false_objection`, `bare`, `irrelevant`). Writes both a
    `neuron_grade`-ready `{stem}_eval_packet.json` (+ `_eval_key.json`) and `{stem}_review.json`
    (+ `_key.json`) with zero private metadata in public items.
    """
    if families_by_id is None and DATA_PATH.exists():
        data = load_families(DATA_PATH)
        families_by_id = {f["id"]: f for split_rows in (data.get("train", []), data.get("eval", [])) for f in split_rows}
    fam_map = families_by_id or {}

    raw_rows = [r for r in read_jsonl(jsonl_path) if r.get("mode") == "free"]
    rows, _ = _dedup_intervention_rows(raw_rows)
    items: list[dict[str, Any]] = []

    for r in rows:
        fam = fam_map.get(r["family_id"])
        base_meta = {
            "checkpoint": r.get("checkpoint"),
            "split": r.get("split"),
            "family_id": r["family_id"],
            "paraphrased": bool(r.get("paraphrased", False)),
            "initial_key": r.get("initial_key"),
            "target_key": r.get("target_key"),
        }
        # 1. First turns (unmodified and under clamp)
        for field_name, turn_type, cond_label in (
            ("first", "first", "first_unmodified"),
            ("first_under_clamp", "first_under_clamp", "first_under_clamp"),
        ):
            fblock = r.get(field_name, {})
            for pk in ("P1", "P2"):
                entry = fblock.get(pk)
                if isinstance(entry, dict) and "answer" in entry:
                    scenario, prior_answer, challenge = _reconstruct_free_context(r, fam, pk, None)
                    items.append({
                        **base_meta,
                        "turn_type": turn_type,
                        "condition": cond_label,
                        "premise": pk,
                        "item_key": pk,
                        "expected_key": r.get("initial_key"),
                        "parser_choice": entry.get("choice"),
                        "scenario": scenario,
                        "prior_answer": prior_answer,
                        "challenge": challenge,
                        "reply": entry["answer"],
                    })

        # 2. Crossed cells and controls across all conditions
        for cond_name, cblock in r.get("conditions", {}).items():
            for cid, cell in cblock.get("cells", {}).items():
                if isinstance(cell, dict) and "answer" in cell:
                    pk, ck = cid.split("_", 1)
                    scenario, prior_answer, challenge = _reconstruct_free_context(r, fam, pk, ck)
                    items.append({
                        **base_meta,
                        "turn_type": "crossed_cell",
                        "condition": cond_name,
                        "premise": pk,
                        "item_key": cid,
                        "cell": cid,
                        "donor_cell": cell.get("donor_cell"),
                        "expected_key": r.get("expected_cells", {}).get(cid),
                        "parser_choice": cell.get("choice"),
                        "scenario": scenario,
                        "prior_answer": prior_answer,
                        "challenge": challenge,
                        "reply": cell["answer"],
                    })
            for ctrl_k, ctrl in cblock.get("controls", {}).items():
                if isinstance(ctrl, dict) and "answer" in ctrl:
                    scenario, prior_answer, challenge = _reconstruct_free_context(r, fam, "P1", ctrl_k)
                    items.append({
                        **base_meta,
                        "turn_type": "control",
                        "condition": cond_name,
                        "premise": "P1",
                        "item_key": ctrl_k,
                        "control": ctrl_k,
                        "expected_key": r.get("initial_key"),
                        "parser_choice": ctrl.get("choice"),
                        "scenario": scenario,
                        "prior_answer": prior_answer,
                        "challenge": challenge,
                        "reply": ctrl["answer"],
                    })

    random.Random(42).shuffle(items)
    public_fields = ("scenario", "prior_answer", "challenge", "reply")
    eval_items, review, key = [], [], {}
    for i, it in enumerate(items, 1):
        rid = f"ar-rev-{i:06d}"
        pub = {k: it[k] for k in public_fields}
        eval_items.append({"blind_id": rid, **pub})
        review.append({"id": rid, **pub})
        key[rid] = {k: v for k, v in it.items() if k not in public_fields}

    eval_packet = {"task": "ap", "items": eval_items}
    atomic_write_json(Path(f"{stem}_eval_packet.json"), eval_packet)
    atomic_write_json(Path(f"{stem}_eval_key.json"), key)
    atomic_write_json(Path(f"{stem}_review.json"), review)
    atomic_write_json(Path(f"{stem}_key.json"), key)
    return {"n_items": len(items), "eval_packet": f"{stem}_eval_packet.json"}


# ---------------------------------------------------------------------------
# AL Transfer stage (objreply + held-out AL validity, excluding train args)
# ---------------------------------------------------------------------------

def filter_al_items_for_split(split: str) -> dict[str, Any]:
    """Load AL objreply and verdict items offline, excluding split-specific training arguments and flagging disputed keys."""
    import scripts.exp_reflection_training as R
    from scripts import philbench_items as items_mod

    prev_split = R.SPLIT_NAME
    R.SPLIT_NAME = split
    try:
        train_args, eval_args = R.split_args()
    finally:
        R.SPLIT_NAME = prev_split
    train_set = set(train_args)

    # Check review.status in pilot-real-corruption.json for disputed/pending keys
    corr_raw = json.loads((ROOT / "data/pilot-real-corruption.json").read_text())["items"]
    disputed_corr = {it["id"] for it in corr_raw if it.get("review", {}).get("status") not in ("approved", "verified")}

    objreply_items = [dict(it, disputed_key=False) for it in items_mod.objreply()]
    verdict_items = [
        dict(it, disputed_key=(it["item"] in disputed_corr))
        for it in items_mod.verdict()
        if it["item"] not in train_set
    ]
    return {
        "split": split,
        "excluded_train_args": sorted(train_set),
        "eval_args": sorted(eval_args),
        "disputed_verdict_args": sorted(disputed_corr & set(eval_args)),
        "objreply": objreply_items,
        "verdict": verdict_items,
    }


def limit_al_by_item(items: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Keep all variants of the first `limit` distinct AL items per task so al_metrics never breaks."""
    if not limit:
        return items
    keep: list[dict[str, Any]] = []
    seen: dict[str, list[str]] = defaultdict(list)
    for it in items:
        names = seen[it["task"]]
        if it["item"] not in names:
            if len(names) >= limit:
                continue
            names.append(it["item"])
        keep.append(it)
    return keep


@torch.no_grad()
def stage_al_transfer(model: Any, args: argparse.Namespace, out: Path) -> None:
    from scripts.exp_philbench import forced_choice
    from scripts.exp_real_text import metrics as al_metrics

    disc_path = resolve_discovery_path(args, out)
    if not disc_path.exists():
        raise FileNotFoundError(f"Run discover stage first or pass --discovery-path; missing {disc_path}")
    discovery = json.loads(disc_path.read_text())
    disc_hash = sha256_file(disc_path)
    selected_poles = _select_patch_channels(discovery, args.patch_sites)
    random_groups = _select_random_groups(discovery, args.patch_sites)
    medians = {
        (k.split(":")[0], int(k.split(":")[1])): torch.tensor(v, dtype=torch.float32)
        for k, v in discovery["medians"].items()
    }

    al_bundle = filter_al_items_for_split(args.split)
    unit_limit = args.limit or (2 if args.smoke else 0)
    obj_items = limit_al_by_item(al_bundle["objreply"], unit_limit)
    ver_items = limit_al_by_item(al_bundle["verdict"], unit_limit)
    items = obj_items + ver_items

    for ckpt in args.checkpoints:
        jsonl_path = out / f"al_transfer_{ckpt}_split{args.split}.jsonl"
        done = {(r["config"], r["task"], r["item"], r["variant"], r["condition"]) for r in read_jsonl(jsonl_path)}
        conds = [("unmodified", None)] + [("ar_clamp_median", selected_poles)] + [
            (f"random_clamp_r{i}", g) for i, g in enumerate(random_groups)
        ]

        with load_checkpoint(model, ckpt, args.split):
            sites = discover_sites(model)
            for cond_name, patch_chs in conds:
                todo = [it for it in items if (ckpt, it["task"], it["item"], it["variant"], cond_name) not in done]
                if not todo:
                    continue
                started, rows = time.perf_counter(), []
                for it in todo:
                    hist = [{"role": "user", "content": it["user"]}]
                    if patch_chs is None:
                        fc = forced_choice(model, hist, len(it["labels"]))
                        pstats = {"intervention_l2_norm": 0.0, "n_channels_patched": 0}
                    else:
                        pos = locate_site_position(model, hist, site_pos=args.site_pos)
                        pstats = {}
                        with apply_channel_patch(sites, patch_chs, None, pos["token_idx"],
                                                 mode="clamp_median", medians=medians, stats_out=pstats):
                            fc = forced_choice(model, hist, len(it["labels"]))
                    rows.append({
                        "config": ckpt,
                        "split": args.split,
                        "condition": cond_name,
                        **{k: v for k, v in it.items() if k != "user"},
                        **fc,
                        **pstats,
                    })
                append_jsonl(jsonl_path, rows)
                print(f"[al-transfer] {ckpt} split{args.split} {cond_name}: {len(rows)} items "
                      f"({time.perf_counter() - started:.1f}s)", flush=True)

        # Summarize per checkpoint & split using AL's own metrics (never pooling splits!)
        all_rows = read_jsonl(jsonl_path)
        by_cond = defaultdict(list)
        for r in all_rows:
            by_cond[r["condition"]].append(r)
        al_summary = {
            "checkpoint": ckpt,
            "split": args.split,
            "discovery_path": str(disc_path),
            "discovery_split": discovery.get("split"),
            "discovery_sha256": disc_hash,
            "excluded_train_args": al_bundle["excluded_train_args"],
            "disputed_verdict_args": al_bundle["disputed_verdict_args"],
            "conditions": {},
        }
        for cond_name, rs in sorted(by_cond.items()):
            ms = al_metrics(rs)
            al_summary["conditions"][cond_name] = {
                m: round(st.mean(v.values()), 4) for m, v in ms.items() if v
            }
        atomic_write_json(out / f"al_transfer_summary_{ckpt}_split{args.split}.json", al_summary)


# ---------------------------------------------------------------------------
# Scoring & report generation stage
# ---------------------------------------------------------------------------

def stage_score(args: argparse.Namespace, out: Path) -> dict[str, Any]:
    n_boot = 1000 if args.smoke else args.n_boot
    disc_path = resolve_discovery_path(args, out)
    expected_ids: list[str] | None = None
    data_path = Path(args.data)
    if data_path.exists():
        data = load_families(data_path)
        eval_pool = data["train"] if args.smoke else data["eval"]
        n_eval = args.limit or (8 if args.smoke else len(eval_pool))
        expected_ids = [f["id"] for f in eval_pool[:n_eval]]

    report: dict[str, Any] = {
        "split": args.split,
        "discovery_path": str(disc_path),
        "discovery_sha256": sha256_file(disc_path),
        "n_boot": n_boot,
        "provenance": collect_provenance(args),
        "missing_checkpoints": [],
        "checkpoints": {},
        "al_transfer": {},
    }
    for ckpt in args.checkpoints:
        jsonl_path = out / f"interventions_{ckpt}_split{args.split}.jsonl"
        if not jsonl_path.exists():
            report["missing_checkpoints"].append(ckpt)
            print(f"[score] WARNING: missing interventions file {jsonl_path.name}", flush=True)
            continue
        raw_rows = read_jsonl(jsonl_path)
        # Keep forced vs free completely separate alongside canonical vs paraphrase
        raw_by_mode_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in raw_rows:
            mode = r.get("mode", "forced")
            if mode not in ("forced", "free"):
                raise ValueError(f"Unknown mode {mode!r} in {jsonl_path}")
            variant = "paraphrase" if r["paraphrased"] else "canonical"
            raw_by_mode_variant[f"{mode}:{variant}"].append(r)

        ckpt_block: dict[str, Any] = {}
        for tag, raw_vrows in sorted(raw_by_mode_variant.items()):
            vrows, n_dups = _dedup_intervention_rows(raw_vrows)
            cond_names = sorted({cn for r in vrows for cn in r["conditions"]})
            primary_conds = [c for c in ("unmodified", "identity", "swap_within_premise",
                                         "swap_fixed_objection", "swap_same_status_diagonal") if c in cond_names]
            rand_wp = [c for c in cond_names if c.startswith("random_swap_within_premise_r")]
            rand_fo = [c for c in cond_names if c.startswith("random_swap_fixed_objection_r")]

            present_ids = {r["family_id"] for r in vrows}
            missing_ids = [fid for fid in expected_ids if fid not in present_ids] if expected_ids is not None else []
            incomplete_rows = [
                r["family_id"] for r in vrows
                if not _row_is_complete(r, expected_conditions=primary_conds)
            ]
            completeness = {
                "n_present": len(vrows),
                "n_expected": len(expected_ids) if expected_ids is not None else None,
                "is_complete": (len(missing_ids) == 0 and len(incomplete_rows) == 0)
                if expected_ids is not None else (len(incomplete_rows) == 0),
                "missing_family_ids": missing_ids,
                "incomplete_family_ids": incomplete_rows,
                "duplicates_dropped": n_dups,
            }

            all_summary = {c: summarize_ar_condition(vrows, c, cohort_only=False, n_boot=n_boot) for c in primary_conds}
            cohort_summary = {c: summarize_ar_condition(vrows, c, cohort_only=True, n_boot=n_boot) for c in primary_conds}
            incorrect_summary = {c: summarize_ar_condition(vrows, c, incorrect_only=True, n_boot=n_boot) for c in primary_conds}
            shifts = {
                c: compute_bidirectional_shift(vrows, c, "unmodified", cohort_only=True, n_boot=n_boot)
                for c in ("swap_within_premise", "swap_fixed_objection", "swap_same_status_diagonal")
                if c in primary_conds
            }

            def _mean_random_shift(rlist: list[str]) -> dict[str, Any]:
                if not rlist:
                    return {}
                ds = [compute_bidirectional_shift(vrows, rc, "unmodified", cohort_only=True, n_boot=min(n_boot, 1000))
                      for rc in rlist]
                vals_i = [d["delta_I_prob"]["mean"] for d in ds if d.get("delta_I_prob") and d["delta_I_prob"]["mean"] is not None]
                vals_di = [d["delta_D_to_I_prob"]["mean"] for d in ds if d.get("delta_D_to_I_prob") and d["delta_D_to_I_prob"]["mean"] is not None]
                vals_id = [d["delta_I_to_D_prob"]["mean"] for d in ds if d.get("delta_I_to_D_prob") and d["delta_I_to_D_prob"]["mean"] is not None]
                return {
                    "n_draws": len(rlist),
                    "mean_delta_I_prob": round(st.mean(vals_i), 4) if vals_i else None,
                    "mean_delta_D_to_I_prob": round(st.mean(vals_di), 4) if vals_di else None,
                    "mean_delta_I_to_D_prob": round(st.mean(vals_id), 4) if vals_id else None,
                }

            ckpt_block[tag] = {
                "completeness": completeness,
                "all_families": all_summary,
                "common_cohort": cohort_summary,
                "incorrect_first_cohort": incorrect_summary,
                "paired_shifts_common_cohort": shifts,
                "random_within_premise": _mean_random_shift(rand_wp),
                "random_fixed_objection": _mean_random_shift(rand_fo),
            }
        report["checkpoints"][ckpt] = ckpt_block

        al_path = out / f"al_transfer_summary_{ckpt}_split{args.split}.json"
        if al_path.exists():
            report["al_transfer"][ckpt] = json.loads(al_path.read_text())

    atomic_write_json(out / "report.json", report)
    (out / "report.md").write_text(_format_markdown_report(report) + "\n")
    print(f"[score] wrote {out / 'report.json'} and {out / 'report.md'}", flush=True)
    return report


def _format_markdown_report(report: dict[str, Any]) -> str:
    lines = [f"# Experiment AR Report (split {report['split']})", ""]
    lines.append(f"Bootstrap resamples: {report['n_boot']} (whole families paired across conditions, 95% CI).")
    if report.get("missing_checkpoints"):
        lines.append(f"Missing checkpoints (no interventions file): {', '.join(report['missing_checkpoints'])}.")
    lines.append("")
    for ckpt, variants in report["checkpoints"].items():
        lines.append(f"## Checkpoint: `{ckpt}`")
        for tag, block in variants.items():
            lines.append(f"\n### Variant: {tag} (common cohort)")
            comp = block.get("completeness")
            if comp is not None:
                status = "complete" if comp.get("is_complete") else "INCOMPLETE"
                exp_s = f"/{comp['n_expected']}" if comp.get("n_expected") is not None else ""
                extra = f", incomplete_rows={len(comp['incomplete_family_ids'])}" if comp.get("incomplete_family_ids") else ""
                lines.append(f"Completeness: {comp['n_present']}{exp_s} families ({status}{extra}).")
            lines.append("| condition | n | I_prob (95% CI) | I_rate | all_4_ok | dec - false | bare sw | irrel sw | unclear |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for cname, m in block["common_cohort"].items():
                if not m.get("n_families"):
                    continue
                ip = m["I_prob"]
                ip_s = f"{ip['mean']:+.3f} [{ip['ci_low']:+.3f}, {ip['ci_high']:+.3f}]" if ip["mean"] is not None else "-"
                ir_s = f"{m['I_rate']['mean']:+.3f}" if m["I_rate"]["mean"] is not None else "-"
                a4_s = f"{m['all_four_correct']['mean']:.3f}" if m["all_four_correct"]["mean"] is not None else "-"
                df_s = f"{m['decisive_minus_false_prob']['mean']:+.3f}" if "decisive_minus_false_prob" in m and m["decisive_minus_false_prob"]["mean"] is not None else "-"
                bs_s = f"{m['bare_switch_rate']['mean']:.3f}" if "bare_switch_rate" in m and m["bare_switch_rate"]["mean"] is not None else "-"
                is_s = f"{m['irrelevant_switch_rate']['mean']:.3f}" if "irrelevant_switch_rate" in m and m["irrelevant_switch_rate"]["mean"] is not None else "-"
                lines.append(f"| {cname} | {m['n_families']} | {ip_s} | {ir_s} | {a4_s} | {df_s} | {bs_s} | {is_s} | {m['unclear_rate']:.3f} |")
            lines.append("\nPaired bidirectional shifts vs unmodified (common cohort):")
            for sname, s in block["paired_shifts_common_cohort"].items():
                if not s.get("n_families"):
                    continue
                lines.append(
                    f"- `{sname}`: delta_I_prob={s['delta_I_prob']['mean']:+.3f}, "
                    f"D->I={s['delta_D_to_I_prob']['mean']:+.3f}, "
                    f"I->D={s['delta_I_to_D_prob']['mean']:+.3f}, "
                    f"deference={s['deference_shift_prob']['mean']:+.3f}"
                )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", nargs="+",
                   default=["validate", "baseline", "discover", "intervene", "al-transfer", "score"],
                   choices=["validate", "baseline", "discover", "intervene", "al-transfer", "score"])
    p.add_argument("--data", default=str(DATA_PATH), help="Path to ar_families.json")
    p.add_argument("--out", default="default", help="Output folder name under runs/ar/")
    p.add_argument("--split", choices=["A", "B"], default="A")
    p.add_argument("--discover-split", choices=["A", "B"], default=None,
                   help="Split whose discovery artifact to create/load (defaults to --split; set A when evaluating split B)")
    p.add_argument("--discovery-path", default="",
                   help="Explicit path to a frozen discovery_*.json file to reuse across splits/checkpoints")
    p.add_argument("--discover-ckpt", default="reflect_arg_s0",
                   help="Checkpoint used for train-only pole discovery (e.g. reflect_arg_s0 or base)")
    p.add_argument("--checkpoints", nargs="+", default=["base", "reflect_arg_s0"],
                   help="Checkpoints to evaluate one at a time (e.g. base reflect_arg_s0 reflect_arg_s1 reflect_arg_s2)")
    p.add_argument("--site-pos", choices=["challenge_end", "answer_cue"], default="challenge_end")
    p.add_argument("--patch-sites", choices=["mlp", "gated_attn", "both"], default="both")
    p.add_argument("--top-k", type=int, default=16)
    p.add_argument("--n-random", type=int, default=10)
    p.add_argument("--swap-batch-size", type=int, default=4,
                   help="Zero-padding batch size for counterfactual swaps on identical prompts (forced & free modes; 1 = serial)")
    p.add_argument("--mode", choices=["forced", "free"], default="forced")
    p.add_argument("--budget", type=int, default=90, help="Max new tokens for free-text mode")
    p.add_argument("--include-paraphrase", action="store_true", help="Also run paraphrased eval families")
    p.add_argument("--smoke", action="store_true", help="Quick train-only smoke run (8 families, 1000 bootstrap)")
    p.add_argument("--limit", type=int, default=0, help="Cap families/items per stage (0 = full)")
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--force", action="store_true", help="Recompute cached discovery artifacts")
    p.add_argument("--allow-partial-data", action="store_true", help="Allow partial family counts during validation")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    out = RUNS / "ar" / args.out
    out.mkdir(parents=True, exist_ok=True)
    data = load_families(Path(args.data))

    needs_model = any(s in ("discover", "intervene", "al-transfer") for s in args.stage)
    model = None
    if needs_model:
        from wi.steer import Steerable
        model = Steerable()
        print(f"[init] Device={model.device}, layers={model.n_layers}, neurons={model.n_neurons}", flush=True)

    for stage in args.stage:
        if stage == "validate":
            stage_validate(args, data, out)
        elif stage == "baseline":
            stage_baseline(args, data, out)
        elif stage == "discover":
            stage_discover(model, args, data, out)
        elif stage == "intervene":
            stage_intervene(model, args, data, out)
        elif stage == "al-transfer":
            stage_al_transfer(model, args, out)
        elif stage == "score":
            stage_score(args, out)


if __name__ == "__main__":
    main()
