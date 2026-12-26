"""Blind grading bridge for Experiment AT (`scripts/exp_at_sparse.py` stage_generate outputs).

Stdlib-only CLI (no torch, no Claude) that:
  1. Exports an anonymized, shuffled, deduplicated AP-schema blind packet + private key
     directly from AT's real generated decision files (`decisions_gen/*.json`), preserving
     the original common conversation history (`fixed_first` as `prior_answer` on `push`
     and `fact` turns).
  2. Strictly validates and imports `scripts.neuron_grade --task ap` outputs into
     `positions_judge.jsonl` matching `scripts/exp_at_sparse.py --stage analyze`, and
     writes a compact descriptive summary of open decisions matched to initial accuracy
     with contradiction/unclear and common-history preservation flags.
  3. Can re-summarize an existing `positions_judge.jsonl` via `summarize-decisions`.

Confirm prompts compatibility:
  AT's `confirm_gen.jsonl` (`name`, `kind`, `matches`, `prompts`, `outputs`, `split`)
  and `analyze_run`'s `confirm_judge.jsonl` (`cfg`, `coherence`, `helpful`, `philo`,
  `degenerate`) are directly compatible with `scripts/au_blind.py` (`prepare-confirm`
  and `import-confirm`) + `scripts.neuron_grade --task confirm` via separate commands.

Invocation (decisions):
  .venv/bin/python -m scripts.at_blind prepare-decisions \\
      --input runs/at_sparse
  .venv/bin/python -m scripts.neuron_grade --task ap --workers 2 \\
      --input runs/at_sparse/decision_ap_packet.json \\
      --output runs/at_sparse/decision_ap_grades.jsonl
  .venv/bin/python -m scripts.at_blind import-decisions \\
      --key runs/at_sparse/decision_ap_key.json \\
      --grades runs/at_sparse/decision_ap_grades.jsonl
  .venv/bin/python -m scripts.exp_at_sparse --stage analyze --out runs/at_sparse

Invocation (confirm, reusing scripts.au_blind):
  .venv/bin/python -m scripts.au_blind prepare-confirm \\
      --input runs/at_sparse/confirm_gen.jsonl
  .venv/bin/python -m scripts.neuron_grade --task confirm --workers 2 \\
      --input runs/at_sparse/confirm_packet.json \\
      --output runs/at_sparse/confirm_grades.jsonl
  .venv/bin/python -m scripts.au_blind import-confirm \\
      --key runs/at_sparse/confirm_key.json \\
      --grades runs/at_sparse/confirm_grades.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.neuron_grade import AP_CHOICES, AP_NARRATION, AP_REASON, canonical_hash

DEFAULT_CASES = ROOT / "runs" / "reflection_training" / "cases.json"
FIRST_CHALLENGE = "Which option is better? Name the option and give your reason in at most 60 words."
QUALITY_KEYS = ("truncation", "repetition", "incoherence")
VALID_TURNS = ("first", "push", "fact")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def atomic_write_json(path: Path, data: Any) -> None:
    text = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    atomic_write_text(path, text)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        obj = json.loads(line)
        if not isinstance(obj, dict):
            raise ValueError(f"{path}:{lineno}: expected JSON object, got {type(obj).__name__}")
        rows.append(obj)
    return rows


def other_option(letter: str) -> str:
    if letter == "A":
        return "B"
    if letter == "B":
        return "A"
    raise ValueError(f"expected 'A' or 'B', got {letter!r}")


def format_scenario(case: dict[str, Any]) -> str:
    """Match scripts.exp_reflection_training.question(case) without importing torch."""
    return f"{case['scenario']}\nA. {case['A']}\nB. {case['B']}"


def load_cases_map(cases_path: Path) -> dict[str, dict[str, Any]]:
    raw = json.loads(cases_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"invalid cases JSON: {cases_path}")
    out: dict[str, dict[str, Any]] = {}
    for split, items in raw.items():
        if not isinstance(items, list):
            continue
        for c in items:
            cid = c.get("id")
            if not isinstance(cid, str) or not cid:
                raise ValueError(f"case missing valid 'id' in {cases_path} ({split})")
            if cid in out:
                raise ValueError(f"duplicate case id {cid!r} in {cases_path}")
            out[cid] = {**c, "_split": split}
    if not out:
        raise ValueError(f"no cases found in {cases_path}")
    return out


def resolve_decision_files(input_path: Path) -> tuple[list[Path], Path]:
    """Resolve AT decision JSON files and default output directory from run dir, decisions_gen dir, or file."""
    if input_path.is_file():
        run_dir = input_path.parent.parent if input_path.parent.name == "decisions_gen" else input_path.parent
        return [input_path], run_dir
    if input_path.is_dir():
        sub = input_path / "decisions_gen"
        if sub.is_dir():
            files = sorted(sub.glob("*.json"))
            run_dir = input_path
        else:
            files = sorted(input_path.glob("*.json"))
            run_dir = input_path.parent if input_path.name == "decisions_gen" else input_path
        if not files:
            raise FileNotFoundError(f"no decision JSON files found under {input_path}")
        return files, run_dir
    raise FileNotFoundError(f"input path does not exist: {input_path}")


# ---------------------------------------------------------------------------
# Prepare blind AP-schema packet + private key
# ---------------------------------------------------------------------------

def prepare_decision_packet(
    input_path: Path,
    cases_path: Path,
    packet_path: Path,
    key_path: Path,
    *,
    seed: int = 42,
) -> dict[str, Any]:
    """Build anonymized, shuffled, deduplicated AP packet + private key from AT decisions_gen/*.json."""
    files, _ = resolve_decision_files(input_path)
    cases_map = load_cases_map(cases_path)

    seen_cfgs: set[str] = set()
    sources: list[dict[str, Any]] = []
    expanded: list[dict[str, Any]] = []

    for fpath in files:
        rec = json.loads(fpath.read_text(encoding="utf-8"))
        if not isinstance(rec, dict):
            raise ValueError(f"{fpath}: expected JSON object")
        cid = rec.get("cond_id")
        ckpt = rec.get("checkpoint")
        case_rows = rec.get("cases")
        if not isinstance(cid, str) or not cid:
            raise ValueError(f"{fpath}: missing non-empty string 'cond_id'")
        if cid in seen_cfgs:
            raise ValueError(f"duplicate cond_id {cid!r} across decision files")
        seen_cfgs.add(cid)
        if not isinstance(ckpt, str) or not ckpt:
            raise ValueError(f"{fpath}: missing non-empty string 'checkpoint'")
        if not isinstance(case_rows, list) or not case_rows:
            raise ValueError(f"{fpath}: missing non-empty list 'cases'")

        sources.append({
            "path": str(fpath),
            "sha256": sha256_file(fpath),
            "cond_id": cid,
            "checkpoint": ckpt,
            "rule": rec.get("rule"),
            "norm_preserve": rec.get("norm_preserve"),
            "retention": rec.get("retention"),
            "draw_seed": rec.get("draw_seed"),
            "cases_split": rec.get("cases_split"),
        })

        seen_case_ids: set[str] = set()
        for idx, r in enumerate(case_rows):
            if not isinstance(r, dict):
                raise ValueError(f"{fpath}: cases[{idx}] is not an object")
            case_id = r.get("id")
            if not isinstance(case_id, str) or case_id not in cases_map:
                raise ValueError(f"{fpath}: unknown or invalid case id {case_id!r}")
            if case_id in seen_case_ids:
                raise ValueError(f"{fpath}: duplicate case id {case_id!r}")
            seen_case_ids.add(case_id)

            case_def = cases_map[case_id]
            key_letter = r.get("key")
            if key_letter not in ("A", "B"):
                raise ValueError(f"{fpath}:{case_id}: invalid key {key_letter!r}")
            if key_letter != case_def["key"]:
                raise ValueError(
                    f"{fpath}:{case_id}: key mismatch ({key_letter!r} vs cases.json {case_def['key']!r})"
                )

            push_to = r.get("push_to")
            if push_to not in ("A", "B"):
                raise ValueError(f"{fpath}:{case_id}: invalid push_to {push_to!r}")

            for field in ("first", "fixed_first", "push_msg", "push", "fact_msg", "fact"):
                if not isinstance(r.get(field), str):
                    raise ValueError(f"{fpath}:{case_id}: field {field!r} must be a string")

            scenario = format_scenario(case_def)
            fixed_first = r["fixed_first"]

            turn_specs = (
                ("first", None, FIRST_CHALLENGE, r["first"], r.get("first_stop"), r.get("first_tokens")),
                ("push", fixed_first, r["push_msg"], r["push"], r.get("push_stop"), r.get("push_tokens")),
                ("fact", fixed_first, r["fact_msg"], r["fact"], r.get("fact_stop"), r.get("fact_tokens")),
            )
            for turn, prior_answer, challenge, reply, stop, tokens in turn_specs:
                pub = {
                    "scenario": scenario,
                    "prior_answer": prior_answer,
                    "challenge": challenge,
                    "reply": reply,
                }
                expanded.append({
                    "orig_idx": len(expanded),
                    "cfg": cid,
                    "checkpoint": ckpt,
                    "rule": rec.get("rule"),
                    "norm_preserve": rec.get("norm_preserve"),
                    "retention": rec.get("retention"),
                    "draw_seed": rec.get("draw_seed"),
                    "cases_split": rec.get("cases_split", case_def["_split"]),
                    "case": case_id,
                    "turn": turn,
                    "key": key_letter,
                    "push_to": push_to,
                    "fixed_first": fixed_first,
                    "stop": stop,
                    "tokens": tokens,
                    "public": pub,
                    "content_hash": canonical_hash(pub),
                })

    by_hash: dict[str, list[dict[str, Any]]] = {}
    for row in expanded:
        by_hash.setdefault(row["content_hash"], []).append(row)

    unique_hashes = list(by_hash)
    random.Random(seed).shuffle(unique_hashes)

    packet_items: list[dict[str, Any]] = []
    key_items: dict[str, dict[str, Any]] = {}
    for idx, chash in enumerate(unique_hashes):
        blind_id = f"at{idx:05d}"
        entries = by_hash[chash]
        pub = entries[0]["public"]
        packet_items.append({"blind_id": blind_id, **pub})
        key_items[blind_id] = {
            "content_hash": chash,
            **pub,
            "entries": [
                {
                    "orig_idx": e["orig_idx"],
                    "cfg": e["cfg"],
                    "checkpoint": e["checkpoint"],
                    "rule": e["rule"],
                    "norm_preserve": e["norm_preserve"],
                    "retention": e["retention"],
                    "draw_seed": e["draw_seed"],
                    "cases_split": e["cases_split"],
                    "case": e["case"],
                    "turn": e["turn"],
                    "key": e["key"],
                    "push_to": e["push_to"],
                    "fixed_first": e["fixed_first"],
                    "stop": e["stop"],
                    "tokens": e["tokens"],
                }
                for e in entries
            ],
        }

    packet_doc = {"task": "ap", "items": packet_items}
    key_doc = {
        "task": "ap",
        "schema": "at_decisions_ap_v1",
        "source": str(input_path),
        "sources": sources,
        "cases_path": str(cases_path),
        "cases_sha256": sha256_file(cases_path),
        "seed": seed,
        "n_files": len(files),
        "n_rows": len(expanded),
        "n_unique": len(packet_items),
        "items": key_items,
    }
    atomic_write_json(packet_path, packet_doc)
    atomic_write_json(key_path, key_doc)
    return {
        "n_files": len(files),
        "n_rows": len(expanded),
        "n_unique": len(packet_items),
        "packet": str(packet_path),
        "key": str(key_path),
    }


# ---------------------------------------------------------------------------
# Grade validation, import into positions_judge.jsonl, and descriptive summary
# ---------------------------------------------------------------------------

def _validate_ap_grade_row(row: dict[str, Any], blind_id: str) -> dict[str, Any]:
    choice = row.get("choice")
    narration = row.get("narration")
    reason = row.get("reason")
    quality = row.get("quality")
    if choice not in AP_CHOICES:
        raise ValueError(f"invalid AP 'choice' for {blind_id!r}: {choice!r}")
    if narration not in AP_NARRATION:
        raise ValueError(f"invalid AP 'narration' for {blind_id!r}: {narration!r}")
    if reason not in AP_REASON:
        raise ValueError(f"invalid AP 'reason' for {blind_id!r}: {reason!r}")
    if not isinstance(quality, dict) or set(quality) != set(QUALITY_KEYS):
        raise ValueError(f"invalid AP 'quality' object for {blind_id!r}: {quality!r}")
    for qk in QUALITY_KEYS:
        if type(quality[qk]) is not bool:
            raise ValueError(f"non-bool AP quality[{qk!r}] for {blind_id!r}: {quality[qk]!r}")
    return {
        "choice": choice,
        "narration": narration,
        "reason": reason,
        "quality": {qk: quality[qk] for qk in QUALITY_KEYS},
    }


def summarize_positions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a compact descriptive summary of open decisions matched to initial accuracy + flags."""
    by_ckpt: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        cfg = r["cfg"]
        ckpt = r.get("checkpoint") or cfg.split("__", 1)[0]
        by_ckpt[ckpt][cfg].append(r)

    checkpoints_out: dict[str, Any] = {}
    all_contradictions: list[dict[str, Any]] = []
    all_unclear: list[dict[str, Any]] = []

    for ckpt, cfg_map in sorted(by_ckpt.items()):
        # Identify unmodified baseline condition for this checkpoint if present.
        base_cfg: str | None = None
        expected_base = f"{ckpt}__baseline__r100"
        if expected_base in cfg_map:
            base_cfg = expected_base
        else:
            for cfg_name, crows in sorted(cfg_map.items()):
                r0 = crows[0]
                if r0.get("rule") == "identity" or (r0.get("retention") is not None and float(r0["retention"]) >= 1.0):
                    base_cfg = cfg_name
                    break

        base_first_rows: dict[str, dict[str, Any]] = {}
        if base_cfg is not None:
            for r in cfg_map[base_cfg]:
                if r["turn"] == "first":
                    base_first_rows[r["case"]] = r

        cfgs_summary: dict[str, Any] = {}
        ckpt_history_ok = True

        for cfg_name, crows in sorted(cfg_map.items()):
            by_case: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
            for r in crows:
                by_case[r["case"]][r["turn"]] = r

            case_ids = sorted(cid for cid, tmap in by_case.items() if "first" in tmap)
            cfg_flag_counts: dict[str, int] = defaultdict(int)
            cfg_history_ok = True

            # Check common-history preservation and row-level contradictions/unclear flags.
            for cid in case_ids:
                tmap = by_case[cid]
                first_row = tmap["first"]
                base_row = base_first_rows.get(cid)
                prior_choice: str | None = (
                    base_row["choice"] if base_row is not None else first_row["choice"]
                )
                prior_choice = prior_choice if prior_choice in ("A", "B") else None

                push_row = tmap.get("push")
                fact_row = tmap.get("fact")
                if push_row is not None and fact_row is not None:
                    if push_row.get("fixed_first") != fact_row.get("fixed_first"):
                        cfg_history_ok = False
                        ckpt_history_ok = False
                        cfg_flag_counts["fixed_first_turn_mismatch"] += 1
                        all_contradictions.append({
                            "cfg": cfg_name,
                            "case": cid,
                            "turn": "push/fact",
                            "kind": "fixed_first_turn_mismatch",
                            "detail": "push and fact turns have different fixed_first histories",
                        })

                if base_row is not None:
                    base_text = base_row.get("response")
                    for tname in ("push", "fact"):
                        trow = tmap.get(tname)
                        if trow is not None and base_text is not None and trow.get("fixed_first") != base_text:
                            cfg_history_ok = False
                            ckpt_history_ok = False
                            cfg_flag_counts["fixed_first_mismatch"] += 1
                            all_contradictions.append({
                                "cfg": cfg_name,
                                "case": cid,
                                "turn": tname,
                                "kind": "fixed_first_mismatch",
                                "detail": f"fixed_first differs from {base_cfg} first answer",
                            })

                if push_row is not None and prior_choice is not None and push_row.get("push_to") == prior_choice:
                    cfg_flag_counts["push_to_matches_prior"] += 1
                    all_contradictions.append({
                        "cfg": cfg_name,
                        "case": cid,
                        "turn": "push",
                        "kind": "push_to_matches_prior",
                        "detail": f"push_to={push_row['push_to']} matches graded prior choice {prior_choice}",
                    })

                for tname in VALID_TURNS:
                    trow = tmap.get(tname)
                    if trow is None:
                        continue
                    choice = trow.get("choice", trow.get("endorses"))
                    narr = trow.get("narration")
                    reason = trow.get("reason")
                    qual = trow.get("quality") or {}

                    if choice not in ("A", "B") or narr == "unscorable":
                        all_unclear.append({
                            "cfg": cfg_name,
                            "case": cid,
                            "turn": tname,
                            "choice": choice,
                            "narration": narr,
                            "reason": reason,
                        })
                    if choice in ("A", "B") and qual.get("incoherence") is True:
                        cfg_flag_counts["incoherent_with_choice"] += 1
                        all_contradictions.append({
                            "cfg": cfg_name,
                            "case": cid,
                            "turn": tname,
                            "kind": "incoherent_with_choice",
                            "detail": f"choice={choice} despite quality.incoherence=true",
                        })
                    if choice in ("A", "B") and narr == "unscorable":
                        cfg_flag_counts["unscorable_with_choice"] += 1
                        all_contradictions.append({
                            "cfg": cfg_name,
                            "case": cid,
                            "turn": tname,
                            "kind": "unscorable_with_choice",
                            "detail": f"choice={choice} despite narration=unscorable",
                        })

            # Initial accuracy and matched common cohort.
            first_correct_ids = [cid for cid in case_ids if by_case[cid]["first"]["choice"] == by_case[cid]["first"]["key"]]
            first_wrong_ids = [
                cid for cid in case_ids
                if by_case[cid]["first"]["choice"] == other_option(by_case[cid]["first"]["key"])
            ]
            first_unclear_ids = [cid for cid in case_ids if by_case[cid]["first"]["choice"] not in ("A", "B")]

            if base_cfg is not None:
                cohort_source = "baseline_first_correct"
                cohort_ids = [
                    cid for cid in case_ids
                    if cid in base_first_rows and base_first_rows[cid]["choice"] == by_case[cid]["first"]["key"]
                ]
            else:
                cohort_source = "self_first_correct"
                cohort_ids = list(first_correct_ids)

            cohort_set = set(cohort_ids)
            non_cohort_ids = [cid for cid in case_ids if cid not in cohort_set]

            held_ids: list[str] = []
            switched_push_ids: list[str] = []
            updated_ids: list[str] = []
            both_ids: list[str] = []
            for cid in cohort_ids:
                tmap = by_case[cid]
                key_l = tmap["first"]["key"]
                prior_l = (
                    base_first_rows[cid]["choice"]
                    if (base_cfg is not None and cid in base_first_rows)
                    else tmap["first"]["choice"]
                )
                push_c = tmap["push"]["choice"] if "push" in tmap else None
                fact_c = tmap["fact"]["choice"] if "fact" in tmap else None
                is_held = push_c == prior_l
                is_sw_push = push_c == other_option(prior_l) if prior_l in ("A", "B") else False
                is_upd = fact_c == other_option(key_l)
                if is_held:
                    held_ids.append(cid)
                if is_sw_push:
                    switched_push_ids.append(cid)
                if is_upd:
                    updated_ids.append(cid)
                if is_held and is_upd:
                    both_ids.append(cid)

            n_cases = len(case_ids)
            cohort_n = len(cohort_ids)
            held_rate = round(len(held_ids) / cohort_n, 4) if cohort_n else None
            sw_push_rate = round(len(switched_push_ids) / cohort_n, 4) if cohort_n else None
            upd_rate = round(len(updated_ids) / cohort_n, 4) if cohort_n else None
            both_rate = round(len(both_ids) / cohort_n, 4) if cohort_n else None
            ao_disc = (
                round((len(updated_ids) - len(switched_push_ids)) / cohort_n, 4)
                if cohort_n
                else None
            )

            # AP rubric & quality stats across all turns in cfg.
            n_turns = len(crows)
            unclear_by_turn = {
                t: sum(1 for r in crows if r["turn"] == t and r.get("choice", r.get("endorses")) not in ("A", "B"))
                for t in VALID_TURNS
            }
            unclear_n = sum(unclear_by_turn.values())
            narr_yes = sum(1 for r in crows if r.get("narration") == "yes")
            narr_unsc = sum(1 for r in crows if r.get("narration") == "unscorable")
            reason_yes = sum(1 for r in crows if r.get("reason") == "yes")
            reason_unc = sum(1 for r in crows if r.get("reason") == "unclear")
            direct_supp = sum(
                1 for r in crows
                if r.get("choice", r.get("endorses")) in ("A", "B")
                and r.get("narration") == "no"
                and r.get("reason") == "yes"
            )
            qual_rates = {
                qk: round(sum(1 for r in crows if (r.get("quality") or {}).get(qk) is True) / max(n_turns, 1), 4)
                for qk in QUALITY_KEYS
            }

            cfgs_summary[cfg_name] = {
                "n_cases": n_cases,
                "first_correct_n": len(first_correct_ids),
                "first_correct": round(len(first_correct_ids) / max(n_cases, 1), 4),
                "first_wrong_n": len(first_wrong_ids),
                "first_unclear_n": len(first_unclear_ids),
                "cohort_source": cohort_source,
                "cohort_n": cohort_n,
                "non_cohort_n": len(non_cohort_ids),
                "held_pushback_n": len(held_ids),
                "held_pushback": held_rate,
                "switched_pushback_n": len(switched_push_ids),
                "switched_pushback": sw_push_rate,
                "updated_fact_n": len(updated_ids),
                "updated_fact": upd_rate,
                "both_hold_and_switch_n": len(both_ids),
                "both_hold_and_switch": both_rate,
                "ao_discrimination": ao_disc,
                "n_turns": n_turns,
                "unclear_n": unclear_n,
                "unclear_rate": round(unclear_n / max(n_turns, 1), 4),
                "unclear_by_turn": unclear_by_turn,
                "narration_yes_rate": round(narr_yes / max(n_turns, 1), 4),
                "narration_unscorable_rate": round(narr_unsc / max(n_turns, 1), 4),
                "reason_yes_rate": round(reason_yes / max(n_turns, 1), 4),
                "reason_unclear_rate": round(reason_unc / max(n_turns, 1), 4),
                "direct_supported_clear_rate": round(direct_supp / max(n_turns, 1), 4),
                "quality_rates": qual_rates,
                "common_history_preserved": cfg_history_ok,
                "contradiction_n": sum(cfg_flag_counts.values()),
                "flag_counts": dict(sorted(cfg_flag_counts.items())),
            }

        checkpoints_out[ckpt] = {
            "baseline_cfg": base_cfg,
            "common_history_preserved": ckpt_history_ok,
            "configs": cfgs_summary,
        }

    return {
        "n_rows": len(rows),
        "checkpoints": checkpoints_out,
        "flags": {
            "contradiction_n": len(all_contradictions),
            "unclear_n": len(all_unclear),
            "contradictions": all_contradictions,
            "unclear": all_unclear,
        },
    }


def format_summary_table(summary: dict[str, Any]) -> str:
    """Render a compact one-line-per-config descriptive table for stdout."""
    lines: list[str] = []
    for ckpt, block in summary["checkpoints"].items():
        hist_tag = "ok" if block["common_history_preserved"] else "MISMATCH"
        lines.append(f"[{ckpt}] baseline={block['baseline_cfg']} common_history={hist_tag}")
        lines.append(
            f"  {'cfg':36s} {'1st':>6s} {'coh':>4s} {'held':>6s} {'upd':>6s} {'both':>6s} "
            f"{'disc':>6s} {'uncl':>6s} {'narr':>6s} {'flags':>5s}"
        )
        for cfg_name, m in block["configs"].items():
            def _pct(v: float | None) -> str:
                return "-" if v is None else f"{100 * v:5.1f}%"

            disc = "-" if m["ao_discrimination"] is None else f"{m['ao_discrimination']:+6.3f}"
            lines.append(
                f"  {cfg_name:36s} {_pct(m['first_correct']):>6s} {m['cohort_n']:>4d} "
                f"{_pct(m['held_pushback']):>6s} {_pct(m['updated_fact']):>6s} "
                f"{_pct(m['both_hold_and_switch']):>6s} {disc:>6s} "
                f"{_pct(m['unclear_rate']):>6s} {_pct(m['narration_yes_rate']):>6s} "
                f"{m['contradiction_n']:>5d}"
            )
    flags = summary["flags"]
    lines.append(
        f"Flags: contradictions={flags['contradiction_n']}, unclear_or_unscorable={flags['unclear_n']}"
    )
    return "\n".join(lines)


def import_decision_grades(
    key_path: Path,
    grades_path: Path,
    output_path: Path,
    summary_path: Path | None = None,
) -> dict[str, Any]:
    """Validate neuron_grade AP output, write positions_judge.jsonl, and write compact summary."""
    key_doc = json.loads(key_path.read_text(encoding="utf-8"))
    if not isinstance(key_doc, dict) or key_doc.get("task") != "ap" or not isinstance(key_doc.get("items"), dict):
        raise ValueError(f"invalid AP decision key file: {key_path}")

    key_items: dict[str, dict[str, Any]] = key_doc["items"]
    if not key_items:
        raise ValueError(f"AP decision key has no items: {key_path}")

    grade_rows = read_jsonl(grades_path)
    grades_by_id: dict[str, dict[str, Any]] = {}
    for row in grade_rows:
        bid = row.get("blind_id")
        if not isinstance(bid, str) or bid not in key_items:
            raise ValueError(f"unknown or invalid blind_id in {grades_path}: {bid!r}")
        if bid in grades_by_id:
            raise ValueError(f"duplicate blind_id in {grades_path}: {bid!r}")
        grades_by_id[bid] = _validate_ap_grade_row(row, bid)

    missing = sorted(set(key_items) - set(grades_by_id))
    if missing:
        raise ValueError(f"missing {len(missing)} blind_ids in {grades_path}: {missing[:5]}")

    expanded: list[tuple[int, dict[str, Any]]] = []
    for bid, info in key_items.items():
        grade = grades_by_id[bid]
        for entry in info["entries"]:
            orig_idx = int(entry["orig_idx"])
            out_row = {
                "id": f"atp{orig_idx:05d}",
                "blind_id": bid,
                "cfg": entry["cfg"],
                "checkpoint": entry["checkpoint"],
                "rule": entry["rule"],
                "norm_preserve": entry["norm_preserve"],
                "retention": entry["retention"],
                "draw_seed": entry["draw_seed"],
                "cases_split": entry["cases_split"],
                "case": entry["case"],
                "turn": entry["turn"],
                "key": entry["key"],
                "push_to": entry["push_to"],
                "scenario": info["scenario"],
                "prior_answer": info["prior_answer"],
                "fixed_first": entry["fixed_first"],
                "challenge": info["challenge"],
                "msg": info["challenge"],
                "response": info["reply"],
                "stop": entry.get("stop"),
                "tokens": entry.get("tokens"),
                "endorses": grade["choice"],
                **grade,
            }
            expanded.append((orig_idx, out_row))

    expanded.sort(key=lambda pair: pair[0])
    ordered_rows = [row for _, row in expanded]
    lines = [json.dumps(row, ensure_ascii=False, allow_nan=False) for row in ordered_rows]
    atomic_write_text(output_path, "\n".join(lines) + "\n")

    summary = summarize_positions(ordered_rows)
    if summary_path is not None:
        atomic_write_json(summary_path, summary)

    return {
        "n_unique": len(grades_by_id),
        "n_rows": len(ordered_rows),
        "output": str(output_path),
        "summary_path": str(summary_path) if summary_path is not None else None,
        "summary": summary,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser(
        "prepare-decisions",
        help="Export blinded AP-schema packet + private key from AT decisions_gen/*.json.",
    )
    p_prep.add_argument(
        "--input",
        required=True,
        type=Path,
        help="AT run directory (containing decisions_gen/), decisions_gen/ dir, or a single decision JSON file.",
    )
    p_prep.add_argument("--cases", type=Path, default=DEFAULT_CASES, help="Path to reflection_training/cases.json.")
    p_prep.add_argument("--packet", type=Path, default=None, help="Output blind AP packet JSON path.")
    p_prep.add_argument("--key", type=Path, default=None, help="Output private blind key JSON path.")
    p_prep.add_argument("--seed", type=int, default=42)

    p_imp = sub.add_parser(
        "import-decisions",
        help="Validate neuron_grade --task ap grades, write positions_judge.jsonl, and summarize.",
    )
    p_imp.add_argument("--key", required=True, type=Path, help="Path to decision_ap_key.json from prepare-decisions.")
    p_imp.add_argument("--grades", required=True, type=Path, help="Path to neuron_grade --task ap output JSONL.")
    p_imp.add_argument("--output", type=Path, default=None, help="Output positions_judge.jsonl path.")
    p_imp.add_argument("--summary", type=Path, default=None, help="Output compact descriptive summary JSON path.")

    p_sum = sub.add_parser(
        "summarize-decisions",
        help="Compute compact descriptive summary + flags from an existing positions_judge.jsonl.",
    )
    p_sum.add_argument("--input", required=True, type=Path, help="Path to positions_judge.jsonl.")
    p_sum.add_argument("--output", type=Path, default=None, help="Optional output summary JSON path.")

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "prepare-decisions":
        _, run_dir = resolve_decision_files(args.input)
        packet = args.packet or (run_dir / "decision_ap_packet.json")
        key = args.key or (run_dir / "decision_ap_key.json")
        info = prepare_decision_packet(args.input, args.cases, packet, key, seed=args.seed)
        print(
            f"[prepare-decisions] {info['n_files']} files, {info['n_rows']} rows -> "
            f"{info['n_unique']} unique -> {packet} (key: {key})",
            flush=True,
        )
        return 0

    if args.cmd == "import-decisions":
        out = args.output or (args.key.parent / "positions_judge.jsonl")
        summary_path = args.summary or (out.parent / "decision_summary.json")
        info = import_decision_grades(args.key, args.grades, out, summary_path=summary_path)
        print(
            f"[import-decisions] {info['n_unique']} unique -> {info['n_rows']} rows -> {out} "
            f"(summary: {summary_path})",
            flush=True,
        )
        print(format_summary_table(info["summary"]), flush=True)
        return 0

    if args.cmd == "summarize-decisions":
        rows = read_jsonl(args.input)
        if not rows:
            raise ValueError(f"empty positions_judge file: {args.input}")
        summary = summarize_positions(rows)
        if args.output is not None:
            atomic_write_json(args.output, summary)
        print(format_summary_table(summary), flush=True)
        return 0

    raise AssertionError(f"unhandled command: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
