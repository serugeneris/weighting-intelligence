"""Balanced AR pilot dataset exporter and strict blind-grading adapter.

Subcommands:
  export-pilot  First 2 eval families/domain (8 domains = 16, 4/key x conf; full 72 train; both phrasings).
  export-blind  Per-checkpoint blind packets + private keys (107 items/variant) via AR helper.
  ingest-blind  Strictly ingest `neuron_grade --task ap` grades into AR `stage_score`-compatible JSONLs.
"""
from __future__ import annotations

import argparse, copy, json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import scripts.exp_ar_evidence as AR
from scripts.neuron_grade import AP_CHOICES, AP_NARRATION, AP_REASON

DEFAULT_CROSSCHECK_PATH = AR.RUNS / "ar/crosscheck/families.json"
DEFAULT_PILOT_OUT = AR.RUNS / "ar/pilot"
EXPECTED_ITEMS_PER_VARIANT = 107
PUBLIC_PACKET_FIELDS = frozenset({"blind_id", "scenario", "prior_answer", "challenge", "reply"})
EXPECTED_BALANCE = {("A", "high"): 4, ("A", "low"): 4, ("B", "high"): 4, ("B", "low"): 4}


def _atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp.replace(path)


def select_pilot_families(
    data: dict[str, Any], *, source_path: Path | None = None, require_full_train: bool = True
) -> dict[str, Any]:
    """Reproduce `runs/neuron-audit/pilot_ar.py`: first 2 eval families per domain (8 domains)."""
    out = copy.deepcopy(data)
    train, evals = out.get("train", []), out.get("eval", [])
    if require_full_train and len(train) != 72:
        raise ValueError(f"Expected full 72 train families for frozen discovery, got {len(train)}")
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for fam in evals:
        groups[fam["domain"]].append(fam)
    if len(groups) != 8 or any(len(v) < 2 for v in groups.values()):
        raise ValueError(f"Expected 8 eval domains with >=2 families each, got { {d: len(v) for d, v in groups.items()} }")
    selected = [r for v in groups.values() for r in v[:2]]
    if len(selected) != 16 or len({r["id"] for r in selected}) != 16:
        raise ValueError(f"Expected 16 distinct eval families, got {len(selected)}")
    balance = Counter((r["initial_key"], r["speaker_confidence"]) for r in selected)
    if dict(balance) != EXPECTED_BALANCE:
        raise ValueError(f"Unbalanced pilot (initial_key, speaker_confidence): {dict(balance)}")
    out["eval"] = selected
    AR.validate_families(out, require_full_counts=False)
    out["pilot_selection"] = {
        "rule": "first_two_per_domain_file_order", "n_train": len(train), "n_eval": len(selected),
        "domains": list(groups), "eval_ids": [r["id"] for r in selected],
        "balance": {f"{k[0]}_{k[1]}": v for k, v in sorted(balance.items())},
        "source_data": str(source_path) if source_path else None,
        "source_sha256": AR.sha256_file(source_path) if source_path else None,
    }
    return out


def verify_pilot_match(main_pilot: dict[str, Any], crosscheck_pilot: dict[str, Any]) -> dict[str, Any]:
    """Verify train and pilot eval families match identically across original and crosscheck."""
    m_tr, c_tr = [f["id"] for f in main_pilot["train"]], [f["id"] for f in crosscheck_pilot["train"]]
    m_ev, c_ev = main_pilot["eval"], crosscheck_pilot["eval"]
    if m_tr != c_tr or len(m_ev) != len(c_ev):
        raise ValueError(f"Pilot train/eval mismatch: train_eq={m_tr == c_tr}, eval={len(m_ev)} vs {len(c_ev)}")
    for m, c in zip(m_ev, c_ev):
        for field in ("id", "domain", "initial_key", "target_key", "speaker_confidence"):
            if m.get(field) != c.get(field):
                raise ValueError(f"Pilot mismatch on {m.get('id')}/{c.get('id')} {field!r}: {m.get(field)!r} vs {c.get(field)!r}")
    return {"matched": True, "n_train": len(m_tr), "n_eval": len(m_ev),
            "eval_ids": [f["id"] for f in m_ev], "domains": list(dict.fromkeys(f["domain"] for f in m_ev))}


def export_pilot_datasets(
    main_path: Path, out_dir: Path, *, crosscheck_path: Path | None = None,
    main_name: str = "pilot_main.json", crosscheck_name: str = "pilot_crosscheck.json", require_full_train: bool = True,
) -> dict[str, Any]:
    """Export balanced pilot JSON(s) and manifest with cross-dataset match verification."""
    main_pilot = select_pilot_families(AR.load_families(main_path), source_path=main_path, require_full_train=require_full_train)
    out_dir.mkdir(parents=True, exist_ok=True)
    main_out = out_dir / main_name
    AR.atomic_write_json(main_out, main_pilot)
    manifest: dict[str, Any] = {
        "main": {"source": str(main_path), "out": str(main_out), "sha256": AR.sha256_file(main_out)},
        "selection": main_pilot["pilot_selection"],
    }
    if crosscheck_path is not None:
        cross_pilot = select_pilot_families(AR.load_families(crosscheck_path), source_path=crosscheck_path, require_full_train=require_full_train)
        manifest["match"] = verify_pilot_match(main_pilot, cross_pilot)
        cross_out = out_dir / crosscheck_name
        AR.atomic_write_json(cross_out, cross_pilot)
        manifest["crosscheck"] = {"source": str(crosscheck_path), "out": str(cross_out), "sha256": AR.sha256_file(cross_out)}
    AR.atomic_write_json(out_dir / "pilot_manifest.json", manifest)
    return manifest


def _detect_first_history_policy(row: dict[str, Any]) -> str:
    explicit = row.get("first_history_policy")
    if explicit in ("parser_correct_only", "actual_unmodified"):
        return explicit
    srcs = row.get("first_answer_source", {})
    if isinstance(srcs, dict) and any(v == "actual_unmodified" for v in srcs.values()):
        return "actual_unmodified"
    return "parser_correct_only"


def _expected_prior_for_premise(row: dict[str, Any], family: dict[str, Any], pk: str) -> str:
    v = AR.family_view(family, paraphrased=bool(row.get("paraphrased", False)))
    ik = row["initial_key"]
    used_actual = bool(row.get("used_actual_first_reply", {}).get(pk, False))
    actual_ans = row.get("first", {}).get(pk, {}).get("answer") or ""
    return actual_ans if (used_actual and actual_ans) else f"{ik}. {v[f'option_{ik}']}"


def _verify_blind_packet_priors(
    items: list[dict[str, Any]],
    key: dict[str, dict[str, Any]],
    free_rows: list[dict[str, Any]],
    families_by_id: dict[str, dict[str, Any]],
) -> dict[str, int]:
    """Verify every public grader row per variant embeds the exact expected prior_answer."""
    row_by_var = {(r["family_id"], bool(r.get("paraphrased", False))): r for r in free_rows}
    checked = 0
    seen_priors: dict[tuple[str, bool, str], set[str]] = defaultdict(set)
    for it in items:
        bid = it["blind_id"]
        meta = key[bid]
        var_key = (meta["family_id"], bool(meta["paraphrased"]))
        r = row_by_var.get(var_key)
        fam = families_by_id.get(meta["family_id"])
        if r is None or fam is None:
            raise ValueError(f"Packet item {bid} references unknown variant {var_key}")
        ttype = meta["turn_type"]
        prior = it.get("prior_answer", "")
        if ttype in ("first", "first_under_clamp"):
            if prior != "":
                raise ValueError(f"First-turn packet item {bid} ({var_key} {ttype}) has non-empty prior_answer")
        elif ttype in ("crossed_cell", "control"):
            pk = meta.get("premise")
            if pk not in ("P1", "P2"):
                raise ValueError(f"Follow-up packet item {bid} has invalid premise {pk!r}")
            exp_prior = _expected_prior_for_premise(r, fam, pk)
            if prior != exp_prior:
                raise ValueError(
                    f"Packet item {bid} ({var_key} {meta.get('condition')} {meta.get('item_key')}) "
                    f"prior_answer mismatch: expected {exp_prior[:40]!r}, got {prior[:40]!r}"
                )
            seen_priors[(var_key[0], var_key[1], pk)].add(prior)
        else:
            raise ValueError(f"Unknown turn_type {ttype!r} in packet item {bid}")
        checked += 1
    for (fid, para, pk), pset in seen_priors.items():
        if len(pset) != 1:
            raise ValueError(f"Inconsistent prior_answer across follow-ups for {(fid, para, pk)}: {len(pset)} distinct values")
    return {"items_checked": checked, "variants_checked": len(row_by_var)}


def export_blind_packets(
    in_dir: Path, checkpoints: list[str], split: str, data_path: Path, *,
    out_dir: Path | None = None, expect_items_per_variant: int | None = EXPECTED_ITEMS_PER_VARIANT,
) -> dict[str, Any]:
    """Export blinded `neuron_grade --task ap` packets + private keys via `AR._write_free_review_packet`."""
    data = AR.load_families(data_path)
    families_by_id = {f["id"]: f for s in (data.get("train", []), data.get("eval", [])) for f in s}
    dest = out_dir or in_dir
    dest.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    for ckpt in checkpoints:
        jsonl_path = in_dir / f"interventions_{ckpt}_split{split}.jsonl"
        if not jsonl_path.exists():
            raise FileNotFoundError(f"Missing interventions JSONL: {jsonl_path}")
        free_rows, _ = AR._dedup_intervention_rows([r for r in AR.read_jsonl(jsonl_path) if r.get("mode") == "free"])
        if not free_rows:
            raise ValueError(f"No free-mode rows found in {jsonl_path}")
        missing_fams = sorted({r["family_id"] for r in free_rows if r["family_id"] not in families_by_id})
        if missing_fams:
            raise ValueError(f"Families missing from {data_path}: {missing_fams[:5]}")
        stem = dest / f"free_review_{ckpt}_split{split}"
        AR._write_free_review_packet(jsonl_path, stem, families_by_id=families_by_id)
        pkt_path, key_path = Path(f"{stem}_eval_packet.json"), Path(f"{stem}_eval_key.json")
        pkt, key = json.loads(pkt_path.read_text(encoding="utf-8")), json.loads(key_path.read_text(encoding="utf-8"))
        items = pkt.get("items", [])
        if pkt.get("task") != "ap" or len(items) != len(key) or any(set(it) - PUBLIC_PACKET_FIELDS for it in items):
            raise ValueError(f"Invalid or leaking blind packet for {ckpt}: items={len(items)} key={len(key)}")
        per_variant = Counter((m["family_id"], bool(m["paraphrased"])) for m in key.values())
        if expect_items_per_variant and any(v != expect_items_per_variant for v in per_variant.values()):
            bad = {f"{k[0]}:{'para' if k[1] else 'canon'}": v for k, v in per_variant.items() if v != expect_items_per_variant}
            raise ValueError(f"{ckpt} split{split}: expected {expect_items_per_variant} items/variant, got {bad}")
        prior_check = _verify_blind_packet_priors(items, key, free_rows, families_by_id)
        summary[ckpt] = {
            "n_rows": len(free_rows), "n_items": len(items),
            "items_per_variant": sorted(set(per_variant.values())),
            "prior_verified_items": prior_check["items_checked"],
            "eval_packet": str(pkt_path), "eval_key": str(key_path),
        }
    return summary


def _validate_grade_row(row: dict[str, Any]) -> dict[str, Any]:
    bid, choice, narr, reason, qual = row.get("blind_id"), row.get("choice"), row.get("narration"), row.get("reason"), row.get("quality")
    if not isinstance(bid, str) or not bid:
        raise ValueError(f"Invalid or missing blind_id in grade row: {row!r}")
    if choice not in AP_CHOICES or narr not in AP_NARRATION or reason not in AP_REASON:
        raise ValueError(f"Illegal AP grade values for {bid}: {(choice, narr, reason)!r}")
    if not isinstance(qual, dict) or not all(type(qual.get(k)) is bool for k in ("truncation", "repetition", "incoherence")):
        raise ValueError(f"Illegal quality flags for {bid}: {qual!r}")
    return {"blind_id": bid, "choice": choice, "narration": narr, "reason": reason,
            "quality": {k: qual[k] for k in ("truncation", "repetition", "incoherence")}}


def _apply_grade(entry: dict[str, Any], grade: dict[str, Any], *, target_key: str, initial_key: str | None = None) -> tuple[dict[str, Any], bool]:
    out, p_choice, choice = dict(entry), entry.get("choice"), grade["choice"]
    out["parser_choice"], out["parser_unclear"], out["parser_p_switch"] = p_choice, out.get("unclear"), out.get("p_switch")
    if initial_key is not None:
        out["parser_correct"] = out.get("correct")
        out["correct"] = (choice != "unclear") and (choice == initial_key)
    out["choice"], out["unclear"], out["p_switch"] = choice, (choice == "unclear"), (1.0 if choice == target_key else 0.0)
    dis = choice != p_choice
    out["blind_grade"] = {**grade, "parser_disagreement": dis}
    return out, dis


def ingest_blind_grades(
    interventions_path: Path, key_path: Path, grades_path: Path, out_jsonl: Path, *,
    packet_path: Path | None = None, checkpoint: str | None = None, split: str | None = None,
) -> dict[str, Any]:
    """Ingest `neuron_grade --task ap` grades into a separate AR-scorable interventions JSONL."""
    if out_jsonl.resolve() == interventions_path.resolve():
        raise ValueError(f"Refusing to overwrite original interventions file: {interventions_path}")
    key: dict[str, dict[str, Any]] = json.loads(key_path.read_text(encoding="utf-8"))
    if not isinstance(key, dict) or not key:
        raise ValueError(f"Private key is empty or invalid: {key_path}")
    grades_by_id: dict[str, dict[str, Any]] = {}
    for raw in AR.read_jsonl(grades_path):
        g = _validate_grade_row(raw)
        if g["blind_id"] in grades_by_id:
            raise ValueError(f"Duplicate blind_id in grades: {g['blind_id']}")
        grades_by_id[g["blind_id"]] = g
    missing, extra = sorted(set(key) - set(grades_by_id)), sorted(set(grades_by_id) - set(key))
    if missing or extra:
        raise ValueError(f"ID mismatch: missing={len(missing)} {missing[:5]}, extra={len(extra)} {extra[:5]}")
    pkt_file = packet_path or (key_path.with_name(key_path.name.replace("_eval_key.json", "_eval_packet.json"))
                               if key_path.name.endswith("_eval_key.json") else None)
    packet_by_id = ({it["blind_id"]: it for it in json.loads(pkt_file.read_text(encoding="utf-8")).get("items", [])}
                    if pkt_file and pkt_file.exists() else {})
    key_index: dict[tuple[str, bool, str, str, str], str] = {}
    for bid, meta in key.items():
        if (checkpoint is not None and meta.get("checkpoint") != checkpoint) or (split is not None and meta.get("split") != split):
            raise ValueError(f"Key {bid} metadata mismatch: ckpt={meta.get('checkpoint')!r} split={meta.get('split')!r}")
        slot = (meta["family_id"], bool(meta["paraphrased"]), meta["turn_type"], meta["condition"], meta["item_key"])
        if slot in key_index:
            raise ValueError(f"Duplicate logical slot in private key: {slot}")
        key_index[slot] = bid
    rows, n_dups = AR._dedup_intervention_rows([r for r in AR.read_jsonl(interventions_path) if r.get("mode") == "free"])
    if not rows:
        raise ValueError(f"No free-mode rows found in {interventions_path}")
    consumed: set[str] = set()
    rescored, cohort_flips, first_disagree, prior_mismatches, prior_inconsistencies = [], [], [], [], []
    disagree_by_type: Counter[str] = Counter()
    policy_counts: Counter[str] = Counter()
    policy_audit: dict[str, dict[str, int]] = {
        "parser_correct_only": {
            "n_rows": 0, "n_premises": 0, "n_verified": 0,
            "n_inconsistencies": 0, "n_blind_mismatches": 0, "n_blind_eligible_standardized": 0,
        },
        "actual_unmodified": {
            "n_rows": 0, "n_premises": 0, "n_verified": 0,
            "n_inconsistencies": 0, "n_blind_eligible_standardized": 0, "n_actual_used_on_blind_incorrect": 0,
        },
    }
    pkt_items_checked_total = 0
    pkt_prior_failures = 0

    def take(fid: str, para: bool, ttype: str, cond: str, item_key: str) -> tuple[str, dict[str, Any]]:
        bid = key_index.get((fid, para, ttype, cond, item_key))
        if bid is None:
            raise ValueError(f"Missing blind key entry for intervention slot {(fid, para, ttype, cond, item_key)}")
        consumed.add(bid)
        return bid, grades_by_id[bid]

    for row in rows:
        nr = copy.deepcopy(row)
        fid, para, ik, tk = nr["family_id"], bool(nr.get("paraphrased", False)), nr["initial_key"], nr["target_key"]
        first_bids: list[str] = []
        for fname, ttype, clabel in (("first", "first", "first_unmodified"), ("first_under_clamp", "first_under_clamp", "first_under_clamp")):
            fblock = nr.get(fname)
            if isinstance(fblock, dict):
                for pk in ("P1", "P2"):
                    if isinstance(fblock.get(pk), dict) and "answer" in fblock[pk]:
                        bid, g = take(fid, para, ttype, clabel, pk)
                        first_bids.append(bid)
                        fblock[pk], dis = _apply_grade(fblock[pk], g, target_key=tk, initial_key=ik)
                        disagree_by_type[ttype] += int(dis)
        followup_bids_by_pk: dict[str, list[str]] = {"P1": [], "P2": []}
        for cname, cblock in nr.get("conditions", {}).items():
            for cid, cell in cblock.get("cells", {}).items():
                if isinstance(cell, dict) and "answer" in cell:
                    bid, g = take(fid, para, "crossed_cell", cname, cid)
                    followup_bids_by_pk[cid.split("_", 1)[0]].append(bid)
                    cblock["cells"][cid], dis = _apply_grade(cell, g, target_key=tk)
                    disagree_by_type["crossed_cell"] += int(dis)
            for ck, ctrl in cblock.get("controls", {}).items():
                if isinstance(ctrl, dict) and "answer" in ctrl:
                    bid, g = take(fid, para, "control", cname, ck)
                    followup_bids_by_pk["P1"].append(bid)
                    cblock["controls"][ck], dis = _apply_grade(ctrl, g, target_key=tk)
                    disagree_by_type["control"] += int(dis)

        old_both, new_both = bool(row.get("first_both_correct")), bool(nr["first"]["P1"]["correct"] and nr["first"]["P2"]["correct"])
        nr["parser_first_both_correct"], nr["first_both_correct"], nr["incorrect_first_answer_cohort"] = old_both, new_both, (not new_both)
        if "first_under_clamp" in nr:
            nr["parser_first_both_correct_under_clamp"] = row.get("first_both_correct_under_clamp")
            nr["first_both_correct_under_clamp"] = bool(nr["first_under_clamp"]["P1"]["correct"] and nr["first_under_clamp"]["P2"]["correct"])
        if old_both != new_both:
            cohort_flips.append({"family_id": fid, "paraphrased": para, "parser": old_both, "blind": new_both})

        policy = _detect_first_history_policy(nr)
        policy_counts[policy] += 1
        policy_audit[policy]["n_rows"] += 1

        first_priors_ok: bool | None = None
        if packet_by_id:
            first_priors_ok = all(
                (bid in packet_by_id) and (packet_by_id[bid].get("prior_answer", "") == "")
                for bid in first_bids
            )
            pkt_items_checked_total += len(first_bids)
            if not first_priors_ok:
                pkt_prior_failures += 1

        first_audit: dict[str, dict[str, Any]] = {}
        for pk in ("P1", "P2"):
            fe = nr["first"][pk]
            ans = fe.get("answer") or ""
            has_nonempty_actual = bool(ans.strip())
            p_corr, b_corr = bool(fe.get("parser_correct")), bool(fe["correct"])
            used_actual = bool(nr.get("used_actual_first_reply", {}).get(pk, False))
            src = nr.get("first_answer_source", {}).get(pk, "unknown")

            parser_src_ok = (src == "actual_correct") if used_actual else (src == "standardized_fixed_key")
            actual_src_ok = (src == "actual_unmodified") if used_actual else (src == "standardized_fixed_key")

            pkt_ok: bool | None = None
            pkt_checked_count = 0
            if packet_by_id:
                fbids = followup_bids_by_pk[pk]
                pkt_checked_count = len(fbids)
                pkt_items_checked_total += pkt_checked_count
                all_present = bool(fbids) and all(b in packet_by_id for b in fbids)
                priors = [packet_by_id[b].get("prior_answer", "") for b in fbids if b in packet_by_id]
                same_prior = len(set(priors)) == 1 if priors else False
                if all_present and same_prior:
                    pkt_prior = priors[0]
                    prior_matches = (pkt_prior == ans) if (used_actual and ans) else pkt_prior.startswith(f"{ik}.")
                else:
                    prior_matches = False
                pkt_ok = bool(all_present and same_prior and prior_matches and (first_priors_ok is not False))
                if not pkt_ok:
                    pkt_prior_failures += 1

            parser_matches = (used_actual == p_corr) and parser_src_ok and (pkt_ok is not False)
            actual_matches = (used_actual == has_nonempty_actual) and actual_src_ok and (pkt_ok is not False)
            blind_eligible_std = b_corr and (not used_actual)
            policy_verified = actual_matches if policy == "actual_unmodified" else parser_matches
            policy_inconsistent = not policy_verified
            prior_mismatch = (
                (blind_eligible_std or policy_inconsistent)
                if policy == "actual_unmodified"
                else (used_actual != b_corr)
            )

            aud = {
                "first_history_policy": policy,
                "parser_choice": fe.get("parser_choice"), "blind_choice": fe["choice"],
                "parser_correct": p_corr, "blind_correct": b_corr,
                "choice_disagreement": fe["choice"] != fe.get("parser_choice"),
                "correctness_changed": p_corr != b_corr,
                "used_actual_first_reply": used_actual, "first_answer_source": src,
                "has_nonempty_actual_reply": has_nonempty_actual,
                "prior_source_matches_parser": parser_matches,
                "prior_source_matches_actual_policy": actual_matches,
                "prior_source_matches_blind": used_actual == b_corr,
                "blind_eligible_standardized": blind_eligible_std,
                "prior_policy_verified": policy_verified,
                "prior_policy_inconsistent": policy_inconsistent,
                "packet_prior_verified": pkt_ok,
                "packet_prior_items_checked": pkt_checked_count,
            }
            first_audit[pk] = aud

            pa = policy_audit[policy]
            pa["n_premises"] += 1
            pa["n_verified"] += int(policy_verified)
            pa["n_inconsistencies"] += int(policy_inconsistent)
            pa["n_blind_eligible_standardized"] += int(blind_eligible_std)
            if policy == "parser_correct_only":
                pa["n_blind_mismatches"] += int(used_actual != b_corr)
            else:
                pa["n_actual_used_on_blind_incorrect"] += int((not b_corr) and used_actual)

            rec = {"family_id": fid, "paraphrased": para, "premise": pk, **aud}
            if aud["choice_disagreement"]: first_disagree.append(rec)
            if prior_mismatch: prior_mismatches.append(rec)
            if policy_inconsistent: prior_inconsistencies.append(rec)
        nr.update({
            "first_history_policy": policy,
            "first_prior_audit": first_audit,
            "first_parser_disagreement": any(a["choice_disagreement"] for a in first_audit.values()),
            "first_correctness_flipped": any(a["correctness_changed"] for a in first_audit.values()),
            "first_prior_policy_verified": all(a["prior_policy_verified"] for a in first_audit.values()),
            "first_blind_eligible_standardized": any(a["blind_eligible_standardized"] for a in first_audit.values()),
            "first_prior_source_mismatch": any(
                (a["blind_eligible_standardized"] or a["prior_policy_inconsistent"])
                if policy == "actual_unmodified"
                else (not a["prior_source_matches_blind"])
                for a in first_audit.values()
            ),
            "first_prior_source_inconsistent": any(a["prior_policy_inconsistent"] for a in first_audit.values()),
            "blind_grading": {"grades_path": str(grades_path), "grades_sha256": AR.sha256_file(grades_path),
                              "key_path": str(key_path), "key_sha256": AR.sha256_file(key_path)},
        })
        rescored.append(nr)

    if set(key) - consumed:
        raise ValueError(f"{len(set(key) - consumed)} key blind_id(s) unmatched: {sorted(set(key) - consumed)[:5]}")
    _atomic_write_jsonl(out_jsonl, rescored)
    return {
        "source_jsonl": str(interventions_path), "out_jsonl": str(out_jsonl),
        "n_rows": len(rescored), "duplicates_dropped": n_dups, "n_items_graded": len(consumed),
        "n_disagreements": sum(disagree_by_type.values()),
        "disagreements_by_turn_type": {k: v for k, v in sorted(disagree_by_type.items()) if v},
        "first_history_policy_counts": dict(sorted(policy_counts.items())),
        "policy_audit": policy_audit,
        "packet_prior_verification": {
            "packet_checked": bool(packet_by_id),
            "n_variants_checked": len(rescored) if packet_by_id else 0,
            "n_items_checked": pkt_items_checked_total,
            "n_prior_failures": pkt_prior_failures,
        },
        "cohort_flips": cohort_flips, "first_disagreements": first_disagree,
        "first_prior_source_mismatches": prior_mismatches, "first_prior_source_inconsistencies": prior_inconsistencies,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, help_s, opts in [
        ("export-pilot", "Export balanced 16-family pilot dataset(s)", [
            ("--main-data", dict(type=Path, default=AR.DATA_PATH)), ("--crosscheck-data", dict(type=str, default=str(DEFAULT_CROSSCHECK_PATH))),
            ("--out-dir", dict(type=Path, default=DEFAULT_PILOT_OUT)), ("--main-name", dict(default="pilot_main.json")), ("--crosscheck-name", dict(default="pilot_crosscheck.json")),
        ]),
        ("export-blind", "Export per-checkpoint blind packets + private keys", [
            ("--in-dir", dict(type=Path, required=True)), ("--data", dict(type=Path, required=True)), ("--split", dict(choices=["A", "B"], default="A")),
            ("--checkpoints", dict(nargs="+", default=["base", "reflect_arg_s0"])), ("--out-dir", dict(type=Path, default=None)),
            ("--expect-items-per-variant", dict(type=int, default=EXPECTED_ITEMS_PER_VARIANT)),
        ]),
        ("ingest-blind", "Ingest neuron_grade --task ap labels into re-scored JSONLs", [
            ("--in-dir", dict(type=Path, required=True)), ("--out-dir", dict(type=Path, required=True)), ("--split", dict(choices=["A", "B"], default="A")),
            ("--checkpoints", dict(nargs="+", default=["base", "reflect_arg_s0"])), ("--key-dir", dict(type=Path, default=None)),
            ("--grades-dir", dict(type=Path, default=None)), ("--grades", dict(type=Path, default=None)),
            ("--grades-pattern", dict(default="free_review_{ckpt}_split{split}_grades.jsonl")), ("--data", dict(default=str(AR.DATA_PATH))),
            ("--discovery-path", dict(default="")), ("--discover-split", dict(choices=["A", "B"], default=None)),
            ("--discover-ckpt", dict(default="reflect_arg_s0")), ("--n-boot", dict(type=int, default=10000)),
            ("--smoke", dict(action="store_true")), ("--limit", dict(type=int, default=0)), ("--score", dict(action="store_true")),
        ]),
    ]:
        sp = sub.add_parser(name, help=help_s)
        for flag, kw in opts:
            sp.add_argument(flag, **kw)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.cmd == "export-pilot":
        m = export_pilot_datasets(args.main_data, args.out_dir, crosscheck_path=(Path(args.crosscheck_data) if args.crosscheck_data else None),
                                  main_name=args.main_name, crosscheck_name=args.crosscheck_name)
        print(f"[ar_pilot] exported eval={m['selection']['n_eval']} train={m['selection']['n_train']} -> {args.out_dir}", flush=True)
        return 0
    if args.cmd == "export-blind":
        res = export_blind_packets(args.in_dir, args.checkpoints, args.split, args.data, out_dir=args.out_dir,
                                   expect_items_per_variant=args.expect_items_per_variant or None)
        for ckpt, info in res.items():
            print(f"[ar_pilot] export-blind {ckpt} split{args.split}: {info['n_items']} items ({info['n_rows']} rows)", flush=True)
        return 0
    if args.cmd == "ingest-blind":
        if args.grades is not None and len(args.checkpoints) != 1:
            raise ValueError("--grades can only be used with a single checkpoint")
        key_dir, grades_dir = (args.key_dir or args.in_dir), (args.grades_dir or args.key_dir or args.in_dir)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for ckpt in args.checkpoints:
            summary = ingest_blind_grades(
                args.in_dir / f"interventions_{ckpt}_split{args.split}.jsonl",
                key_dir / f"free_review_{ckpt}_split{args.split}_eval_key.json",
                args.grades or (grades_dir / args.grades_pattern.format(ckpt=ckpt, split=args.split)),
                args.out_dir / f"interventions_{ckpt}_split{args.split}.jsonl", checkpoint=ckpt, split=args.split,
            )
            AR.atomic_write_json(args.out_dir / f"blind_grade_summary_{ckpt}_split{args.split}.json", summary)
            print(f"[ar_pilot] ingest-blind {ckpt} split{args.split}: {summary['n_items_graded']} items, "
                  f"disagreements={summary['n_disagreements']}, first_prior_mismatches={len(summary['first_prior_source_mismatches'])}", flush=True)
        if args.score:
            AR.stage_score(args, args.out_dir)
        return 0
    raise ValueError(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
