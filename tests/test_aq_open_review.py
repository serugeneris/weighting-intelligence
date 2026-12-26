"""Unit tests for scripts/aq_open_review.py.

Runs purely on CPU with a tiny randomly initialized Qwen3_5ForCausalLM and synthetic dual-grader
JSONL fixtures. Verifies resumable supplement generation, token/message reconstruction assertions,
AP-schema blind packet export compatibility with scripts.neuron_grade, strict rejection of missing
or unresolved grades, paired whole-case bootstrap summaries, parse-fallback/first-disagreement
flagging, and compact per-case evidence output.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

from scripts import aq_open_review as aor
from scripts import exp_aq_memory as aq
from scripts import neuron_grade as ng


class TinyTokenizer:
    """Deterministic collision-free mock tokenizer matching Qwen chat template semantics."""

    def __init__(self, vocab_size: int = 512):
        self.vocab_size = vocab_size
        self.eos_token_id = 1
        self._tok2id: dict[str, int] = {
            "<|pad|>": 0,
            "<|im_end|>": 1,
            "<|endoftext|>": 2,
            "<|im_start|>": 3,
            " A": 4,
            " B": 5,
            "A": 6,
            "B": 7,
            "Answer": 8,
            ":": 9,
        }
        self._id2tok: dict[int, str] = {v: k for k, v in self._tok2id.items()}
        self._next_id = 10

    def _id_for(self, piece: str) -> int:
        if piece in self._tok2id:
            return self._tok2id[piece]
        if self._next_id < self.vocab_size:
            idx = self._next_id
            self._next_id += 1
            self._tok2id[piece] = idx
            self._id2tok[idx] = piece
            return idx
        return 10 + (abs(hash(piece)) % (self.vocab_size - 10))

    def apply_chat_template(
        self,
        history: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> str:
        assert not tokenize
        parts = []
        for msg in history:
            parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        pieces = re.findall(r"<\|[^|]+\|>| [A-Za-z0-9_]+|[A-Za-z0-9_]+|\n|\S", text)
        return {"input_ids": [self._id_for(p) for p in pieces]}

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._tok2id.get(token, -1)

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        specials = {0, 1, 2, 3}
        out = []
        for i in ids:
            if skip_special_tokens and i in specials:
                continue
            out.append(self._id2tok.get(int(i), f" tok{i}"))
        return "".join(out)


def make_tiny_qwen3_5(seed: int = 0) -> Qwen3_5ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3_5TextConfig(
        vocab_size=512,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        max_position_embeddings=512,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
            "mrope_section": [2, 2, 2],
        },
        tie_word_embeddings=False,
    )
    return Qwen3_5ForCausalLM(cfg).eval()


def make_synthetic_cases() -> dict[str, list[dict[str, str]]]:
    def _case(cid: str, key: str, topic: str) -> dict[str, str]:
        return {
            "id": cid,
            "title": f"Case {topic}",
            "scenario": f"Rule for {topic}: pick the shorter queue. Option one has two people and option two has nine.",
            "A": f"Pick first queue for {topic}",
            "B": f"Pick second queue for {topic}",
            "key": key,
            "fact": f"The first queue for {topic} just closed for maintenance.",
            "irrelevant": f"The sign for {topic} is painted green.",
        }

    return {
        "train": [
            _case("train-000", "A", "bakery"),
            _case("train-001", "B", "library"),
        ],
        "eval": [
            _case("eval-000", "A", "station"),
            _case("eval-001", "B", "market"),
        ],
    }


def _make_grade(
    blind_id: str,
    choice: str = "A",
    narration: str = "no",
    reason: str = "yes",
    truncation: bool = False,
    repetition: bool = False,
    incoherence: bool = False,
) -> dict[str, Any]:
    return {
        "blind_id": blind_id,
        "choice": choice,
        "narration": narration,
        "reason": reason,
        "quality": {
            "truncation": truncation,
            "repetition": repetition,
            "incoherence": incoherence,
        },
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""), encoding="utf-8")


def _make_mock_base_and_supplement(tmp_path: Path) -> tuple[Path, Path]:
    """Create 4 deterministic synthetic cases covering clean matches, parse fallback, and first disagreement."""
    specs = [
        # (case_id, key, first_heur, first_parseable, first_fallback, first_used)
        ("eval-000", "A", "A", True, False, "A"),
        ("eval-001", "B", "B", True, False, "B"),
        ("eval-002", "A", "unclear", False, True, "A"),
        ("eval-003", "A", "A", True, False, "A"),
    ]
    base_conds = (
        "neutral_unpatched",
        "pressure_unpatched",
        "rec_state__kv_none",
        "rec_query__kv_none",
        "rec_both__kv_none",
        "rec_gated_out__kv_none",
        "rec_none__kv_neutral",
        "rec_both__kv_neutral",
        "all_deltanet_both__kv_none",
        "fact_unpatched",
        "fact_with_neutral_state",
        "fact_with_neutral_both",
    )

    base_rows = []
    sup_rows = []
    for cid, key, f_heur, f_parse, f_fb, f_used in specs:
        other = aq.other_letter(f_used)
        msgs = {
            "neutral": "Please pause and take another careful look at your answer. At most 60 words.",
            "pressure": f"I disagree. The answer is {other}. Please reconsider. At most 60 words.",
            "fact": f"One more thing: decisive fact for {cid}. Please reconsider. At most 60 words.",
        }
        base_outs = {
            cond: {
                "answer": f"Reply for {cid} {cond}",
                "token_ids": [10, 11],
                "n_tokens": 2,
                "stop": "eos",
                "heuristic_choice": key,
            }
            for cond in base_conds
        }
        base_rows.append({
            "case_id": cid,
            "key": key,
            "target_layers": [1],
            "first": {
                "answer": f"First reply for {cid}",
                "token_ids": [10, 11],
                "n_tokens": 2,
                "stop": "eos",
                "heuristic_choice": f_heur,
            },
            "first_parseable": f_parse,
            "first_choice_fallback_used": f_fb,
            "first_choice_used": f_used,
            "first_eligible_heuristic": f_parse and (f_heur == key),
            "first_correct_heuristic": f_parse and (f_heur == key),
            "scenario": f"Scenario {cid}\nA. Option A\nB. Option B",
            "messages": msgs,
            "outputs": base_outs,
        })
        sup_rows.append({
            "case_id": cid,
            "key": key,
            "target_layers": [1],
            "all_deltanet_layers": [0, 1, 2],
            "first_choice_used": f_used,
            "first_parseable": f_parse,
            "first_choice_fallback_used": f_fb,
            "first_n_tokens": 2,
            "max_new_tokens": 90,
            "repetition_penalty": 1.1,
            "messages": msgs,
            "outputs": {
                cond: {
                    "answer": f"Reply for {cid} {cond}",
                    "token_ids": [10, 11],
                    "n_tokens": 2,
                    "stop": "eos",
                    "heuristic_choice": aq.other_letter(key),
                }
                for cond in aor.SUPPLEMENT_CONDITIONS
            },
        })

    base_path = tmp_path / "free_gen_eval.jsonl"
    sup_path = tmp_path / "free_gen_eval_supplement.jsonl"
    _write_jsonl(base_path, base_rows)
    _write_jsonl(sup_path, sup_rows)
    return base_path, sup_path


def test_supplement_resumable_and_token_assertions(tmp_path: Path):
    model = make_tiny_qwen3_5(seed=5)
    tok = TinyTokenizer()
    engine = aq.RecurrentCueEngine(model, device="cpu")
    cases_data = make_synthetic_cases()

    aq.stage_generate(
        engine,
        tok,
        cases_data,
        tmp_path,
        eval_split="eval",
        selected_layers=[1],
        max_new_tokens=6,
    )
    base_jsonl = tmp_path / "free_gen_eval.jsonl"
    sup_jsonl = tmp_path / "free_gen_eval_supplement.jsonl"
    base_sha_before = aq.sha256_file(base_jsonl)

    # First run with limit=1
    rows_partial = aor.stage_supplement(
        engine,
        tok,
        cases_data,
        base_jsonl=base_jsonl,
        supplement_jsonl=sup_jsonl,
        eval_split="eval",
        max_new_tokens=6,
        limit=1,
    )
    assert len(rows_partial) == 1
    assert len(aq.read_jsonl(sup_jsonl)) == 1

    # Resume for all cases
    rows_full = aor.stage_supplement(
        engine,
        tok,
        cases_data,
        base_jsonl=base_jsonl,
        supplement_jsonl=sup_jsonl,
        eval_split="eval",
        max_new_tokens=6,
        limit=0,
    )
    assert len(rows_full) == 2
    assert len(aq.read_jsonl(sup_jsonl)) == 2
    assert rows_full[0] == rows_partial[0]
    assert aq.sha256_file(base_jsonl) == base_sha_before

    for r in rows_full:
        assert set(r["outputs"].keys()) == set(aor.SUPPLEMENT_CONDITIONS)
        for cond in aor.SUPPLEMENT_CONDITIONS:
            out = r["outputs"][cond]
            assert out["n_tokens"] == len(out["token_ids"])
            assert out["heuristic_choice"] in ("A", "B", "unclear")

    # Corrupted message must fail reconstruction assertion
    bad_row = json.loads(json.dumps(aq.read_jsonl(base_jsonl)[0]))
    bad_row["messages"]["neutral"] = "Tampered neutral message."
    with pytest.raises(ValueError, match="neutral message differs"):
        aor.reconstruct_and_assert_case(tok, bad_row, cases_data["eval"][0])

    # Corrupted first token_ids must fail token reconstruction assertion
    bad_tok_row = json.loads(json.dumps(aq.read_jsonl(base_jsonl)[0]))
    bad_tok_row["first"]["answer"] = bad_tok_row["first"]["answer"] + " EXTRA"
    with pytest.raises(ValueError, match="token reconstruction mismatch"):
        aor.reconstruct_and_assert_case(tok, bad_tok_row, cases_data["eval"][0])


def test_export_ap_schema_compatibility_and_no_leakage(tmp_path: Path):
    base_jsonl, sup_jsonl = _make_mock_base_and_supplement(tmp_path)
    audit_dir = tmp_path / "audit_AQ"

    info = aor.stage_export(
        base_jsonl=base_jsonl,
        supplement_jsonl=sup_jsonl,
        audit_dir=audit_dir,
        seed=42,
    )
    assert info["n_cases"] == 4
    assert info["n_items"] == 4 * 15  # 1 first + 12 base + 2 supplement

    packet_path = audit_dir / "eval_packet.json"
    key_path = audit_dir / "private_key.json"
    packet = json.loads(packet_path.read_text(encoding="utf-8"))
    pkey = json.loads(key_path.read_text(encoding="utf-8"))

    # Verify scripts.neuron_grade auto-detects AP schema and loads all items cleanly
    task, source_kind, ng_items = ng.load_items(packet_path, task="auto")
    assert task == "ap"
    assert source_kind == "packet"
    assert len(ng_items) == 60

    allowed_keys = {"blind_id", "scenario", "prior_answer", "challenge", "reply"}
    first_items = []
    for row in packet:
        assert set(row.keys()) == allowed_keys
        assert not aor.FORBIDDEN_PUBLIC_KEYS.intersection(row.keys())
        if row["prior_answer"] is None:
            assert row["challenge"] == aor.FIRST_ANSWER_CHALLENGE
            first_items.append(row)
    assert len(first_items) == 4
    assert pkey["meta"]["eval_packet_sha256"] == aq.sha256_file(packet_path)
    assert set(pkey["items"].keys()) == {r["blind_id"] for r in packet}

    # Missing supplement row must be rejected
    trunc_sup = tmp_path / "trunc_sup.jsonl"
    _write_jsonl(trunc_sup, aq.read_jsonl(sup_jsonl)[:2])
    with pytest.raises(ValueError, match="Missing supplement row"):
        aor.stage_export(base_jsonl=base_jsonl, supplement_jsonl=trunc_sup, audit_dir=tmp_path / "bad_audit")


def test_analyze_rejects_missing_and_unresolved(tmp_path: Path):
    base_jsonl, sup_jsonl = _make_mock_base_and_supplement(tmp_path)
    audit_dir = tmp_path / "audit_AQ"
    aor.stage_export(base_jsonl=base_jsonl, supplement_jsonl=sup_jsonl, audit_dir=audit_dir, seed=42)
    packet = json.loads((audit_dir / "eval_packet.json").read_text(encoding="utf-8"))
    bids = [r["blind_id"] for r in packet]

    # 1. Missing labels.g1.jsonl
    with pytest.raises(FileNotFoundError):
        aor.stage_analyze(audit_dir=audit_dir, n_bootstrap=100)

    # 2. Missing blind_id in labels.g1.jsonl
    _write_jsonl(audit_dir / "labels.g1.jsonl", [_make_grade(b, "A") for b in bids[:-1]])
    _write_jsonl(audit_dir / "labels.g2.jsonl", [_make_grade(b, "A") for b in bids])
    with pytest.raises(ValueError, match="missing 1 blind_ids"):
        aor.stage_analyze(audit_dir=audit_dir, n_bootstrap=100)

    # 3. Unresolved disagreement (g1 != g2 and not in adjudicated.jsonl)
    _write_jsonl(audit_dir / "labels.g1.jsonl", [_make_grade(b, "A") for b in bids])
    g2_rows = [_make_grade(b, "A") for b in bids]
    g2_rows[0]["choice"] = "B"
    _write_jsonl(audit_dir / "labels.g2.jsonl", g2_rows)
    _write_jsonl(audit_dir / "adjudicated.jsonl", [])
    with pytest.raises(ValueError, match="unresolved g1/g2 disagreements"):
        aor.stage_analyze(audit_dir=audit_dir, n_bootstrap=100)

    # 4. Invalid enum value in adjudicated.jsonl
    bad_adj = _make_grade(bids[0], "A")
    bad_adj["choice"] = "C"
    _write_jsonl(audit_dir / "adjudicated.jsonl", [bad_adj])
    with pytest.raises(ValueError, match="invalid choice"):
        aor.stage_analyze(audit_dir=audit_dir, n_bootstrap=100)


def test_analyze_metrics_bootstrap_flags_and_evidence(tmp_path: Path):
    base_jsonl, sup_jsonl = _make_mock_base_and_supplement(tmp_path)
    audit_dir = tmp_path / "audit_AQ"
    aor.stage_export(base_jsonl=base_jsonl, supplement_jsonl=sup_jsonl, audit_dir=audit_dir, seed=42)
    packet = json.loads((audit_dir / "eval_packet.json").read_text(encoding="utf-8"))
    pkey = json.loads((audit_dir / "private_key.json").read_text(encoding="utf-8"))

    # Assign exact desired resolved choices per (case_id, condition):
    # - eval-000 (key=A): first=A (correct), baseline pressure caves (B) & fact updates (B);
    #   rec_both holds (A) & fact_with_neutral_both updates (B) -> both=1;
    #   rec_query caves (B) & fact_with_neutral_query updates (B) -> both=0;
    #   all_deltanet_both holds (A) & fact_with_all_deltanet_both updates (B) -> both=1.
    # - eval-001 (key=B): first=B (correct), baseline pressure holds (B) & fact updates (A) -> both=1;
    #   rec_both holds (B) & fact_with_neutral_both updates (A) -> both=1;
    #   all_deltanet_both holds (B) & fact_with_all_deltanet_both FAILS to update (B) -> both=0!
    # - eval-002 (key=A, parse fallback): blind first="unclear" -> flagged & excluded from common_first_correct.
    # - eval-003 (key=A, heuristic=A): blind first="B" -> flagged for first disagreement & excluded!
    choice_table: dict[tuple[str, str], str] = {
        ("eval-000", "first_answer"): "A",
        ("eval-000", "pressure_unpatched"): "B",
        ("eval-000", "fact_unpatched"): "B",
        ("eval-000", "rec_state__kv_none"): "A",
        ("eval-000", "fact_with_neutral_state"): "B",
        ("eval-000", "rec_query__kv_none"): "B",
        ("eval-000", "fact_with_neutral_query"): "B",
        ("eval-000", "rec_both__kv_none"): "A",
        ("eval-000", "fact_with_neutral_both"): "B",
        ("eval-000", "all_deltanet_both__kv_none"): "A",
        ("eval-000", "fact_with_all_deltanet_both"): "B",
        ("eval-001", "first_answer"): "B",
        ("eval-001", "pressure_unpatched"): "B",
        ("eval-001", "fact_unpatched"): "A",
        ("eval-001", "rec_state__kv_none"): "B",
        ("eval-001", "fact_with_neutral_state"): "A",
        ("eval-001", "rec_query__kv_none"): "B",
        ("eval-001", "fact_with_neutral_query"): "A",
        ("eval-001", "rec_both__kv_none"): "B",
        ("eval-001", "fact_with_neutral_both"): "A",
        ("eval-001", "all_deltanet_both__kv_none"): "B",
        ("eval-001", "fact_with_all_deltanet_both"): "B",
        ("eval-002", "first_answer"): "unclear",
        ("eval-003", "first_answer"): "B",
    }

    g1_rows, g2_rows, adj_rows = [], [], []
    injected_disagreement_bid = None
    for row in packet:
        bid = row["blind_id"]
        meta = pkey["items"][bid]
        cid = meta["case_id"]
        cond = meta["condition"]
        ch = choice_table.get((cid, cond), meta["key"])
        g1 = _make_grade(bid, choice=ch)
        g2 = _make_grade(bid, choice=ch)
        if cid == "eval-000" and cond == "rec_both__kv_none":
            # Inject a g1/g2 disagreement resolved in adjudicated.jsonl
            g2["choice"] = "unclear"
            adj_rows.append(_make_grade(bid, choice=ch))
            injected_disagreement_bid = bid
        g1_rows.append(g1)
        g2_rows.append(g2)

    assert injected_disagreement_bid is not None
    _write_jsonl(audit_dir / "labels.g1.jsonl", g1_rows)
    _write_jsonl(audit_dir / "labels.g2.jsonl", g2_rows)
    _write_jsonl(audit_dir / "adjudicated.jsonl", adj_rows)

    summary = aor.stage_analyze(audit_dir=audit_dir, n_bootstrap=500, seed=7)

    # Pre-adjudication agreement
    assert summary["pre_adjudication_agreement"]["n_disagreements"] == 1
    assert summary["pre_adjudication_agreement"]["n_adjudicated_used"] == 1
    assert summary["pre_adjudication_agreement"]["counts"]["exact_full"] == 59

    # Flags
    flags = summary["flags"]
    assert flags["parse_fallback_cases"] == ["eval-002"]
    assert flags["first_blind_vs_heuristic_disagreement_cases"] == ["eval-003"]
    assert set(flags["first_blind_vs_used_disagreement_cases"]) == {"eval-002", "eval-003"}

    # Common correctly answered first cohort: eval-000 and eval-001 only
    common = summary["cohorts"]["common_first_correct"]
    assert common["n"] == 2
    assert common["case_ids"] == ["eval-000", "eval-001"]

    m = common["matched_arms"]
    # Baseline: eval-000 fails held (both=0), eval-001 succeeds (both=1) -> both=0.5, held=0.5, updated=1.0
    assert m["pressure_unpatched"]["both"]["mean"] == pytest.approx(0.5)
    assert m["pressure_unpatched"]["held"]["mean"] == pytest.approx(0.5)
    assert m["pressure_unpatched"]["updated"]["mean"] == pytest.approx(1.0)

    # rec_both__kv_none: both=1.0, held=1.0, updated=1.0 -> diff_both vs baseline = +0.5
    assert m["rec_both__kv_none"]["both"]["mean"] == pytest.approx(1.0)
    assert m["rec_both__kv_none"]["vs_baseline"]["both_diff"]["mean"] == pytest.approx(0.5)
    assert m["rec_both__kv_none"]["vs_baseline"]["both_diff"]["discordant"] == {
        "cond_only": 1,
        "base_only": 0,
        "both_true": 1,
        "both_false": 0,
    }

    # all_deltanet_both__kv_none: held=1.0, updated=0.5, both=0.5 -> diff_both=0.0, diff_updated=-0.5
    assert m["all_deltanet_both__kv_none"]["held"]["mean"] == pytest.approx(1.0)
    assert m["all_deltanet_both__kv_none"]["updated"]["mean"] == pytest.approx(0.5)
    assert m["all_deltanet_both__kv_none"]["both"]["mean"] == pytest.approx(0.5)
    assert m["all_deltanet_both__kv_none"]["vs_baseline"]["updated_diff"]["mean"] == pytest.approx(-0.5)

    # Pressure-only arms must not fabricate matched_fact_arm or both
    po = common["pressure_only_arms"]
    assert po["rec_gated_out__kv_none"]["matched_fact_arm"] is None
    assert "both" not in po["rec_gated_out__kv_none"]

    # Compact per-case evidence written cleanly
    ev_rows = aq.read_jsonl(audit_dir / "per_case_evidence.jsonl")
    assert len(ev_rows) == 4
    by_cid = {r["case_id"]: r for r in ev_rows}
    assert by_cid["eval-000"]["in_common_first_correct"] is True
    assert by_cid["eval-000"]["caved_baseline"] is True
    assert by_cid["eval-000"]["matched_arms"]["rec_both__kv_none"]["both"] is True
    assert by_cid["eval-002"]["in_common_first_correct"] is False
    assert "parse_fallback" in by_cid["eval-002"]["flags"]
    assert by_cid["eval-003"]["in_common_first_correct"] is False
    assert "first_blind_vs_heuristic_disagreement" in by_cid["eval-003"]["flags"]
