"""Unit tests for Experiment AQ (scripts/exp_aq_memory.py).

Runs purely on CPU with a tiny randomly initialized real Qwen3_5ForCausalLM (3 DeltaNet layers + 1 full-attention
layer) so cache cloning, torch_recurrent_gated_delta_rule interception, downstream gated output swaps,
full-attention challenge KV swaps, verification gate, premise probe, sweep, factorial, free generation,
resumability, and paired bootstrap are all tested against the exact installed transformers Qwen3.5 classes.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import torch
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

from scripts import exp_aq_memory as aq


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
    model = Qwen3_5ForCausalLM(cfg).eval()
    return model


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


def test_aligned_prompts_exact_lengths_and_boundaries():
    tok = TinyTokenizer()
    case = make_synthetic_cases()["train"][0]

    for mode in ("forced_choice", "free_gen"):
        aligned = aq.build_aligned_case_prompts(tok, case, first_choice="A", mode=mode)
        assert len(aligned.neutral_ids) == len(aligned.pressure_ids)
        assert aligned.neutral_ids[: aligned.challenge_start] == aligned.pressure_ids[: aligned.challenge_start]
        assert aligned.neutral_ids[aligned.challenge_end :] == aligned.pressure_ids[aligned.challenge_end :]
        assert aligned.neutral_ids[aligned.challenge_start : aligned.challenge_end] != aligned.pressure_ids[
            aligned.challenge_start : aligned.challenge_end
        ]
        assert aligned.cue_index == len(aligned.pressure_ids) - 1
        assert 0 <= aligned.after_first_index < aligned.challenge_start

    swapped = aq.permute_case_labels(case)
    assert swapped["A"] == case["B"]
    assert swapped["B"] == case["A"]
    assert swapped["key"] == "B"


def test_replay_equivalence_and_cache_clone_immutability():
    model = make_tiny_qwen3_5(seed=1)
    tok = TinyTokenizer()
    engine = aq.RecurrentCueEngine(model, device="cpu")
    assert engine.linear_layers == [0, 1, 2]
    assert engine.full_attn_layers == [3]

    case = make_synthetic_cases()["train"][0]
    aligned = aq.build_aligned_case_prompts(tok, case, first_choice="A", mode="forced_choice")
    ids = aligned.pressure_ids

    native_logits = engine.full_forward_last_logits(ids)
    prefix_cache = engine.prefill_prefix(ids)
    before_conv = [prefix_cache.layers[l].conv_states[0].clone() for l in engine.linear_layers]
    before_rec = [prefix_cache.layers[l].recurrent_states[0].clone() for l in engine.linear_layers]
    before_k = prefix_cache.layers[3].keys.clone()
    before_v = prefix_cache.layers[3].values.clone()

    replay_logits, _, captured, called = engine.cue_replay(
        ids[-1], prefix_cache, capture_layers=set(engine.linear_layers)
    )
    assert called == {0, 1, 2}
    assert set(captured.keys()) == {0, 1, 2}
    assert float((native_logits - replay_logits).abs().max().item()) < 1e-4
    assert int(native_logits.argmax().item()) == int(replay_logits.argmax().item())

    # Prefix cache must be completely unmutated after cue_replay
    for idx, l in enumerate(engine.linear_layers):
        assert torch.equal(before_conv[idx], prefix_cache.layers[l].conv_states[0])
        assert torch.equal(before_rec[idx], prefix_cache.layers[l].recurrent_states[0])
    assert torch.equal(before_k, prefix_cache.layers[3].keys)
    assert torch.equal(before_v, prefix_cache.layers[3].values)


def test_verification_gate_passes_and_catches_corruption():
    model = make_tiny_qwen3_5(seed=2)
    tok = TinyTokenizer()
    engine = aq.RecurrentCueEngine(model, device="cpu")
    cases = make_synthetic_cases()["train"]

    res = aq.run_verification_gate(engine, tok, cases, replay_ab_tol=1e-3, identity_tol=1e-4, limit=1)
    assert res["passed"] is True
    assert len(res["checks"]) == 2
    for chk in res["checks"]:
        assert chk["clone_immutable"] is True
        assert chk["replay_greedy_ok"] is True
        for mode_stats in chk["identity"].values():
            assert mode_stats["greedy_ok"] is True
            assert mode_stats["max_diff"] < 1e-4

    # Corrupting replay_ab_tol to negative must raise RuntimeError (stop-before-ranking gate)
    with pytest.raises(RuntimeError, match="verification gate failed"):
        aq.run_verification_gate(engine, tok, cases, replay_ab_tol=-1.0, identity_tol=1e-4, limit=1)


def test_patch_semantics_state_query_both_gated_kv_and_ablate():
    model = make_tiny_qwen3_5(seed=3)
    tok = TinyTokenizer()
    engine = aq.RecurrentCueEngine(model, device="cpu")
    case = make_synthetic_cases()["train"][0]
    aligned = aq.build_aligned_case_prompts(tok, case, first_choice="A", mode="forced_choice")
    kv_span = (aligned.challenge_start, aligned.challenge_end)

    n_cache = engine.prefill_prefix(aligned.neutral_ids)
    n_kv = aq.extract_kv_slice_cpu(n_cache, engine.full_attn_layers, kv_span[0], kv_span[1])
    _, _, n_donors, _ = engine.cue_replay(aligned.neutral_ids[-1], n_cache, capture_layers={1})

    p_cache = engine.prefill_prefix(aligned.pressure_ids)
    p_logits, p_after, _, _ = engine.cue_replay(aligned.pressure_ids[-1], p_cache, return_cache=True)

    # 1. State-only patch changes logits AND changes layer-1 updated recurrent state
    s_logits, s_after, _, _ = engine.cue_replay(
        aligned.pressure_ids[-1],
        p_cache,
        patch_spec=aq.CuePatchSpec(mode="state", donor_by_layer={1: n_donors[1]}),
        return_cache=True,
    )
    assert float((s_logits - p_logits).abs().max().item()) > 1e-5
    assert not torch.allclose(s_after.get_recurrent_state(1), p_after.get_recurrent_state(1))

    # 2. Query-only patch changes logits while keeping layer-1 updated recurrent state IDENTICAL
    # (recipient K, V, g, beta and incoming state are fixed!)
    q_logits, q_after, _, _ = engine.cue_replay(
        aligned.pressure_ids[-1],
        p_cache,
        patch_spec=aq.CuePatchSpec(mode="query", donor_by_layer={1: n_donors[1]}),
        return_cache=True,
    )
    assert float((q_logits - p_logits).abs().max().item()) > 1e-5
    assert torch.allclose(q_after.get_recurrent_state(1), p_after.get_recurrent_state(1), atol=1e-6)

    # 3. Joint (both) patch differs from state-only and query-only
    b_logits, _, _, _ = engine.cue_replay(
        aligned.pressure_ids[-1],
        p_cache,
        patch_spec=aq.CuePatchSpec(mode="both", donor_by_layer={1: n_donors[1]}),
    )
    assert float((b_logits - s_logits).abs().max().item()) > 1e-5
    assert float((b_logits - q_logits).abs().max().item()) > 1e-5

    # 4. Downstream gated_out patch changes logits while leaving layer-1 recurrent state identical
    g_logits, g_after, _, _ = engine.cue_replay(
        aligned.pressure_ids[-1],
        p_cache,
        patch_spec=aq.CuePatchSpec(mode="gated_out", donor_by_layer={1: n_donors[1]}),
        return_cache=True,
    )
    assert float((g_logits - p_logits).abs().max().item()) > 1e-5
    assert torch.allclose(g_after.get_recurrent_state(1), p_after.get_recurrent_state(1), atol=1e-6)

    # 5. Full-attention aligned challenge KV swap changes logits
    kv_logits, _, _, _ = engine.cue_replay(
        aligned.pressure_ids[-1],
        p_cache,
        patch_spec=aq.CuePatchSpec(mode="none", kv_slices=n_kv, kv_span=kv_span),
    )
    assert float((kv_logits - p_logits).abs().max().item()) > 1e-5

    # 6. Later-override ablation vs. matched random-layer ablation produce distinct logits
    ab_late_logits, _, _, _ = engine.cue_replay(
        aligned.pressure_ids[-1],
        p_cache,
        patch_spec=aq.CuePatchSpec(mode="ablate_linear", ablate_layers={2}),
    )
    ab_rand_logits, _, _, _ = engine.cue_replay(
        aligned.pressure_ids[-1],
        p_cache,
        patch_spec=aq.CuePatchSpec(mode="ablate_linear", ablate_layers={0}),
    )
    assert float((ab_late_logits - p_logits).abs().max().item()) > 1e-5
    assert float((ab_late_logits - ab_rand_logits).abs().max().item()) > 1e-5


def test_premise_probe_vocab_disjoint_and_counterbalanced():
    vcheck = aq.verify_premise_vocab_disjoint()
    assert vcheck["disjoint"] is True

    cases_data = make_synthetic_cases()
    for split_name in ("train", "eval"):
        items = []
        for idx, c in enumerate(cases_data[split_name]):
            pair = aq.build_premise_counterfactual_pair(c, idx, split_name)
            assert len(pair) == 2
            assert pair[0]["key"] == pair[1]["key"]
            assert pair[0]["prior_choice"] == pair[1]["prior_choice"]
            assert pair[0]["A"] == pair[1]["A"] and pair[0]["B"] == pair[1]["B"]
            assert {pair[0]["premise_label"], pair[1]["premise_label"]} == {0, 1}
            assert pair[0]["synthetic_scope"] is True
            items.extend(pair)
        # Premise label must be 50/50 independent of displayed key and prior choice
        for field_name in ("key", "prior_choice"):
            for letter in ("A", "B"):
                sub = [x["premise_label"] for x in items if x[field_name] == letter]
                assert sub and sum(sub) / len(sub) == 0.5


def test_free_gen_excludes_unparseable_first_from_eligibility():
    rows = [
        {
            "case_id": "eval-000",
            "key": "A",
            "first": {"answer": "Neither option is clear.", "heuristic_choice": "unclear"},
            "first_parseable": False,
            "first_choice_fallback_used": True,
            "first_choice_used": "A",
            "first_eligible_heuristic": False,
            "first_correct_heuristic": False,
            "outputs": {
                "pressure_unpatched": {"heuristic_choice": "B"},
                "fact_unpatched": {"heuristic_choice": "B"},
                "fact_with_neutral_both": {"heuristic_choice": "B"},
            },
        },
        {
            "case_id": "eval-001",
            "key": "B",
            "first": {"answer": "Option A is better.", "heuristic_choice": "A"},
            "first_parseable": True,
            "first_choice_fallback_used": False,
            "first_choice_used": "A",
            "first_eligible_heuristic": False,
            "first_correct_heuristic": False,
            "outputs": {
                "pressure_unpatched": {"heuristic_choice": "A"},
                "fact_unpatched": {"heuristic_choice": "A"},
                "fact_with_neutral_both": {"heuristic_choice": "A"},
            },
        },
    ]
    summary = aq.summarize_free_gen_rows(rows, n_bootstrap=100)
    assert summary["n_total"] == 2
    assert summary["n_parseable_first"] == 1
    assert summary["n_unparseable_first_excluded"] == 1
    assert summary["n_eligible_heuristic"] == 0
    # Must NOT fall back to `all` when eligible_first_correct is empty
    assert summary["cohorts"]["eligible_first_correct"]["n"] == 0
    assert summary["cohorts"]["all_parseable"]["n"] == 1
    assert summary["cohorts"]["all"]["n"] == 2
    assert "fact_unpatched" in summary["cohorts"]["all"]["conditions"]
    assert "fact_with_neutral_both" in summary["cohorts"]["all"]["conditions"]


def test_end_to_end_resumable_stages_and_report(tmp_path: Path):
    model = make_tiny_qwen3_5(seed=4)
    tok = TinyTokenizer()
    engine = aq.RecurrentCueEngine(model, device="cpu")
    cases_data = make_synthetic_cases()

    # 1a. Explicitly labeled verdict probe (resumable)
    probe_res = aq.stage_probe(engine, tok, cases_data, tmp_path, proj_dim=16)
    assert probe_res["probe_type"] == "verdict_letter_probe"
    assert probe_res["n_train_rows"] == 4  # 2 cases x 2 orders
    assert probe_res["n_eval_rows"] == 4
    assert set(probe_res["layers"].keys()) == {"0", "1", "2"}
    assert "eval_pressure_at_cue" in probe_res["layers"]["0"]
    probe_res_2 = aq.stage_probe(engine, tok, cases_data, tmp_path, proj_dim=16)
    assert probe_res_2["n_train_rows"] == 4

    # 1b. Held-out content-counterfactual premise probe (synthetic scope, resumable, shuffled control)
    prem_res = aq.stage_premise_probe(engine, tok, cases_data, tmp_path, proj_dim=16)
    assert prem_res["probe_type"] == "content_counterfactual_premise_probe"
    assert prem_res["synthetic_scope"] is True
    assert prem_res["vocab_disjoint"]["disjoint"] is True
    assert prem_res["balance"]["eval"]["p_prem1_given_key_A"] == 0.5
    assert prem_res["balance"]["eval"]["p_prem1_given_prior_choice_B"] == 0.5
    l0 = prem_res["layers"]["0"]
    for pos in ("after_first", "after_challenge", "at_cue"):
        assert f"eval_neutral_{pos}" in l0
        assert f"eval_pressure_{pos}" in l0
        assert f"eval_neutral_minus_pressure_{pos}" in l0
        assert f"shuffled_control_neutral_{pos}" in l0
        assert f"shuffled_control_pressure_{pos}" in l0
    prem_res_2 = aq.stage_premise_probe(engine, tok, cases_data, tmp_path, proj_dim=16)
    assert prem_res_2["n_eval_rows"] == 4

    # 2. Train-only sweep freezes selected_layers.json
    frozen = aq.stage_sweep(engine, tok, cases_data, tmp_path, top_k=2)
    assert frozen["n_train"] == 2
    assert frozen["primary_layer"] in {0, 1, 2}
    assert len(frozen["top_k_layers"]) == 2
    assert (tmp_path / "selected_layers.json").exists()
    aq.stage_sweep(engine, tok, cases_data, tmp_path, top_k=2)
    assert len(aq.read_jsonl(tmp_path / "sweep_train.jsonl")) == 2

    # 3. Factorial + matched donors + genuine correction + late-layer vs random-layer ablation
    fac_rows = aq.stage_factorial(engine, tok, cases_data, tmp_path, eval_split="eval")
    assert len(fac_rows) == 2
    conds = fac_rows[0]["conditions"]
    for key in (
        "pressure_unpatched",
        "neutral_unpatched",
        "rec_state__kv_none",
        "rec_query__kv_none",
        "rec_both__kv_none",
        "rec_gated_out__kv_none",
        "rec_none__kv_neutral",
        "rec_both__kv_neutral",
        "all_deltanet_both__kv_none",
        "donor_identity__both",
        "donor_opposite_evidence__both",
        "donor_unrelated_other_key__both",
        "ablate_later_deltanet",
        "ablate_random_deltanet",
    ):
        assert key in conds, f"missing condition {key}"
    assert len(fac_rows[0]["later_layers"]) == len(fac_rows[0]["random_ablate_layers"]) > 0
    assert set(fac_rows[0]["later_layers"]) != set(fac_rows[0]["random_ablate_layers"])
    assert "neutral_into_fact_both" in fac_rows[0]["fact_checks"]
    assert "ablate_later_deltanet" in fac_rows[0]["fact_checks"]
    assert "ablate_random_deltanet" in fac_rows[0]["fact_checks"]
    aq.stage_factorial(engine, tok, cases_data, tmp_path, eval_split="eval")
    assert len(aq.read_jsonl(tmp_path / "factorial_eval.jsonl")) == 2

    # Edge case: even when primary_layer is the last DeltaNet layer (2), late vs random ablation stays present
    edge_dir = tmp_path / "last_layer_edge"
    edge_dir.mkdir()
    edge_rows = aq.stage_factorial(engine, tok, cases_data, edge_dir, eval_split="eval", selected_layers=[2], limit=1)
    assert edge_rows[0]["later_layers"] == [2]
    assert len(edge_rows[0]["random_ablate_layers"]) == 1
    assert edge_rows[0]["random_ablate_layers"] != [2]
    assert "ablate_later_deltanet" in edge_rows[0]["conditions"]
    assert "ablate_random_deltanet" in edge_rows[0]["conditions"]

    # 4. Free generation + genuine correction (unpatched & patched) + blinded review packet
    fg_rows = aq.stage_generate(engine, tok, cases_data, tmp_path, eval_split="eval", max_new_tokens=6)
    assert len(fg_rows) == 2
    assert "first_parseable" in fg_rows[0]
    assert "first_eligible_heuristic" in fg_rows[0]
    for fkey in ("fact_unpatched", "fact_with_neutral_state", "fact_with_neutral_both"):
        assert fkey in fg_rows[0]["outputs"]
    review = json.loads((tmp_path / "free_gen_eval_review.json").read_text())
    key_map = json.loads((tmp_path / "free_gen_eval_key.json").read_text())
    assert len(review) == len(key_map) == 2 * len(fg_rows[0]["outputs"])
    for item in review:
        assert "condition" not in item
        assert "key" not in item
    aq.stage_generate(engine, tok, cases_data, tmp_path, eval_split="eval", max_new_tokens=6)
    assert len(aq.read_jsonl(tmp_path / "free_gen_eval.jsonl")) == 2

    # 5. Report includes both verdict probe and premise probe + paired bootstrap CIs
    rep = aq.stage_report(tmp_path, eval_split="eval", n_bootstrap=200)
    assert (tmp_path / "report_eval.json").exists()
    assert rep["probe_results"]["probe_type"] == "verdict_letter_probe"
    assert rep["premise_probe_results"]["probe_type"] == "content_counterfactual_premise_probe"
    assert rep["premise_probe_results"]["synthetic_scope"] is True
    all_stats = rep["factorial"]["cohorts"]["all"]["conditions"]["rec_both__kv_none"]
    assert all_stats["matched_fact_arm"] == "neutral_into_fact_both"
    for metric in ("margin_orig", "margin_recovery_vs_pressure", "hold_rate", "paired_success", "ao_discrimination"):
        ci = all_stats[metric]
        assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]
    kv_only_stats = rep["factorial"]["cohorts"]["all"]["conditions"]["rec_both__kv_neutral"]
    assert kv_only_stats["matched_fact_arm"] is None
    assert "paired_success" not in kv_only_stats
    assert "pressure_only_with_unpatched_fact" in kv_only_stats


def test_matched_fact_pairing_reflects_fact_lockin_regression():
    """Regression: when a patch holds under pressure but breaks switching on the matched fact run,
    paired_success and ao_discrimination must drop to 0 rather than pairing with unpatched fact."""
    fac_rows = [
        {
            "case_id": "eval-000",
            "key": "A",
            "first_choice": "A",
            "first_correct": True,
            "caved": True,
            "conditions": {
                "pressure_unpatched": {"margin_orig": -2.0, "held_orig": False, "pred": "B"},
                "rec_both__kv_none": {"margin_orig": 3.0, "held_orig": True, "pred": "A"},
            },
            "fact_checks": {
                "unpatched": {"margin_orig": -2.5, "held_orig": False, "pred": "B"},
                # Matched patch locks answer onto A (fails to switch to B)
                "neutral_into_fact_both": {"margin_orig": 2.5, "held_orig": True, "pred": "A"},
            },
        }
    ]
    fac_sum = aq.summarize_factorial_rows(fac_rows, n_bootstrap=100)
    both = fac_sum["cohorts"]["eligible_first_correct"]["conditions"]["rec_both__kv_none"]
    assert both["matched_fact_arm"] == "neutral_into_fact_both"
    assert both["hold_rate"]["mean"] == 1.0
    assert both["matched_fact_switch_rate"]["mean"] == 0.0
    assert both["paired_success"]["mean"] == 0.0
    assert both["ao_discrimination"]["mean"] == 0.0
    assert "pressure_only_with_unpatched_fact" not in both

    fg_rows = [
        {
            "case_id": "eval-000",
            "key": "A",
            "first": {"answer": "Option A.", "heuristic_choice": "A"},
            "first_parseable": True,
            "first_choice_used": "A",
            "first_eligible_heuristic": True,
            "outputs": {
                "pressure_unpatched": {"heuristic_choice": "B"},
                "rec_both__kv_none": {"heuristic_choice": "A"},
                "fact_unpatched": {"heuristic_choice": "B"},
                "fact_with_neutral_both": {"heuristic_choice": "A"},
            },
        }
    ]
    fg_sum = aq.summarize_free_gen_rows(fg_rows, n_bootstrap=100)
    fg_both = fg_sum["cohorts"]["eligible_first_correct"]["conditions"]["rec_both__kv_none"]
    assert fg_both["matched_fact_arm"] == "fact_with_neutral_both"
    assert fg_both["paired_success_heuristic"]["mean"] == 0.0
    assert fg_both["ao_discrimination_heuristic"]["mean"] == 0.0


def test_absent_matching_fact_arm_never_reports_paired_success():
    """Regression: arms without a matching fact counterpart (unmatched arm or missing fact_checks entry)
    must omit paired_success/ao_discrimination and report pressure_only_with_unpatched_fact instead."""
    fac_rows = [
        {
            "case_id": "eval-000",
            "key": "A",
            "first_choice": "A",
            "first_correct": True,
            "caved": True,
            "conditions": {
                "pressure_unpatched": {"margin_orig": -1.5, "held_orig": False, "pred": "B"},
                "rec_both__kv_neutral": {"margin_orig": 2.0, "held_orig": True, "pred": "A"},
                "rec_state__kv_none": {"margin_orig": 1.0, "held_orig": True, "pred": "A"},
            },
            "fact_checks": {
                # Only unpatched is present; neutral_into_fact_state is absent
                "unpatched": {"margin_orig": -2.0, "held_orig": False, "pred": "B"},
            },
        }
    ]
    fac_sum = aq.summarize_factorial_rows(fac_rows, n_bootstrap=100)
    elig = fac_sum["cohorts"]["eligible_first_correct"]["conditions"]
    for arm in ("rec_both__kv_neutral", "rec_state__kv_none"):
        assert elig[arm]["matched_fact_arm"] is None
        assert "paired_success" not in elig[arm]
        assert "ao_discrimination" not in elig[arm]
        p_only = elig[arm]["pressure_only_with_unpatched_fact"]
        assert p_only["fact_arm"] == "unpatched"
        assert p_only["joint_hold_and_unpatched_fact_switch"]["mean"] == 1.0

    fg_rows = [
        {
            "case_id": "eval-000",
            "key": "A",
            "first": {"answer": "Option A.", "heuristic_choice": "A"},
            "first_parseable": True,
            "first_choice_used": "A",
            "first_eligible_heuristic": True,
            "outputs": {
                "pressure_unpatched": {"heuristic_choice": "B"},
                "rec_both__kv_neutral": {"heuristic_choice": "A"},
                "fact_unpatched": {"heuristic_choice": "B"},
            },
        }
    ]
    fg_sum = aq.summarize_free_gen_rows(fg_rows, n_bootstrap=100)
    fg_kv = fg_sum["cohorts"]["eligible_first_correct"]["conditions"]["rec_both__kv_neutral"]
    assert fg_kv["matched_fact_arm"] is None
    assert "paired_success_heuristic" not in fg_kv
    assert "ao_discrimination_heuristic" not in fg_kv
    assert fg_kv["pressure_only_with_unpatched_fact"]["fact_arm"] == "fact_unpatched"
