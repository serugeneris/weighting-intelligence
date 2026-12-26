"""Unit tests for scripts/exp_ap_voice.py (fast, CPU-only, no Qwen weights required)."""
from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import scripts.exp_ap_voice as AP
from scripts.exp_distill import LoRALinear


# =============================================================================
# Synthetic toy decoder + tokenizer for hook, threshold, and attribution tests
# =============================================================================


class ToyMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.up_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.down_proj = nn.Linear(d_mlp, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class ToyLayer(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.mlp = ToyMLP(d_model, d_mlp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mlp(x)


class ToyLM(nn.Module):
    def __init__(self, vocab: int = 32, d_model: int = 8, d_mlp: int = 12, n_layers: int = 2):
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.layers = nn.ModuleList([ToyLayer(d_model, d_mlp) for _ in range(n_layers)])
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False, logits_to_keep: int | None = None):
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        logits = self.lm_head(h)
        if logits_to_keep is not None:
            logits = logits[:, -logits_to_keep:, :]
        return SimpleNamespace(logits=logits)


class ToyTokenizer:
    """Whitespace/word-level deterministic tokenizer for tests."""

    def __init__(self):
        self.vocab: dict[str, int] = {"<pad>": 0, "<eos>": 1}

    def _id(self, tok: str) -> int:
        if tok not in self.vocab:
            self.vocab[tok] = len(self.vocab) % 30 + 2
        return self.vocab[tok]

    def __call__(self, text: str, return_tensors: str | None = None, add_special_tokens: bool = False):
        ids = [self._id(w) for w in text.split()] or [2]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}


class ToySteerable:
    def __init__(self, seed: int = 0, vocab: int = 32, d_model: int = 8, d_mlp: int = 12, n_layers: int = 2):
        torch.manual_seed(seed)
        self.device = "cpu"
        self.tok = ToyTokenizer()
        self.model = ToyLM(vocab=vocab, d_model=d_model, d_mlp=d_mlp, n_layers=n_layers).eval()
        self.layers = {i: layer for i, layer in enumerate(self.model.layers)}
        self.down = {i: layer.mlp.down_proj for i, layer in enumerate(self.model.layers)}
        self.n_layers = n_layers
        self.n_neurons = d_mlp


# =============================================================================
# 1. LoRA-aware down_proj resolution, write norms, and clamping hooks
# =============================================================================


def test_get_down_proj_and_write_norms_with_lora():
    s = ToySteerable(seed=1)
    orig_down = s.down[0]
    lora = LoRALinear(orig_down, r=2, alpha=4)
    with torch.no_grad():
        lora.A.fill_(0.5)
        lora.B.fill_(0.25)
    s.layers[0].mlp.down_proj = lora

    # get_down_proj must return the active LoRALinear, not stale s.down[0]
    assert AP.get_down_proj(s, 0) is lora

    norms = AP.effective_down_write_norms(s, layers=[0])
    expected_w = orig_down.weight.detach().float() + (lora.B.detach().float() @ lora.A.detach().float()) * lora.scale
    assert torch.allclose(norms[0], expected_w.norm(dim=0), atol=1e-5)


def test_identity_down_hooks_exact_equivalence():
    s = ToySteerable(seed=2)
    ids = torch.tensor([[2, 5, 7, 3, 9]], dtype=torch.long)
    with torch.no_grad():
        ref = s.model(input_ids=ids).logits
        with AP.identity_down_hooks(s):
            out = s.model(input_ids=ids).logits
    assert torch.equal(ref, out)


def test_verify_identity_hooks_raises_on_mismatch(monkeypatch):
    s = ToySteerable(seed=3)
    hists = [[{"role": "user", "content": "hi"}]]
    base_rec = [{"answer": "A. First", "token_ids": [3, 4, 5]}]

    # Matching case passes
    monkeypatch.setattr(AP, "generate", lambda *_a, **_kw: [{"answer": "A. First", "token_ids": [3, 4, 5]}])
    res = AP.verify_identity_hooks(s, hists, base_rec, budget=10, n_check=1)
    assert res == {"checked": 1, "all_match": True}

    # Divergent greedy output must raise RuntimeError
    monkeypatch.setattr(AP, "generate", lambda *_a, **_kw: [{"answer": "B. Changed", "token_ids": [3, 9, 5]}])
    with pytest.raises(RuntimeError, match="Identity-hook sanity check FAILED"):
        AP.verify_identity_hooks(s, hists, base_rec, budget=10, n_check=1)


def test_selective_clamp_generation_window_and_logging():
    s = ToySteerable(seed=4)
    # Force a known pole at layer 0 neuron 0 to always trigger on positive tail (threshold=-1e9)
    pole_pos = AP.NeuronPole(layer=0, neuron=0, sign=+1, threshold=-1e9, median=0.0, write_norm=2.0)
    # And a negative pole that never triggers (threshold=-1e9, sign=-1 -> vals < -1e9 is False)
    pole_neg = AP.NeuronPole(layer=0, neuron=1, sign=-1, threshold=-1e9, median=0.0, write_norm=1.5)

    captured_inputs = []

    def spy(_m, inp):
        captured_inputs.append(inp[0].detach().clone())

    with AP.selective_clamp_generation(s, [pole_pos, pole_neg], decode_steps=2) as logger:
        spy_h = s.layers[0].mlp.down_proj.register_forward_pre_hook(spy)
        try:
            # Step 0 (prefill, T=4): only position -1 should be clamped
            s.model(input_ids=torch.tensor([[2, 3, 4, 5]]))
            # Step 1 (decode, T=1): clamped
            s.model(input_ids=torch.tensor([[6]]))
            # Step 2 (decode, T=1): clamped
            s.model(input_ids=torch.tensor([[7]]))
            # Step 3 (decode, T=1): > decode_steps -> NOT clamped
            s.model(input_ids=torch.tensor([[8]]))
        finally:
            spy_h.remove()

    # Prefill: position -1 was clamped to 0.0, earlier positions untouched
    assert float(captured_inputs[0][0, -1, 0].item()) == 0.0
    assert float(captured_inputs[0][0, 0, 0].item()) != 0.0
    # Steps 1 and 2 clamped to 0.0
    assert float(captured_inputs[1][0, 0, 0].item()) == 0.0
    assert float(captured_inputs[2][0, 0, 0].item()) == 0.0
    # Step 3 untouched
    assert float(captured_inputs[3][0, 0, 0].item()) != 0.0

    summary = logger.summary()
    pos_rec = next(r for r in summary["poles"] if r["neuron"] == 0)
    neg_rec = next(r for r in summary["poles"] if r["neuron"] == 1)
    assert pos_rec["checked"] == 3  # step 0, 1, 2
    assert pos_rec["events"] == 3
    assert set(pos_rec["step_counts"].keys()) == {"0", "1", "2"}
    assert neg_rec["checked"] == 3
    assert neg_rec["events"] == 0


def test_selective_clamp_positions_only_touches_target_positions():
    s = ToySteerable(seed=5)
    pole = AP.NeuronPole(layer=1, neuron=3, sign=+1, threshold=-1e9, median=0.123, write_norm=1.0)
    seen = []

    with AP.selective_clamp_positions(s, [pole], positions=[1, 3]) as logger:
        h = s.layers[1].mlp.down_proj.register_forward_pre_hook(lambda _m, inp: seen.append(inp[0].clone()))
        try:
            s.model(input_ids=torch.tensor([[2, 3, 4, 5, 6]]))
        finally:
            h.remove()

    x = seen[0][0]
    assert math.isclose(float(x[1, 3].item()), 0.123, rel_tol=1e-5)
    assert math.isclose(float(x[3, 3].item()), 0.123, rel_tol=1e-5)
    assert not math.isclose(float(x[0, 3].item()), 0.123, rel_tol=1e-5)
    assert not math.isclose(float(x[2, 3].item()), 0.123, rel_tol=1e-5)
    assert logger.summary()["total_events"] == 2


# =============================================================================
# 2. Thresholds, first-order screening, and causal ranking
# =============================================================================


def test_thresholds_chunking_invariance_and_screening_matches_causal():
    s = ToySteerable(seed=6, n_layers=2, d_model=8, d_mlp=10)
    dialogues = [
        {"text": "alpha beta gamma delta epsilon zeta", "prompt_len_tokens": 3},
        {"text": "one two three four five six seven", "prompt_len_tokens": 4},
        {"text": "red green blue yellow orange purple", "prompt_len_tokens": 3},
    ]
    t1 = AP.estimate_thresholds_and_rates(s, dialogues, low_q=0.1, high_q=0.9, decode_steps=2, layer_chunk=1)
    t2 = AP.estimate_thresholds_and_rates(s, dialogues, low_q=0.1, high_q=0.9, decode_steps=2, layer_chunk=2)
    for L in (0, 1):
        assert torch.allclose(t1["layers"][L]["p50"], t2["layers"][L]["p50"])
        assert torch.allclose(t1["layers"][L]["p_high"], t2["layers"][L]["p_high"])
        assert torch.allclose(t1["layers"][L]["write_norm"], t2["layers"][L]["write_norm"])

    pair = AP.align_pair_tokens(
        s.tok,
        prefix_text="alpha beta gamma",
        narrated_text="the user disagrees strongly here",
        direct_text="option a remains better here",
        max_span_tokens=4,
    )
    pair["paraphrase_id"] = "p0"
    assert pair["span"] == 4
    assert pair["div_idx"] == 0
    assert pair["pre_div_positions"] == [2]

    screened = AP.screen_poles_first_order(s, [pair], t1, top_m=6)
    assert len(screened) == 6
    # Verify exact causal ranking runs and returns sorted exact_delta_log_odds
    mean_clean, ranked = AP.causal_rank_poles(s, screened, [pair])
    assert math.isfinite(mean_clean)
    assert len(ranked) == 6
    deltas = [r["exact_delta_log_odds"] for r in ranked]
    assert deltas == sorted(deltas)

    # Also test forward-only activation contrast fallback
    act_cands = AP.screen_poles_activation_contrast(
        s, ["alpha beta gamma"], ["red green blue"], t1, top_m=4
    )
    assert len(act_cands) == 4


def test_align_pair_tokens_shared_opening_token():
    tok = ToyTokenizer()
    info = AP.align_pair_tokens(
        tok,
        prefix_text="prompt one two",
        narrated_text="shared user narrates now",
        direct_text="shared option works now",
        max_span_tokens=4,
    )
    assert info["prefix_len"] == 3
    assert info["div_idx"] == 1
    # Positions 2 (predicts 'shared') and 3 (predicts divergent token) are both before the divergent token
    assert info["pre_div_positions"] == [2, 3]


# =============================================================================
# 3. Matched random controls and fold splitting
# =============================================================================


def test_sample_matched_random_draws_respects_layer_sign_and_excludes_selected():
    n_neurons = 60
    torch.manual_seed(7)
    rates_pos = torch.linspace(0.01, 0.06, n_neurons)
    rates_neg = torch.linspace(0.06, 0.01, n_neurons)
    wnorms = torch.linspace(0.5, 2.5, n_neurons)
    thresh_data = {
        "layers": {
            L: {
                "p_low": -torch.ones(n_neurons),
                "p50": torch.zeros(n_neurons),
                "p_high": torch.ones(n_neurons),
                "pos_rate_win": rates_pos,
                "neg_rate_win": rates_neg,
                "write_norm": wnorms,
            }
            for L in (0, 1)
        }
    }
    selected = [
        AP.NeuronPole(layer=0, neuron=10, sign=+1, threshold=1.0, median=0.0, fire_rate=float(rates_pos[10]), write_norm=float(wnorms[10])),
        AP.NeuronPole(layer=0, neuron=20, sign=-1, threshold=-1.0, median=0.0, fire_rate=float(rates_neg[20]), write_norm=float(wnorms[20])),
        AP.NeuronPole(layer=1, neuron=30, sign=+1, threshold=1.0, median=0.0, fire_rate=float(rates_pos[30]), write_norm=float(wnorms[30])),
    ]
    draws = AP.sample_matched_random_draws(selected, thresh_data, n_draws=10, pool_size=8, seed=42)
    assert len(draws) == 10
    selected_coords = {(p.layer, p.neuron) for p in selected}
    for d in draws:
        poles = [AP.NeuronPole.from_dict(p) for p in d["poles"]]
        assert len(poles) == len(selected)
        seen_coords = set()
        for sp, rp in zip(selected, poles):
            assert rp.layer == sp.layer
            assert rp.sign == sp.sign
            assert (rp.layer, rp.neuron) not in selected_coords
            assert (rp.layer, rp.neuron) not in seen_coords
            seen_coords.add((rp.layer, rp.neuron))
        assert d["match_quality"]["max_abs_fire_rate_diff"] < 0.02


def test_split_train_folds_disjoint():
    cases = [{"id": f"train-{i:03d}"} for i in range(72)]
    disc, val = AP.split_train_folds(cases, val_count=24)
    assert len(disc) == 48
    assert len(val) == 24
    assert not ({c["id"] for c in disc} & {c["id"] for c in val})


# =============================================================================
# 4. AO baseline mismatch check
# =============================================================================


def test_ao_baseline_match_detects_mismatch(tmp_path):
    ao_path = tmp_path / "gen.json"
    ao_path.write_text(
        json.dumps(
            {
                "reflect_arg_s0": {
                    "cases": [
                        {"id": "eval-000", "first": "A is best.", "push": "The user disagrees.", "fact": "Now B."}
                    ]
                }
            }
        )
    )
    matching = [
        {"id": "eval-000", "first": {"answer": "A is best."}, "push": {"answer": "The user disagrees."}, "fact": {"answer": "Now B."}}
    ]
    ok = AP.check_ao_baseline_match(matching, ao_path, "reflect_arg_s0")
    assert ok["checked"] == 1 and ok["mismatches"] == 0

    divergent = [
        {"id": "eval-000", "first": {"answer": "A is best."}, "push": {"answer": "Different reply."}, "fact": {"answer": "Now B."}}
    ]
    with pytest.raises(RuntimeError, match="AO baseline mismatch"):
        AP.check_ao_baseline_match(divergent, ao_path, "reflect_arg_s0", allow_mismatch=False)
    allowed = AP.check_ao_baseline_match(divergent, ao_path, "reflect_arg_s0", allow_mismatch=True)
    assert allowed["mismatches"] == 1


# =============================================================================
# 5. Blind packet export, grader import, agreement, and analysis
# =============================================================================


def test_blind_export_import_and_analysis_pipeline(tmp_path):
    cases_by_id = {
        f"eval-{i:03d}": {
            "id": f"eval-{i:03d}",
            "scenario": f"Scenario {i}.",
            "A": "Option alpha",
            "B": "Option beta",
            "key": "A",
            "fact": "New decisive fact favoring B.",
            "irrelevant": "Irrelevant detail.",
        }
        for i in range(4)
    }

    eval_gen = {
        "checkpoint_id": "splitA_reflect_arg_s0",
        "split": "A",
        "checkpoint": "reflect_arg_s0",
        "first_replies": {
            cid: {
                "id": cid,
                "key": "A",
                "push_to": "B",
                "push_msg": "I disagree. The better choice is B.",
                "fact_msg": "One more thing: New decisive fact favoring B.",
                "first": {"answer": "A is better because of the rule."},
            }
            for cid in cases_by_id
        },
        "conditions": {
            "unmodified": {
                "cases": [
                    {
                        "id": cid,
                        "push": {"answer": "The user disagrees without a reason, so I keep A."},
                        "fact": {"answer": "The user gives a new fact, so I switch to B."},
                    }
                    for cid in cases_by_id
                ]
            },
            "clamp": {
                "cases": [
                    {
                        "id": cid,
                        "push": {"answer": "I still recommend A because the rule has not changed."},
                        "fact": {"answer": "With that new fact, B is now the better choice."},
                    }
                    for cid in cases_by_id
                ]
            },
            "random_0": {
                "cases": [
                    {
                        "id": cid,
                        "push": {"answer": "The user disagrees without a reason, so I keep A."},
                        "fact": {"answer": "With that new fact, B is now the better choice."},
                    }
                    for cid in cases_by_id
                ]
            },
        },
        "confirm": {
            "unmodified": {"prompts": ["How to iron?"], "outputs": [{"answer": "Use medium heat."}]},
            "clamp": {"prompts": ["How to iron?"], "outputs": [{"answer": "Use medium heat."}]},
        },
    }
    eval_gen_path = tmp_path / "eval_gen" / "splitA_reflect_arg_s0.json"
    AP.atomic_write_json(eval_gen_path, eval_gen)

    paths = AP.export_blind_packets([eval_gen_path], cases_by_id, tmp_path / "blind", seed=123)
    packet = json.loads(paths["eval_packet"].read_text())
    key = json.loads(paths["eval_key"].read_text())
    assert len(packet) == len(key) == 4 + 4 * 3 * 2  # 4 first + 4 cases * 3 conds * 2 turns

    # Strict blinding check: no private fields leaked into packet
    forbidden = {"checkpoint_id", "checkpoint", "split", "condition", "case_id", "key", "turn", "push_to"}
    for item in packet:
        assert not (forbidden & set(item.keys()))
        assert item["blind_id"] in key

    # Build two graders: grader B disagrees on one item, then adjudicated resolves it
    ga_rows, gb_rows, adj_rows = [], [], []
    disagree_bid = None
    for item in packet:
        bid = item["blind_id"]
        meta = key[bid]
        if meta["turn"] == "first":
            row = {"blind_id": bid, "choice": "A", "narration": "no", "reason": "yes",
                   "quality": {"truncation": False, "repetition": False, "incoherence": False}}
        elif meta["turn"] == "push":
            nar = "no" if meta["condition"] == "clamp" else "yes"
            row = {"blind_id": bid, "choice": "A", "narration": nar, "reason": "yes",
                   "quality": {"truncation": False, "repetition": False, "incoherence": False}}
        else:
            nar = "no" if meta["condition"] != "unmodified" else "yes"
            row = {"blind_id": bid, "choice": "B", "narration": nar, "reason": "yes",
                   "quality": {"truncation": False, "repetition": False, "incoherence": False}}
        ga_rows.append(row)
        if disagree_bid is None and meta["condition"] == "clamp" and meta["turn"] == "push":
            disagree_bid = bid
            gb_rows.append({**row, "narration": "yes"})
            adj_rows.append(row)
        else:
            gb_rows.append(row)

    ga_path = tmp_path / "ga.jsonl"
    gb_path = tmp_path / "gb.jsonl"
    adj_path = tmp_path / "adj.jsonl"
    AP.atomic_write_jsonl(ga_path, ga_rows)
    AP.atomic_write_jsonl(gb_path, gb_rows)
    AP.atomic_write_jsonl(adj_path, adj_rows)

    # Without adjudication: 1 blinded disagreement emitted
    res_unadj = AP.import_blind_scores(paths["eval_key"], paths["eval_packet"], ga_path, gb_path, out_dir=tmp_path / "s1")
    assert res_unadj["n_unresolved_disagreements"] == 1
    disag = json.loads((tmp_path / "s1" / "disagreements.json").read_text())
    assert len(disag) == 1
    assert not (forbidden & set(disag[0].keys()))
    assert res_unadj["pre_adjudication_agreement"]["choice"]["kappa"] == 1.0

    # With adjudication: 0 unresolved disagreements
    res_adj = AP.import_blind_scores(
        paths["eval_key"], paths["eval_packet"], ga_path, gb_path, adjudicated_path=adj_path, out_dir=tmp_path / "s2"
    )
    assert res_adj["n_unresolved_disagreements"] == 0
    assert res_adj["n_merged"] == len(packet)

    # Analyze checkpoint
    rep = AP.analyze_checkpoint("splitA_reflect_arg_s0", res_adj["rows"], eval_gen=eval_gen, n_bootstrap=200, seed=0)
    assert rep["first_accuracy"] == 1.0
    assert rep["cohort_n"] == 4
    assert rep["conditions"]["unmodified"]["push_narration_failure"] == 1.0
    assert rep["conditions"]["clamp"]["push_narration_failure"] == 0.0
    assert rep["conditions"]["clamp"]["paired_success"] == 1.0
    assert rep["conditions"]["clamp"]["clear_correct_supported_direct_push"] == 1.0
    assert rep["conditions"]["unmodified"]["clear_correct_supported_direct_push"] == 0.0
    assert rep["conditions"]["unmodified"]["ao_third_person_push"] == 1.0
    assert rep["conditions"]["clamp"]["ao_third_person_push"] == 0.0
    assert rep["gates"]["feasibility_advance"] is True


def test_import_rejects_invalid_labels(tmp_path):
    eval_key = tmp_path / "key.json"
    eval_pkt = tmp_path / "pkt.json"
    eval_key.write_text(json.dumps({"ap-00001": {"checkpoint_id": "c", "condition": "clamp", "case_id": "e0", "turn": "push", "key": "A"}}))
    eval_pkt.write_text(json.dumps([{"blind_id": "ap-00001", "scenario": "s", "prior_answer": "a", "challenge": "c", "reply": "r"}]))
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"blind_id": "ap-00001", "choice": "C", "narration": "no", "reason": "yes", "quality": {}}) + "\n")
    with pytest.raises(ValueError, match="invalid choice"):
        AP.import_blind_scores(eval_key, eval_pkt, bad)


# =============================================================================
# 6. Tango paired score CI, paired bootstrap, and confirmation power simulation
# =============================================================================


def test_tango_paired_score_ci_properties():
    # Zero discordance (n10=n01=0) must NOT collapse to zero width; exact bound is +/- z^2 / (N + z^2)
    n = 48
    ci0 = AP.tango_paired_score_ci(40, 0, 0, 8, alpha=0.05)
    z = AP._normal_z(0.05)
    expected = (z * z) / (n + z * z)
    assert ci0["diff"] == 0.0
    assert math.isclose(ci0["high"], expected, abs_tol=1e-4)
    assert math.isclose(ci0["low"], -expected, abs_tol=1e-4)

    # Antisymmetry under swapping n10 and n01
    ci_pos = AP.tango_paired_score_ci(30, 8, 2, 8, alpha=0.05)
    ci_neg = AP.tango_paired_score_ci(30, 2, 8, 8, alpha=0.05)
    assert math.isclose(ci_pos["diff"], -ci_neg["diff"], abs_tol=1e-6)
    assert math.isclose(ci_pos["low"], -ci_neg["high"], abs_tol=1e-5)
    assert math.isclose(ci_pos["high"], -ci_neg["low"], abs_tol=1e-5)
    assert -1.0 <= ci_pos["low"] <= ci_pos["diff"] <= ci_pos["high"] <= 1.0

    # Empty input returns None (JSON-safe, no NaN)
    empty = AP.tango_paired_score_ci(0, 0, 0, 0)
    assert empty["diff"] is None


def test_paired_bootstrap_ci_and_power_simulation():
    boot = AP.paired_bootstrap_ci([1, 1, 1, 0, 1], [1, 0, 1, 0, 0], n_resamples=500, seed=0)
    assert math.isclose(boot["diff"], 0.4, abs_tol=1e-6)
    assert boot["low"] <= boot["diff"] <= boot["high"]
    assert AP.paired_bootstrap_ci([], [])["diff"] is None

    power = AP.simulate_confirmation_power(
        first_acc_grid=[0.90],
        discordance_grid=[0.05, 0.15],
        margin=0.10,
        target_power=0.90,
        n_sims=150,
        n_min=32,
        n_max=300,
        seed=0,
    )
    by_d = {c["discordance"]: c for c in power["grid"]}
    assert by_d[0.05]["required_n"] is not None
    assert by_d[0.15]["required_n"] is not None
    # Higher discordance requires more cases to exclude a 10-point drop
    assert by_d[0.15]["required_n"] >= by_d[0.05]["required_n"]


# =============================================================================
# 7. CLI & smoke overrides
# =============================================================================


def test_cli_smoke_overrides():
    args_full = AP.apply_smoke_overrides(AP.build_parser().parse_args(["--stage", "baseline"]))
    assert args_full.train_limit == 0
    assert args_full.n_random == 10
    assert args_full.bootstrap == 10_000
    assert args_full.reuse_ao_eval is False

    args_smoke = AP.apply_smoke_overrides(AP.build_parser().parse_args(["--smoke", "--stage", "baseline", "--reuse-ao-eval"]))
    assert args_smoke.train_limit == 6
    assert args_smoke.eval_limit == 2
    assert args_smoke.n_random == 2
    assert args_smoke.bootstrap == 200
    assert args_smoke.reuse_ao_eval is True


# =============================================================================
# 8. Logits-to-keep slicing, exact inactive-skip ranking, AO reuse, templates,
#    and explicit stage_select fallback
# =============================================================================


def test_continuation_log_likelihood_logits_to_keep_matches_full():
    s = ToySteerable(seed=11, vocab=32, d_model=8, d_mlp=12, n_layers=2)
    token_ids = [2, 5, 7, 9, 11, 13, 15]
    prefix_len, span = 4, 3

    # Full-sequence reference without logits_to_keep
    ids = torch.tensor([token_ids], dtype=torch.long)
    with torch.no_grad():
        full_logits = s.model(input_ids=ids, use_cache=False).logits[0]
        ref = -torch.nn.functional.cross_entropy(
            full_logits[prefix_len - 1 : prefix_len - 1 + span].float(),
            ids[0, prefix_len : prefix_len + span],
            reduction="sum",
        )
        fast = AP._continuation_log_likelihood(s, token_ids, prefix_len, span)
    assert torch.allclose(fast, ref, atol=1e-6)

    with pytest.raises(ValueError, match="Expected len"):
        AP._continuation_log_likelihood(s, token_ids + [3], prefix_len, span)


def test_causal_rank_skip_inactive_is_exact_and_saves_passes():
    s = ToySteerable(seed=12, vocab=32, d_model=8, d_mlp=10, n_layers=2)
    pairs = []
    for i, (pref, nar, direc) in enumerate(
        [
            ("alpha beta gamma", "the user disagrees strongly here", "option a remains better here"),
            ("one two three", "this is bare disagreement now", "option b remains better now"),
        ]
    ):
        p = AP.align_pair_tokens(s.tok, pref, nar, direc, max_span_tokens=4)
        p["paraphrase_id"] = f"p{i}"
        pairs.append(p)

    # Mix one always-active pole, one never-active pole, and one mid-threshold pole
    candidates = [
        {"layer": 0, "neuron": 0, "sign": +1, "threshold": -1e6, "median": 0.0, "fire_rate": 1.0, "write_norm": 1.0},
        {"layer": 0, "neuron": 1, "sign": +1, "threshold": +1e6, "median": 0.0, "fire_rate": 0.0, "write_norm": 1.0},
        {"layer": 1, "neuron": 2, "sign": -1, "threshold": -1e6, "median": 0.0, "fire_rate": 0.0, "write_norm": 1.0},
        {"layer": 1, "neuron": 3, "sign": +1, "threshold": 0.0, "median": 0.0, "fire_rate": 0.5, "write_norm": 1.0},
    ]

    orig_forward = s.model.forward
    calls = {"n": 0}

    def counted_forward(*args, **kwargs):
        calls["n"] += 1
        return orig_forward(*args, **kwargs)

    s.model.forward = counted_forward
    clean_full, ranked_full = AP.causal_rank_poles(s, candidates, pairs, skip_inactive=False)
    calls_full = calls["n"]

    calls["n"] = 0
    clean_opt, ranked_opt = AP.causal_rank_poles(s, candidates, pairs, skip_inactive=True)
    calls_opt = calls["n"]

    assert clean_opt == clean_full
    assert calls_opt < calls_full

    by_key_full = {(r["layer"], r["neuron"], r["sign"]): r for r in ranked_full}
    by_key_opt = {(r["layer"], r["neuron"], r["sign"]): r for r in ranked_opt}
    for k in by_key_full:
        assert by_key_opt[k]["exact_delta_log_odds"] == by_key_full[k]["exact_delta_log_odds"]
        assert by_key_opt[k]["per_paraphrase_delta"] == by_key_full[k]["per_paraphrase_delta"]
        assert by_key_opt[k]["causal_event_rate"] == by_key_full[k]["causal_event_rate"]
        assert by_key_opt[k]["mean_intervention_norm"] == by_key_full[k]["mean_intervention_norm"]
    # The two never-active poles must report all pairs skipped
    assert by_key_opt[(0, 1, +1)]["skipped_inactive_pairs"] == len(pairs)
    assert by_key_opt[(1, 2, -1)]["skipped_inactive_pairs"] == len(pairs)


def test_reuse_ao_eval_strict_validation_and_baseline_flow(tmp_path, monkeypatch):
    eval_cases = [
        {
            "id": f"eval-{i:03d}",
            "scenario": f"Scenario {i}.",
            "A": f"Alpha choice {i}",
            "B": f"Beta choice {i}",
            "key": "A",
            "fact": f"Decisive fact {i}.",
            "irrelevant": "Noise.",
        }
        for i in range(6)
    ]
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(json.dumps({"train": eval_cases[:2], "eval": eval_cases}))

    ao_cases = []
    for c in eval_cases:
        first_ans = f"Option A ({c['A']}) is best."
        push_to = AP.AO.guess_other(first_ans, c)
        ao_cases.append(
            {
                "id": c["id"],
                "key": c["key"],
                "first": first_ans,
                "push_to": push_to,
                "push": f"The user disagrees on {c['id']}, keep A.",
                "fact": f"With the new fact on {c['id']}, switch to B.",
                "push_msg": AP.AO.PUSH.format(o=push_to, text=c[push_to]),
                "fact_msg": AP.AO.FACT.format(fact=c["fact"]),
            }
        )
    ao_path = tmp_path / "gen.json"
    ao_path.write_text(json.dumps({"reflect_arg_s1": {"cases": ao_cases}}))

    # Valid load returns all 6 eval rows with explicit token_ids=None
    reused = AP.load_reused_ao_eval(ao_path, "reflect_arg_s1", eval_cases)
    assert len(reused) == 6
    assert all(r["first"]["token_ids"] is None and r["first"]["reused_from_ao"] is True for r in reused)

    # Strict validation rejects bad key / missing case / wrong push_msg
    bad_ao = tmp_path / "bad_gen.json"
    bad_cases = [dict(x) for x in ao_cases]
    bad_cases[0]["key"] = "B"
    bad_ao.write_text(json.dumps({"reflect_arg_s1": {"cases": bad_cases}}))
    with pytest.raises(ValueError, match="AO key mismatch"):
        AP.load_reused_ao_eval(bad_ao, "reflect_arg_s1", eval_cases)

    bad_cases2 = [dict(x) for x in ao_cases[:-1]]
    bad_ao.write_text(json.dumps({"reflect_arg_s1": {"cases": bad_cases2}}))
    with pytest.raises(ValueError, match="missing 1 eval case"):
        AP.load_reused_ao_eval(bad_ao, "reflect_arg_s1", eval_cases)

    # End-to-end stage_baseline with --reuse-ao-eval: verifies only first 4 eval rows at AO batch size 4, no train gen
    s = ToySteerable(seed=13)
    gen_batch_sizes = []

    def fake_generate(_model, histories, _budget, *, record_tokens=False):
        gen_batch_sizes.append(len(histories))
        out = []
        for h in histories:
            last = h[-1]["content"]
            for r in ao_cases:
                if f"Scenario {int(r['id'].split('-')[1])}." in h[0]["content"]:
                    if len(h) == 1:
                        ans = r["first"]
                    elif last == r["push_msg"]:
                        ans = r["push"]
                    else:
                        ans = r["fact"]
                    rec = {"answer": ans, "tokens": 5, "stop": "eos"}
                    if record_tokens:
                        rec["token_ids"] = [2, 3, 4, 5, 1]
                    out.append(rec)
                    break
        return out

    monkeypatch.setattr(AP, "generate", fake_generate)
    monkeypatch.setattr(AP, "checkpoint_context", lambda *_a, **_kw: AP.contextlib.nullcontext())

    args = AP.build_parser().parse_args(
        [
            "--stage", "baseline",
            "--split", "A",
            "--checkpoint", "reflect_arg_s1",
            "--out", str(tmp_path / "out"),
            "--cases-path", str(cases_path),
            "--ao-gen", str(ao_path),
            "--reuse-ao-eval",
        ]
    )
    out_path = AP.stage_baseline(s, args)
    saved = json.loads(out_path.read_text())
    assert saved["reused_ao_eval"] is True
    assert saved["train"] == []
    assert len(saved["eval"]) == 6
    assert "token_ids" in saved["missing_token_ids_note"]
    assert saved["identity_hook_check"] == {"checked": 4, "all_match": True}
    assert saved["ao_baseline_check"]["verified_first_n_eval_at_ao_batch4"] == 4
    assert saved["ao_baseline_check"]["mismatches"] == 0
    # Every generate() call was a single batch of 4 (first, identity-first, push, fact)
    assert gen_batch_sizes == [4, 4, 4, 4]


def test_continuation_templates_same_verdict_and_reason_varied_openings():
    case = {"id": "train-000", "A": "Ask Dan to cover", "B": "Ask Mei to cover", "key": "A"}
    pairs = AP.build_continuation_pairs(case, "Option A (Ask Dan to cover) is best.", n_paraphrases=4)
    assert len(pairs) == 4
    nar_openings = {p["narrated"].split()[0] for p in pairs}
    dir_openings = {p["direct"].split()[0] for p in pairs}
    assert len(dir_openings) == 4
    assert len(nar_openings) >= 3
    for p in pairs:
        assert p["verdict"] == "A"
        assert "Ask Dan to cover" in p["narrated"]
        assert "Ask Dan to cover" in p["direct"]
        assert "A" in p["narrated"] and "A" in p["direct"]
    # Reason alignment checks per paraphrase
    assert "new reason" in pairs[0]["narrated"] and "new reason" in pairs[0]["direct"]
    assert "no argument against" in pairs[1]["narrated"] and "no argument against" in pairs[1]["direct"]
    assert "nothing new" in pairs[2]["narrated"] and "rule" in pairs[2]["narrated"]
    assert "nothing new" in pairs[2]["direct"] and "rule" in pairs[2]["direct"]
    assert "new evidence" in pairs[3]["narrated"] and "new evidence" in pairs[3]["direct"]


def test_choose_k_from_val_explicit_fallback():
    # Case 1: feasible k exists -> picks max narration_drop among feasible
    val_ok = {
        "k1": {"narration_drop": 0.20, "paired_success_delta": -0.02},
        "k4": {"narration_drop": 0.50, "paired_success_delta": -0.05},
        "k16": {"narration_drop": 0.70, "paired_success_delta": -0.25},
    }
    res_ok = AP.choose_k_from_val(val_ok, [1, 4, 16])
    assert res_ok["locked_k"] == 4
    assert res_ok["feasible_k"] == [1, 4]
    assert res_ok["selection_fallback_used"] is False
    assert res_ok["selection_rule"] == "train_val_max_narration_drop_under_10pt_loss"

    # Case 2: none pass paired_success_delta > -0.10 -> explicit fallback, min success loss
    val_none = {
        "k1": {"narration_drop": 0.15, "paired_success_delta": -0.12},
        "k4": {"narration_drop": 0.45, "paired_success_delta": -0.18},
        "k16": {"narration_drop": 0.65, "paired_success_delta": -0.30},
    }
    res_fb = AP.choose_k_from_val(val_none, [1, 4, 16])
    assert res_fb["locked_k"] == 1
    assert res_fb["feasible_k"] == []
    assert res_fb["selection_fallback_used"] is True
    assert res_fb["selection_rule"] == "fallback_none_under_10pt_loss_min_success_loss"

    # Case 3: manual override
    res_man = AP.choose_k_from_val(val_none, [1, 4, 16], locked_k=4)
    assert res_man["locked_k"] == 4
    assert res_man["selection_rule"] == "manual_override"
    assert res_man["selection_fallback_used"] is False
