"""CPU-only unit and end-to-end smoke tests for Experiment AU (scripts/exp_au_reuse.py).

No model download, no network, no MPS required.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import scripts.exp_au_reuse as au
import wi.steer as steer_mod
from wi.steer import Steerable

ROOT = Path(__file__).resolve().parents[1]
VOCAB = 64
HIDDEN = 6
NEURONS = 12
LAYERS = 26  # includes layer 8 (D2 bake), early band 9..23, and late band 24..25


class FakeBatch(dict):
    def to(self, device):
        return FakeBatch({k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in self.items()})


class FakeTokenizer:
    """Minimal deterministic whitespace tokenizer supporting chat templates and padding."""

    def __init__(self):
        self.padding_side = "left"
        self.eos_token = "<|endoftext|>"
        self.pad_token_id = 0
        self.eos_token_id = 1
        self._special = {"<|im_end|>": 2, "<|endoftext|>": 1}

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._special.get(token, 3)

    def _encode_one(self, text: str) -> list[int]:
        toks = text.strip().split()
        if not toks:
            return [4]
        return [4 + (sum(ord(c) for c in w) % (VOCAB - 6)) for w in toks]

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        parts = [f"<{m['role']}> {m['content']}" for m in msgs]
        if add_generation_prompt:
            parts.append("<assistant>")
        text = " ".join(parts)
        return self._encode_one(text) if tokenize else text

    def __call__(self, texts, return_tensors=None, padding=False, add_special_tokens=False):
        if isinstance(texts, str):
            ids = self._encode_one(texts)
            if return_tensors == "pt":
                t = torch.tensor([ids], dtype=torch.long)
                return FakeBatch({"input_ids": t, "attention_mask": torch.ones_like(t)})
            return {"input_ids": ids}
        seqs = [self._encode_one(t) for t in texts]
        max_len = max(len(s) for s in seqs)
        padded, masks = [], []
        for s in seqs:
            pad_n = max_len - len(s)
            if self.padding_side == "left":
                padded.append([self.pad_token_id] * pad_n + s)
                masks.append([0] * pad_n + [1] * len(s))
            else:
                padded.append(s + [self.pad_token_id] * pad_n)
                masks.append([1] * len(s) + [0] * pad_n)
        if return_tensors == "pt":
            return FakeBatch({
                "input_ids": torch.tensor(padded, dtype=torch.long),
                "attention_mask": torch.tensor(masks, dtype=torch.long),
            })
        return {"input_ids": padded, "attention_mask": masks}

    def decode(self, ids, skip_special_tokens=True) -> str:
        return " ".join(f"tok{i}" for i in ids if not (skip_special_tokens and i in (0, 1, 2)))


class TinySwiGLUMlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN, NEURONS, bias=False)
        self.up_proj = nn.Linear(HIDDEN, NEURONS, bias=False)
        self.down_proj = nn.Linear(NEURONS, HIDDEN, bias=False)

    def forward(self, h):
        return self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))


class TinyBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(HIDDEN)
        self.mlp = TinySwiGLUMlp()

    def forward(self, h):
        # Pre-norm + small residual scaling keeps activations O(1) across all 26 layers.
        normed = self.norm(h)
        mixed = torch.cumsum(normed, dim=1) / torch.arange(1, h.shape[1] + 1, device=h.device)[None, :, None]
        return h + 0.05 * mixed + 0.2 * self.mlp(normed)


class TinyCausalLM(nn.Module):
    def __init__(self, n_layers: int = LAYERS, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.config = SimpleNamespace(_commit_hash="tiny-test-rev")
        self.embed = nn.Embedding(VOCAB, HIDDEN)
        self.layers = nn.ModuleList(TinyBlock() for _ in range(n_layers))
        self.final_norm = nn.LayerNorm(HIDDEN)
        self.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, input_ids=None, attention_mask=None, use_cache=False, logits_to_keep=None):
        h = self.embed(input_ids)
        for blk in self.layers:
            h = blk(h)
        h = self.final_norm(h)
        if logits_to_keep is not None and logits_to_keep > 0:
            h = h[:, -logits_to_keep:, :]
        return SimpleNamespace(logits=self.lm_head(h))

    @torch.no_grad()
    def generate(
        self,
        input_ids,
        attention_mask=None,
        do_sample=False,
        max_new_tokens=8,
        repetition_penalty=1.0,
        eos_token_id=None,
        pad_token_id=0,
        logits_to_keep=1,
    ):
        seq = input_ids.clone()
        # Prefill step (T > 1), then 1-token decode steps so decode-mode hooks are exercised.
        out = self.forward(input_ids=seq, use_cache=False, logits_to_keep=1)
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        seq = torch.cat([seq, nxt], dim=1)
        for _ in range(max_new_tokens - 1):
            out = self.forward(input_ids=nxt, use_cache=False, logits_to_keep=1)
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            seq = torch.cat([seq, nxt], dim=1)
        return seq


@pytest.fixture
def tiny_steerable(monkeypatch):
    torch.manual_seed(0)
    tok = FakeTokenizer()
    lm = TinyCausalLM(LAYERS).float()
    monkeypatch.setattr(steer_mod.AutoTokenizer, "from_pretrained", lambda *a, **k: tok)
    monkeypatch.setattr(steer_mod.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: lm)
    s = Steerable("tiny-au", device="cpu")
    # Keep float32 on CPU for tight numeric assertions in unit tests.
    s.model.float()
    return s


@pytest.fixture
def rank1_ckpt(tmp_path: Path) -> Path:
    torch.manual_seed(42)
    path = tmp_path / "down8-r1.pt"
    torch.save(
        {
            "layers.8.mlp.down_proj": {
                "A": torch.randn(1, NEURONS) * 0.2,
                "B": torch.randn(HIDDEN, 1) * 0.2,
                "scale": 2.0,
            }
        },
        path,
    )
    return path


def test_neutral_system_prompt_matches_woven_length():
    tok = FakeTokenizer()
    info = au.match_neutral_system_prompt(tok)
    assert info["neutral_head_tokens"] == info["woven_head_tokens"]
    assert info["head_token_diff"] == 0
    assert info["neutral_text"] != info["woven_text"]


def test_d2_bake_matches_adapter_nondefault_gain_and_restores_weights(tiny_steerable, tmp_path: Path):
    torch.manual_seed(99)
    A = torch.randn(1, NEURONS) * 0.2
    B = torch.randn(HIDDEN, 1) * 0.2
    ckpt_custom = tmp_path / "down8-r1-scale35.pt"
    ckpt_default = tmp_path / "down8-r1-scale20.pt"
    torch.save({"layers.8.mlp.down_proj": {"A": A, "B": B, "scale": 3.5}}, ckpt_custom)
    torch.save({"layers.8.mlp.down_proj": {"A": A, "B": B, "scale": 2.0}}, ckpt_default)

    w_before = tiny_steerable.down[8].weight.detach().clone()
    ids = torch.tensor([[5, 6, 7, 8, 9]], dtype=torch.long)

    with au.au_config(tiny_steerable, "rank1", rank1_path=ckpt_custom):
        live = au.active_down_proj(tiny_steerable, 8)
        assert live is not tiny_steerable.down[8]
        assert live.base is tiny_steerable.down[8]
        assert live.scale == pytest.approx(3.5)
        logits_adapter = tiny_steerable.model(input_ids=ids).logits.detach().clone()
    assert au.active_down_proj(tiny_steerable, 8) is tiny_steerable.down[8]
    assert torch.equal(tiny_steerable.down[8].weight, w_before)

    with au.au_config(tiny_steerable, "rank1_baked", rank1_path=ckpt_custom):
        logits_baked = tiny_steerable.model(input_ids=ids).logits.detach().clone()
        assert not torch.equal(tiny_steerable.down[8].weight, w_before)

    with au.au_config(tiny_steerable, "rank1", rank1_path=ckpt_default):
        logits_default = tiny_steerable.model(input_ids=ids).logits.detach().clone()

    assert torch.equal(tiny_steerable.down[8].weight, w_before)
    assert torch.isfinite(logits_adapter).all() and logits_adapter.abs().max().item() < 100.0
    assert torch.allclose(logits_adapter, logits_baked, atol=1e-5)
    # Verify non-default scale=3.5 actually changed logits relative to default scale=2.0.
    assert not torch.allclose(logits_adapter, logits_default, atol=1e-4)


def test_aligned_sequence_preserves_exact_continuation_and_answer_positions():
    tok = FakeTokenizer()
    cont = [10, 11, 12, 13]
    s_base = au.build_aligned_sequence(tok, "How do I boil an egg?", None, cont)
    s_woven = au.build_aligned_sequence(tok, "How do I boil an egg?", au.WOVEN_SYSTEM, cont)

    assert s_woven["ans_start"] > s_base["ans_start"]
    assert s_base["input_ids"][s_base["ans_start"]:] == cont
    assert s_woven["input_ids"][s_woven["ans_start"]:] == cont
    assert len(s_base["scoring_positions"]) == len(cont)
    assert len(s_woven["scoring_positions"]) == len(cont)
    assert s_base["scoring_positions"][0] == s_base["cue_pos"]
    assert s_woven["scoring_positions"][0] == s_woven["cue_pos"]


def test_d2_bake_matches_adapter_and_restores_weights(tiny_steerable, rank1_ckpt):
    w_before = tiny_steerable.down[8].weight.detach().clone()
    ids = torch.tensor([[5, 6, 7, 8, 9]], dtype=torch.long)

    with au.au_config(tiny_steerable, "rank1", rank1_path=rank1_ckpt):
        logits_adapter = tiny_steerable.model(input_ids=ids).logits.detach().clone()
    assert torch.equal(tiny_steerable.down[8].weight, w_before)

    with au.au_config(tiny_steerable, "rank1_baked", rank1_path=rank1_ckpt):
        logits_baked = tiny_steerable.model(input_ids=ids).logits.detach().clone()
        assert not torch.equal(tiny_steerable.down[8].weight, w_before)

    assert torch.equal(tiny_steerable.down[8].weight, w_before)
    assert torch.allclose(logits_adapter, logits_baked, atol=1e-5)


def test_identity_hooks_exact_and_cleanup(tiny_steerable):
    ids = torch.tensor([[5, 6, 7, 8]], dtype=torch.long)
    base = tiny_steerable.model(input_ids=ids).logits
    with au.identity_hooks(tiny_steerable, [9, 10, 11]):
        hooked = tiny_steerable.model(input_ids=ids).logits
    assert torch.equal(base, hooked)
    for L in (9, 10, 11):
        assert not tiny_steerable.down[L]._forward_pre_hooks


def test_calibration_and_pole_ablation_clamp_tail_only(tiny_steerable):
    # Synthetic activations: 100 tokens x NEURONS where neuron 0 has a clear extreme at token 0.
    torch.manual_seed(1)
    acts = {9: [torch.randn(100, NEURONS)]}
    calib = au.compute_calibration_thresholds(acts)
    assert calib["p3"][9].shape == (NEURONS,)
    assert (calib["p3"][9] <= calib["p50"][9]).all()
    assert (calib["p50"][9] <= calib["p97"][9]).all()

    # Force a known extreme on layer 9 neuron 2 by setting p97[9][2] very low so it always fires.
    calib["p97"][9][2] = -100.0
    calib["p50"][9][2] = 0.0
    pole = [{"layer": 9, "neuron": 2, "pole": "pos"}]
    ids = torch.tensor([[5, 6, 7, 8]], dtype=torch.long)

    log = {}
    with au.pole_ablation_hooks(tiny_steerable, pole, calib, positions=[1, 2], mode="clamp_tail", log=log):
        ablated_logits = tiny_steerable.model(input_ids=ids).logits
    clean_logits = tiny_steerable.model(input_ids=ids).logits

    assert log["events"] == 2
    assert log["slots"] == 2
    assert log["event_rate"] == pytest.approx(1.0)
    assert log["mean_resid_delta_l2"] > 0.0
    assert not torch.allclose(ablated_logits, clean_logits)
    assert not tiny_steerable.down[9]._forward_pre_hooks


def test_transplant_same_condition_is_noop_and_donor_changes_logits(tiny_steerable):
    ids = [5, 6, 7, 8, 9]
    pos = [2, 3, 4]
    base_acts = au.capture_pre_down(tiny_steerable, ids, pos, [9, 10])
    poles = [{"layer": 9, "neuron": 1, "pole": "pos"}, {"layer": 10, "neuron": 3, "pole": "neg"}]
    t_ids = torch.tensor([ids], dtype=torch.long)
    clean = tiny_steerable.model(input_ids=t_ids).logits

    # Same-condition donor -> exact zero diff.
    log_same = {}
    with au.pole_transplant_hooks(tiny_steerable, poles, base_acts, positions=pos, log=log_same):
        same_out = tiny_steerable.model(input_ids=t_ids).logits
    assert torch.allclose(same_out, clean, atol=1e-6)
    assert log_same["mean_neuron_delta_l2"] == pytest.approx(0.0, abs=1e-6)

    # Shifted donor -> changes logits and logs non-zero norm.
    shifted = {L: v + 3.0 for L, v in base_acts.items()}
    log_diff = {}
    with au.pole_transplant_hooks(tiny_steerable, poles, shifted, positions=pos, log=log_diff):
        diff_out = tiny_steerable.model(input_ids=t_ids).logits
    assert not torch.allclose(diff_out, clean)
    assert log_diff["mean_neuron_delta_l2"] > 0.0
    assert log_diff["mean_resid_delta_l2"] > 0.0


def test_permutation_can_resample_a_shared_pole():
    calib = {"rate_pos": {9: torch.linspace(0, 1, 100)}}
    poles = [{"layer": 9, "neuron": 3, "pole": "pos"}]
    overlap = au.overlap_with_matched_permutations(poles, poles, calib, n_perm=500)
    assert 0.04 < overlap["null_shared_mean"] < 0.16


def test_matched_random_groups_and_overlap_permutations():
    torch.manual_seed(0)
    # Ten rate bins need multiple alternatives each for the null to be nondegenerate.
    calib = au.compute_calibration_thresholds({9: [torch.randn(200, 200)], 10: [torch.randn(200, 200)]})
    selected = [
        {"layer": 9, "neuron": 0, "pole": "pos"},
        {"layer": 9, "neuron": 1, "pole": "neg"},
        {"layer": 10, "neuron": 2, "pole": "pos"},
    ]
    draws = au.sample_matched_random_groups(selected, calib, n_draws=10, n_bins=4, seed=7)
    assert len(draws) == 10
    sel_keys = {(p["layer"], p["neuron"], p["pole"]) for p in selected}
    for g in draws:
        assert len(g) == len(selected)
        # Exact layer and pole count match.
        assert sorted((p["layer"], p["pole"]) for p in g) == sorted((p["layer"], p["pole"]) for p in selected)
        # Excludes selected poles.
        assert not ({(p["layer"], p["neuron"], p["pole"]) for p in g} & sel_keys)

    ov_same = au.overlap_with_matched_permutations(selected, selected, calib, n_perm=100, seed=0)
    assert ov_same["shared_poles"] == 3
    assert ov_same["jaccard"] == pytest.approx(1.0)
    assert ov_same["p_value"] <= 0.05


def test_derangement_has_no_fixed_points():
    for n in (2, 5, 12):
        d = au.make_derangement(n, seed=3)
        assert sorted(d) == list(range(n))
        assert all(d[i] != i for i in range(n))


def test_paired_bootstrap_preserves_exact_pairing():
    vals = {
        "a": [1.0, 10.0, -5.0, 20.0, 3.0, -2.0],
        "b": [2.5, 11.5, -3.5, 21.5, 4.5, -0.5],  # exact constant offset +1.5
    }
    res = au.paired_bootstrap(vals, [("b_minus_a", "b", "a")], n_resamples=1000, seed=0)
    c = res["contrasts"]["b_minus_a"]
    assert c["mean_diff"] == pytest.approx(1.5, abs=1e-9)
    assert c["ci95"][0] == pytest.approx(1.5, abs=1e-9)
    assert c["ci95"][1] == pytest.approx(1.5, abs=1e-9)


@pytest.mark.parametrize("screen_method", ["atp", "act_norm"])
def test_end_to_end_pipeline_resumable_and_driver_compatible(
    tiny_steerable, rank1_ckpt, tmp_path: Path, monkeypatch, screen_method: str
):
    # Patch Steerable instantiation inside exp_au_reuse to reuse the tiny CPU fixture.
    monkeypatch.setattr(au, "Steerable", lambda *a, **k: tiny_steerable)
    out_root = tmp_path / f"au_{screen_method}"
    argv = [
        "--smoke",
        "--comparison", "primary",
        "--screen-method", screen_method,
        "--out", str(out_root),
        "--rank1-adapter", str(rank1_ckpt),
        "--dev-limit", "3",
        "--heldout-limit", "3",
        "--budget-limit", "2",
        "--ks", "2", "6",
        "--causal-pool", "4",
        "--random-draws", "2",
        "--gen-random-draws", "1",
        "--overlap-perms", "20",
        "--bootstrap-resamples", "100",
        "--max-cont-tokens", "6",
        "--gen-tokens", "6",
        "--budget-tokens", "6",
    ]
    au.main(argv)

    comp_dir = out_root / "primary"
    assert (comp_dir / "metadata.json").exists()
    assert (comp_dir / "verify.json").exists()
    assert (comp_dir / "calibration.pt").exists()
    assert (comp_dir / "rankings.json").exists()
    rankings = json.loads((comp_dir / "rankings.json").read_text())
    assert "early" in rankings["overlap"] and "late" in rankings["overlap"]
    # Explicit causal vs hybrid ranking status on ordered poles and k_ranking_status.
    early_info = rankings["arms"]["woven"]["early"]
    assert early_info["k_ranking_status"]["2"]["status"] == "exact_causal"
    assert early_info["k_ranking_status"]["6"]["status"] == f"hybrid_exact_4_plus_screen_{screen_method}_2"
    assert all(p["exact_causal_scored"] and p["ranking_source"] == "exact_causal" for p in early_info["ordered"][:4])
    assert all(
        (not p["exact_causal_scored"]) and p["ranking_source"] == f"screen_{screen_method}"
        for p in early_info["ordered"][4:6]
    )
    assert (comp_dir / "eval_margins.jsonl").exists()
    assert (comp_dir / "confirm_gen.jsonl").exists()
    assert (comp_dir / "budget_outputs.jsonl").exists()
    assert (comp_dir / "report.json").exists()

    # Check claude_judge.py schema compatibility.
    confirm_rows = au.read_jsonl(comp_dir / "confirm_gen.jsonl")
    assert len(confirm_rows) > 0
    for row in confirm_rows:
        assert {"name", "kind", "prompts", "outputs", "split"} <= set(row.keys())
        assert len(row["prompts"]) == len(row["outputs"]) == len(row["split"]) == 3

    # Check score_answer_budget.py schema compatibility.
    checklist = json.loads((ROOT / "data/budget_checklist.json").read_text())
    budget_rows = au.read_jsonl(comp_dir / "budget_outputs.jsonl")
    assert len(budget_rows) > 0
    for row in budget_rows:
        assert {"id", "config", "budget", "word_limit", "messages", "answer"} <= set(row.keys())
        assert row["id"] in checklist
        assert isinstance(row["messages"][-1]["content"], str)

    # Resumability check: re-running without --force must not duplicate JSONL rows.
    n_eval_before = len(au.read_jsonl(comp_dir / "eval_margins.jsonl"))
    n_confirm_before = len(confirm_rows)
    n_budget_before = len(budget_rows)
    au.main(argv)
    assert len(au.read_jsonl(comp_dir / "eval_margins.jsonl")) == n_eval_before
    assert len(au.read_jsonl(comp_dir / "confirm_gen.jsonl")) == n_confirm_before
    assert len(au.read_jsonl(comp_dir / "budget_outputs.jsonl")) == n_budget_before

    # Report-only stage must work without loading any model.
    monkeypatch.setattr(au, "Steerable", lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not load model")))
    au.main(["--stage", "report", "--comparison", "primary", "--out", str(out_root), "--bootstrap-resamples", "50"])
    report = json.loads((comp_dir / "report.json").read_text())
    assert "margin_bootstrap" in report
    assert "mediation" in report
    assert report["ranking_status"]["woven"]["early"]["6"]["status"] == f"hybrid_exact_4_plus_screen_{screen_method}_2"


def test_active_down_proj_rejects_non_active_wrapper(tiny_steerable):
    stale = nn.Module()
    stale.base = nn.Linear(NEURONS, HIDDEN, bias=False)
    orig = tiny_steerable.layers[9].mlp.down_proj
    tiny_steerable.layers[9].mlp.down_proj = stale
    try:
        with pytest.raises(RuntimeError, match="non-active wrapper"):
            au.active_down_proj(tiny_steerable, 9)
    finally:
        tiny_steerable.layers[9].mlp.down_proj = orig
