"""Unit tests for Experiment AT (scripts/exp_at_sparse.py) and data/at_prose.json.

All tests run on CPU with tiny synthetic modules — no model downloads or MPS required.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import scripts.exp_at_sparse as AT
from scripts.exp_distill import LoRALinear


# =============================================================================
# Synthetic causal LM + tokenizer fixtures for CPU testing
# =============================================================================

class DummyTokenizer:
    """Minimal whitespace/character-level tokenizer supporting chat template and padding."""

    def __init__(self):
        self.vocab = {
            "<pad>": 0,
            "<eos>": 1,
            "<|im_end|>": 2,
            "<|endoftext|>": 3,
            " A": 4,
            " B": 5,
            "A": 6,
            "B": 7,
            "Ġ**": 8,
            " **": 8,
        }
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.unk_token_id = 9
        self.padding_side = "right"
        self._next_id = 10

    def _id_for(self, tok: str) -> int:
        if tok not in self.vocab:
            self.vocab[tok] = self._next_id
            self._next_id += 1
        return self.vocab[tok]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        if text in self.vocab:
            return [self.vocab[text]]
        parts = re.findall(r"\s+\S+|\S+", text)
        return [self._id_for(p) % 64 for p in parts] or [self.eos_token_id]

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.vocab.get(tok, self.unk_token_id)

    def apply_chat_template(self, history, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        chunks = [f"{m['role']}: {m['content']}" for m in history]
        if add_generation_prompt:
            chunks.append("assistant:")
        return "\n".join(chunks)

    def __call__(self, texts, return_tensors="pt", padding=True):
        if isinstance(texts, str):
            texts = [texts]
        seqs = [self.encode(t) for t in texts]
        max_len = max(len(s) for s in seqs)
        ids, masks = [], []
        for s in seqs:
            pad_n = max_len - len(s)
            if self.padding_side == "right":
                ids.append(s + [self.pad_token_id] * pad_n)
                masks.append([1] * len(s) + [0] * pad_n)
            else:
                ids.append([self.pad_token_id] * pad_n + s)
                masks.append([0] * pad_n + [1] * len(s))
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(f"t{i}" for i in ids if not (skip_special_tokens and i in (0, 1, 2, 3)))


class DummyMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.up_proj = nn.Linear(d_model, d_mlp, bias=False)
        self.down_proj = nn.Linear(d_mlp, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DummyLayer(nn.Module):
    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.mlp = DummyMLP(d_model, d_mlp)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # Simple causal residual update: purely position-wise + causal prefix mean
        csum = torch.cumsum(h, dim=1)
        denom = torch.arange(1, h.shape[1] + 1, device=h.device, dtype=h.dtype).view(1, -1, 1)
        attn_like = csum / denom
        return h + 0.1 * attn_like + self.mlp(h)


class DummyBackbone(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, d_mlp: int, n_layers: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([DummyLayer(d_model, d_mlp) for _ in range(n_layers)])

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache=False):
        h = self.embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return SimpleNamespace(last_hidden_state=h)


class DummyCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 64, d_model: int = 16, d_mlp: int = 32, n_layers: int = 3):
        super().__init__()
        self.model = DummyBackbone(vocab_size, d_model, d_mlp, n_layers)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.config = SimpleNamespace(_name_or_path="dummy/qwen-tiny", _commit_hash="deadbeef")

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache=False):
        h = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=use_cache).last_hidden_state
        return SimpleNamespace(logits=self.lm_head(h))


def make_dummy_steerable(n_layers: int = 3, d_model: int = 16, d_mlp: int = 32):
    torch.manual_seed(0)
    hf = DummyCausalLM(vocab_size=64, d_model=d_model, d_mlp=d_mlp, n_layers=n_layers).eval()
    return SimpleNamespace(
        model=hf,
        tok=DummyTokenizer(),
        device="cpu",
        layers={i: hf.model.layers[i] for i in range(n_layers)},
        down={i: hf.model.layers[i].mlp.down_proj for i in range(n_layers)},
        n_layers=n_layers,
        n_neurons=d_mlp,
    )


# =============================================================================
# 1. Fixed ordinary prose corpus tests (data/at_prose.json)
# =============================================================================

def test_at_prose_corpus_disjoint_and_valid():
    data = AT.load_prose()
    cal = data["calibration"]
    ev = data["eval"]
    assert len(cal) >= 20 and len(ev) >= 20

    cal_ids = {p["id"] for p in cal}
    ev_ids = {p["id"] for p in ev}
    assert len(cal_ids) == len(cal)
    assert len(ev_ids) == len(ev)
    assert cal_ids.isdisjoint(ev_ids)

    cal_topics = {p["topic"] for p in cal}
    ev_topics = {p["topic"] for p in ev}
    assert cal_topics.isdisjoint(ev_topics)

    cal_texts = {p["text"].strip() for p in cal}
    ev_texts = {p["text"].strip() for p in ev}
    assert cal_texts.isdisjoint(ev_texts)

    # Check no shared sentences between calibration and eval
    split_re = re.compile(r"(?<=[.?!])\s+")
    cal_sents = {s.strip().lower() for p in cal for s in split_re.split(p["text"].strip()) if s.strip()}
    ev_sents = {s.strip().lower() for p in ev for s in split_re.split(p["text"].strip()) if s.strip()}
    assert cal_sents.isdisjoint(ev_sents)

    # Check reasonable ordinary prose length (>= 60 words per passage)
    for p in cal + ev:
        assert len(p["text"].split()) >= 60, f"Passage too short: {p['id']}"


# =============================================================================
# 2. Masking rules & norm-preserving arm tests
# =============================================================================

def test_topk_mask_respects_col_norm_and_exact_k():
    x = torch.tensor([[[10.0, 2.0, -3.0, 0.5]]])  # shape (1, 1, 4)
    # Neuron 0 has huge activation but tiny col_norm; neurons 1 and 2 should win top-2
    col_norm = torch.tensor([0.01, 5.0, 4.0, 1.0])
    spec = AT.LayerSparseSpec(layer=0, rule="topk", retention=0.5, col_norm=col_norm)
    x_masked, mask = AT.apply_mask(x, spec)
    assert mask is not None
    assert mask.sum().item() == 2
    assert mask[0, 0, 1].item() is True
    assert mask[0, 0, 2].item() is True
    assert x_masked[0, 0, 0].item() == 0.0
    assert x_masked[0, 0, 1].item() == 2.0
    assert x_masked[0, 0, 2].item() == -3.0


def test_per_neuron_middle_band_removal_matches_retention():
    torch.manual_seed(7)
    acts = torch.randn(2000, 16)
    qs = AT.compute_sorted_quantiles(acts, [0.05, 0.95])
    low, high = qs[0], qs[1]
    spec = AT.LayerSparseSpec(layer=0, rule="per_neuron", retention=0.10, low=low, high=high)
    x_masked, mask = AT.apply_mask(acts.unsqueeze(0), spec)
    assert mask is not None
    realized = mask.float().mean().item()
    assert abs(realized - 0.10) < 0.01
    # Middle band strictly zeroed
    middle = (acts >= low) & (acts <= high)
    assert torch.all(x_masked[0][middle] == 0.0)


def test_random_mask_deterministic_and_varied_across_seeds():
    x = torch.ones(2, 64, 128)
    s0 = AT.LayerSparseSpec(layer=0, rule="random", retention=0.25, seed=0)
    s1 = AT.LayerSparseSpec(layer=0, rule="random", retention=0.25, seed=1)
    _, m0a = AT.apply_mask(x, s0, call_idx=1)
    _, m0b = AT.apply_mask(x, s0, call_idx=1)
    _, m1 = AT.apply_mask(x, s1, call_idx=1)
    assert torch.equal(m0a, m0b)
    assert not torch.equal(m0a, m1)
    assert abs(m0a.float().mean().item() - 0.25) < 0.03


def test_norm_preserving_rescales_nonzero_and_skips_zero_tokens():
    y_full = torch.tensor([[[3.0, 4.0], [1.0, 2.0]]])     # norms 5.0 and sqrt(5)
    y_masked = torch.tensor([[[0.3, 0.4], [0.0, 0.0]]])   # norms 0.5 and 0.0
    y_out, is_zero = AT.rescale_to_norm(y_masked, y_full, eps=1e-8)

    assert is_zero.shape == (1, 2)
    assert is_zero[0, 0].item() is False
    assert is_zero[0, 1].item() is True
    # First token rescaled to exact norm 5.0
    assert torch.allclose(y_out[0, 0].norm(), torch.tensor(5.0), atol=1e-5)
    assert torch.allclose(y_out[0, 0], torch.tensor([3.0, 4.0]), atol=1e-5)
    # Second token stays zero (not NaN/Inf!)
    assert torch.all(torch.isfinite(y_out))
    assert torch.all(y_out[0, 1] == 0.0)


# =============================================================================
# 3. SparseDownProj + LoRALinear + context restoration tests
# =============================================================================

def test_effective_down_col_norms_with_lora():
    base = nn.Linear(8, 4, bias=False)
    lora = LoRALinear(base, r=2)
    with torch.no_grad():
        lora.A.copy_(torch.randn_like(lora.A))
        lora.B.copy_(torch.randn_like(lora.B))
    expected = (base.weight.float() + lora.scale * (lora.B.float() @ lora.A.float())).norm(dim=0)
    got = AT.effective_down_col_norms(lora)
    assert torch.allclose(got, expected, atol=1e-5)


def test_sparse_mlp_context_identity_and_cleanup_on_error():
    s = make_dummy_steerable()
    ids = torch.tensor([[10, 11, 12, 13]])
    with torch.no_grad():
        ref = s.model(ids).logits

    specs = AT.build_layer_specs(s, "identity", 1.0, norm_preserve=False)
    stats = AT.SparseStats(s.n_layers, s.device)
    with AT.sparse_mlp_context(s, specs, stats):
        with torch.no_grad():
            out = s.model(ids).logits
    assert torch.equal(ref, out)
    assert stats.to_summary()["realized_retention"] == 1.0

    # Verify restoration even if an exception occurs inside the context
    orig_mods = {L: s.layers[L].mlp.down_proj for L in s.layers}
    with pytest.raises(RuntimeError):
        with AT.sparse_mlp_context(s, specs, stats):
            assert isinstance(s.layers[0].mlp.down_proj, AT.SparseDownProj)
            raise RuntimeError("boom")
    for L, mod in orig_mods.items():
        assert s.layers[L].mlp.down_proj is mod


# =============================================================================
# 4. Chunked prose loss & right-padded batched forced-choice parity tests
# =============================================================================

def test_chunked_prose_loss_matches_full_vocab_ce():
    s = make_dummy_steerable()
    passages = [
        {"id": "p1", "topic": "a", "text": "the quick brown fox jumps over the lazy dog"},
        {"id": "p2", "topic": "b", "text": "short text here"},
        {"id": "p3", "topic": "c", "text": "another ordinary sentence with several words inside it now"},
    ]
    res = AT.eval_prose_loss(s, passages, batch_size=2, chunk_size=3)

    # Compare against unbatched full-vocab F.cross_entropy
    tot_nll, tot_tok = 0.0, 0
    for p, got in zip(passages, res["passages"]):
        enc = s.tok(p["text"], return_tensors="pt")
        with torch.no_grad():
            logits = s.model(enc["input_ids"]).logits[0, :-1].float()
            tgt = enc["input_ids"][0, 1:]
            nll = F.cross_entropy(logits, tgt, reduction="sum").item()
        cnt = int(tgt.numel())
        tot_nll += nll
        tot_tok += cnt
        assert got["tokens"] == cnt
        assert abs(got["nll"] - nll / cnt) < 1e-5
    assert res["total_tokens"] == tot_tok
    assert abs(res["mean_nll"] - tot_nll / tot_tok) < 1e-5


def test_batched_forced_choice_matches_single_item():
    s = make_dummy_steerable()
    histories = [
        [{"role": "user", "content": "short question A or B"}],
        [{"role": "user", "content": "a much longer question with many more tokens to force right padding"}],
        [{"role": "user", "content": "medium length question here"}],
    ]
    single = AT.batched_forced_choice(s, histories, [2, 2, 2], batch_size=1)
    batched = AT.batched_forced_choice(s, histories, [2, 2, 2], batch_size=3)
    for a, b in zip(single, batched):
        assert a["prompt_tokens"] == b["prompt_tokens"]
        assert abs(a["letter_mass"] - b["letter_mass"]) < 1e-5
        for pa, pb in zip(a["probs"], b["probs"]):
            assert abs(pa - pb) < 1e-5


# =============================================================================
# 5. Bracket selection, bootstrap, checkpoints, AL split & judge compatibility
# =============================================================================

def test_select_bracket_retentions_and_floor_exclusion():
    # Normal decline at 0.25 (prose loss +0.15) -> should bracket [1.0, 0.50, 0.25]
    curve = [
        {"retention": 1.0, "prose_nll": 2.00, "al_acc": 0.80, "dec_both": 0.70, "dec_first": 0.90},
        {"retention": 0.75, "prose_nll": 2.02, "al_acc": 0.79, "dec_both": 0.68, "dec_first": 0.89},
        {"retention": 0.50, "prose_nll": 2.06, "al_acc": 0.76, "dec_both": 0.65, "dec_first": 0.88},
        {"retention": 0.25, "prose_nll": 2.15, "al_acc": 0.65, "dec_both": 0.50, "dec_first": 0.80},
        {"retention": 0.10, "prose_nll": 2.60, "al_acc": 0.52, "dec_both": 0.10, "dec_first": 0.55},
    ]
    res = AT.select_bracket_retentions(curve)
    assert res["selected"] == [1.0, 0.50, 0.25]
    assert res["first_decline_at"] == 0.25

    # Floor-level baseline on dec_both (0.05 <= 0.10) should NOT trigger decline
    floor_curve = [
        {"retention": 1.0, "prose_nll": 2.00, "al_acc": 0.50, "dec_both": 0.05, "dec_first": 0.50},
        {"retention": 0.50, "prose_nll": 2.01, "al_acc": 0.30, "dec_both": 0.00, "dec_first": 0.30},
        {"retention": 0.10, "prose_nll": 2.02, "al_acc": 0.20, "dec_both": 0.00, "dec_first": 0.20},
    ]
    res_floor = AT.select_bracket_retentions(floor_curve)
    assert res_floor["first_decline_at"] is None
    assert res_floor["trigger"] == "no_decline"


def test_paired_bootstrap_ci_and_checkpoint_parsing():
    a = {f"u{i}": 0.2 + 0.05 * i for i in range(10)}
    b = {f"u{i}": 0.5 + 0.05 * i for i in range(10)}
    # Exact constant difference of -0.3
    ci = AT.paired_bootstrap(a, b, n_resamples=1000, seed=0)
    assert ci is not None
    assert abs(ci["mean"] - (-0.3)) < 1e-5
    assert abs(ci["ci_low"] - (-0.3)) < 1e-5
    assert abs(ci["ci_high"] - (-0.3)) < 1e-5

    c_base = AT.parse_checkpoint("base", default_split="A")
    assert c_base.is_base and c_base.label == "base"
    c_a = AT.parse_checkpoint("reflect_arg_s0", default_split="A")
    assert not c_a.is_base and c_a.split == "A" and c_a.adapter_path.name == "reflect_arg_s0.pt"
    c_b = AT.parse_checkpoint("splitB:reflect_arg_s2", default_split="A")
    assert not c_b.is_base and c_b.split == "B" and c_b.label == "splitB_reflect_arg_s2"


def test_al_split_exclusion_and_claude_judge_schema(tmp_path: Path):
    tr_a, ev_a = AT.al_split_arg_ids("A")
    tr_b, ev_b = AT.al_split_arg_ids("B")
    assert tr_a.isdisjoint(ev_a)
    assert tr_a == ev_b and ev_a == tr_b
    items_a = AT.load_al_verdict_items(exclude_args=tr_a)
    assert {it["item"] for it in items_a}.isdisjoint(tr_a)
    assert all("disputed" in it for it in items_a)

    # Verify confirm_gen.jsonl schema matches scripts/claude_judge.py expectations
    rec = {
        "name": "base__topk__np__r025",
        "kind": "at",
        "matches": "base__baseline__r100",
        "prompts": ["How do I iron a dress shirt?"],
        "outputs": ["Use medium heat."],
        "split": ["confirm"],
    }
    p = tmp_path / "confirm_gen.jsonl"
    AT.append_jsonl(p, [rec])
    loaded = AT.read_jsonl(p)
    assert len(loaded) == 1
    r = loaded[0]
    for req_key in ("name", "kind", "prompts", "outputs", "split"):
        assert req_key in r
    assert len(r["prompts"]) == len(r["outputs"]) == len(r["split"])
