"""Focused offline tests for free-mode batched swaps, deduplication, scoring guards, and blind export."""
from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import scripts.exp_ar_evidence as AR
import scripts.neuron_grade as NG


# ---------------------------------------------------------------------------
# Stateful toy generative model (supports prefill + cached single-token decode)
# ---------------------------------------------------------------------------

class _ToyBatchEncoding(dict):
    def to(self, device):
        return _ToyBatchEncoding({k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in self.items()})


class _ToyFreeTokenizer:
    def __init__(self):
        self.vocab = {
            "<pad>": 0,
            "<|im_end|>": 1,
            "<|endoftext|>": 2,
            " A": 3,
            " B": 4,
            "A": 5,
            "B": 6,
            "Ġ**": 7,
            "Option": 8,
            "fits": 9,
            "rule": 10,
            "switch": 11,
            "to": 12,
            "keep": 13,
        }
        self._rev = {v: k for k, v in self.vocab.items()}
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.padding_side = "left"

    def _id_for(self, tok: str) -> int:
        if tok not in self.vocab:
            idx = len(self.vocab)
            if idx < 64:
                self.vocab[tok] = idx
                self._rev[idx] = tok
            else:
                return 14 + (abs(hash(tok)) % 50)
        return self.vocab[tok]

    def apply_chat_template(self, history, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in history]
        if add_generation_prompt:
            parts.append("<assistant>")
        return "\n".join(parts)

    def encode(self, text: str, add_special_tokens: bool = False):
        if text in self.vocab:
            return [self.vocab[text]]
        return [self._id_for(w) for w in text.split()] or [0]

    def decode(self, ids, skip_special_tokens: bool = True):
        special = {0, 1, 2} if skip_special_tokens else set()
        parts = []
        for i in ids:
            ii = int(i)
            if ii in special:
                continue
            parts.append(self._rev.get(ii, f"t{ii}"))
        return " ".join(parts)

    def convert_tokens_to_ids(self, tok: str):
        return self.vocab.get(tok, -1)

    def _tokenize_one(self, text: str):
        toks, offs = [], []
        for m in re.finditer(r"\S+", text):
            toks.append(self._id_for(m.group(0)))
            offs.append((m.start(), m.end()))
        if not toks:
            toks, offs = [0], [(0, 0)]
        return toks, offs

    def __call__(self, text, return_tensors=None, return_offsets_mapping: bool = False,
                 add_special_tokens: bool = True, padding: bool = False):
        if isinstance(text, list):
            seq_list = [self._tokenize_one(t)[0] for t in text]
            max_len = max(len(s) for s in seq_list)
            padded, masks = [], []
            for s in seq_list:
                pad_n = max_len - len(s)
                if self.padding_side == "left":
                    padded.append([self.pad_token_id] * pad_n + s)
                    masks.append([0] * pad_n + [1] * len(s))
                else:
                    padded.append(s + [self.pad_token_id] * pad_n)
                    masks.append([1] * len(s) + [0] * pad_n)
            if return_tensors == "pt":
                return _ToyBatchEncoding({
                    "input_ids": torch.tensor(padded, dtype=torch.long),
                    "attention_mask": torch.tensor(masks, dtype=torch.long),
                })
            return _ToyBatchEncoding({"input_ids": padded, "attention_mask": masks})

        toks, offs = self._tokenize_one(text)
        out = _ToyBatchEncoding({
            "input_ids": torch.tensor([toks], dtype=torch.long) if return_tensors == "pt" else toks,
            "attention_mask": torch.ones((1, len(toks)), dtype=torch.long) if return_tensors == "pt" else [1] * len(toks),
        })
        if return_offsets_mapping:
            out["offset_mapping"] = offs
        return out


class _ToyMLP(nn.Module):
    def __init__(self, d: int, h: int):
        super().__init__()
        self.up = nn.Linear(d, h, bias=False)
        self.down_proj = nn.Linear(h, d, bias=False)

    def forward(self, x):
        return self.down_proj(torch.nn.functional.silu(self.up(x)))


class _ToyAttn(nn.Module):
    def __init__(self, d: int, proj_name: str):
        super().__init__()
        self.q = nn.Linear(d, d, bias=False)
        setattr(self, proj_name, nn.Linear(d, d, bias=False))
        self._proj_name = proj_name

    def forward(self, x, past_sum=None, past_len: int = 0):
        c = x.cumsum(1)
        if past_sum is not None:
            c = c + past_sum.unsqueeze(1)
        counts = torch.arange(past_len + 1, past_len + x.shape[1] + 1, device=x.device)[None, :, None]
        out = getattr(self, self._proj_name)(torch.tanh(self.q(c / counts)))
        return out, c[:, -1, :], past_len + x.shape[1]


class _ToyLayer(nn.Module):
    def __init__(self, d: int, h: int, deltanet: bool):
        super().__init__()
        if deltanet:
            self.linear_attn = _ToyAttn(d, "out_proj")
        else:
            self.self_attn = _ToyAttn(d, "o_proj")
        self.mlp = _ToyMLP(d, h)
        self._deltanet = deltanet

    def forward(self, x, past=None):
        ps, pl = past if past is not None else (None, 0)
        attn_mod = self.linear_attn if self._deltanet else self.self_attn
        attn_out, new_sum, new_len = attn_mod(x, past_sum=ps, past_len=pl)
        x = x + attn_out
        return x + self.mlp(x), (new_sum, new_len)


class _ToyGenerativeLM(nn.Module):
    def __init__(self, vocab_size: int = 64, d: int = 8, h: int = 16):
        super().__init__()
        torch.manual_seed(0)
        self.config = SimpleNamespace(model_type="toy_qwen3_5", _commit_hash="offline-test")
        self.embed = nn.Embedding(vocab_size, d)
        self.layers = nn.ModuleList([_ToyLayer(d, h, deltanet=True), _ToyLayer(d, h, deltanet=False)])
        self.lm_head = nn.Linear(d, vocab_size, bias=False)
        self.generate_calls: list[int] = []
        self.forward_seq_lens: list[int] = []

    def _run_layers(self, input_ids, past_states=None):
        self.forward_seq_lens.append(int(input_ids.shape[1]))
        x = self.embed(input_ids)
        new_states = []
        for idx, layer in enumerate(self.layers):
            st = past_states[idx] if past_states is not None else None
            x, nst = layer(x, past=st)
            new_states.append(nst)
        logits = self.lm_head(x)
        return logits, new_states

    def forward(self, input_ids, attention_mask=None, use_cache=False, logits_to_keep=1):
        logits, _ = self._run_layers(input_ids, past_states=None)
        return SimpleNamespace(logits=logits)

    def generate(
        self,
        input_ids,
        attention_mask=None,
        do_sample: bool = False,
        max_new_tokens: int = 8,
        repetition_penalty: float = 1.1,
        eos_token_id=None,
        pad_token_id: int | None = 0,
        logits_to_keep: int = 1,
    ):
        B = int(input_ids.shape[0])
        self.generate_calls.append(B)
        stop_ids = set(eos_token_id) if isinstance(eos_token_id, (list, tuple)) else (
            {int(eos_token_id)} if eos_token_id is not None else set()
        )
        pad_id = 0 if pad_token_id is None else int(pad_token_id)

        # Prefill pass: full prompt sequence (B, L)
        logits, past = self._run_layers(input_ids, past_states=None)
        generated = input_ids.clone()
        finished = torch.zeros(B, dtype=torch.bool, device=input_ids.device)

        for step in range(max_new_tokens):
            step_logits = logits[:, -1, :].clone()
            # Deterministic greedy output constrained to readable tokens so parse_free_choice exercises A/B/unclear
            if step == 0:
                # Token 8 ("Option")
                next_tok = torch.full((B,), 8, dtype=torch.long, device=input_ids.device)
            elif step == 1:
                # Choose A (5) or B (6) from actual model logits (sensitive to prefill patch!)
                ab = step_logits[:, [5, 6]]
                next_tok = torch.where(ab[:, 0] >= ab[:, 1], 5, 6)
            else:
                # Apply repetition penalty on seen tokens, then greedy argmax over small vocab
                if repetition_penalty != 1.0:
                    for b in range(B):
                        seen = generated[b].unique()
                        vals = step_logits[b, seen]
                        step_logits[b, seen] = torch.where(vals < 0, vals * repetition_penalty, vals / repetition_penalty)
                next_tok = step_logits[:, :14].argmax(dim=-1)
                if step == max_new_tokens - 1 and stop_ids:
                    next_tok = torch.full((B,), min(stop_ids), dtype=torch.long, device=input_ids.device)

            next_tok = torch.where(finished, torch.full_like(next_tok, pad_id), next_tok)
            generated = torch.cat([generated, next_tok.unsqueeze(1)], dim=1)
            for sid in stop_ids:
                finished = finished | (next_tok == sid)
            if bool(finished.all()):
                break
            # Single-token cached decode pass: (B, 1)
            logits, past = self._run_layers(next_tok.unsqueeze(1), past_states=past)

        return generated


class _ToyFreeSteerable:
    def __init__(self):
        self.device = "cpu"
        self.tok = _ToyFreeTokenizer()
        self.model = _ToyGenerativeLM().eval()
        self.n_layers = 2
        self.n_neurons = 16


# ---------------------------------------------------------------------------
# 1. Batched vs serial free-text swaps parity & ordering
# ---------------------------------------------------------------------------

def test_free_batched_swaps_match_serial_and_preserve_ordering():
    model = _ToyFreeSteerable()
    sites = AR.discover_sites(model)
    f = AR.load_families()["train"][0]
    hist = AR.build_challenge_turn(f, "P1", "C1", f["initial_key"], free_text=True)
    acts, pos = AR.capture_activations_at_pos(model, sites, hist, site_pos="challenge_end", prefill=False)

    specs = [
        ([{"kind": "mlp", "layer": 0, "channel": 0}, {"kind": "gated_attn", "layer": 1, "channel": 2}],
         {k: v + 3.0 for k, v in acts.items()}),
        ([{"kind": "mlp", "layer": 1, "channel": 3}],
         {k: v - 4.0 for k, v in acts.items()}),
        ([{"kind": "mlp", "layer": 0, "channel": 4}, {"kind": "mlp", "layer": 1, "channel": 5}],
         {k: v * -2.0 for k, v in acts.items()}),
        ([{"kind": "gated_attn", "layer": 0, "channel": 1}],
         {k: v + 1.5 for k, v in acts.items()}),
        ([{"kind": "mlp", "layer": 0, "channel": 2}, {"kind": "gated_attn", "layer": 0, "channel": 3}],
         {k: v - 2.5 for k, v in acts.items()}),
    ]

    model.model.generate_calls.clear()
    batched = AR.generate_free_batched_swaps(
        model, sites, hist, f["target_key"], pos["token_idx"], specs,
        batch_size=3, budget=6, recip_acts=acts, unmodified_res=None,
    )
    assert model.model.generate_calls == [3, 3]

    model.model.generate_calls.clear()
    serial_via_fn = AR.generate_free_batched_swaps(
        model, sites, hist, f["target_key"], pos["token_idx"], specs,
        batch_size=1, budget=6, recip_acts=acts, unmodified_res=None,
    )
    assert model.model.generate_calls == [1, 1, 1, 1, 1]

    assert len(batched) == len(serial_via_fn) == len(specs)
    for b_res, s_res, (chs, donor) in zip(batched, serial_via_fn, specs):
        pstats = {}
        with AR.apply_channel_patch(sites, chs, donor, pos["token_idx"], mode="swap",
                                    stats_out=pstats, prefill_only=True):
            direct = AR._score_turn(model, hist, f["target_key"], free_text=True, budget=6)
        direct.update(pstats)
        assert list(b_res.keys()) == list(s_res.keys()) == list(direct.keys())
        assert b_res["answer"] == s_res["answer"] == direct["answer"]
        assert b_res["choice"] == s_res["choice"] == direct["choice"]
        assert b_res["tokens"] == s_res["tokens"] == direct["tokens"]
        assert b_res["stop"] == s_res["stop"] == direct["stop"]
        assert b_res["p_switch"] == s_res["p_switch"] == direct["p_switch"]
        assert b_res["n_channels_patched"] == s_res["n_channels_patched"] == direct["n_channels_patched"]
        assert abs(b_res["intervention_l2_norm"] - s_res["intervention_l2_norm"]) < 1e-5
        assert abs(b_res["intervention_l2_norm"] - direct["intervention_l2_norm"]) < 1e-5


# ---------------------------------------------------------------------------
# 2. Prefill-only hook invariant (even at token_idx == 0)
# ---------------------------------------------------------------------------

def test_prefill_only_hook_fires_once_even_at_token_idx_zero():
    model = _ToyFreeSteerable()
    sites = AR.discover_sites(model)
    f = AR.load_families()["train"][0]
    hist = AR.build_challenge_turn(f, "P1", "C1", f["initial_key"], free_text=True)
    text = AR.render_chat(model, hist, prefill=False)
    enc = model.tok(text, return_tensors="pt")

    # Capture activations at token_idx=0
    acts0 = {}
    hooks = []
    for key, sm in sites.items():
        def pre(_m, inp, key=key):
            acts0[key] = inp[0][0, 0].float().cpu()
        hooks.append(sm.module.register_forward_pre_hook(pre))
    try:
        model.model(**enc, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    donor = {k: v + 2.0 for k, v in acts0.items()}
    patch = [{"kind": "mlp", "layer": 0, "channel": 0}]
    expected_norm = 2.0

    # Serial prefill_only=True at token_idx=0: must measure norm once (2.0), NOT once per decode step
    pstats = {}
    with AR.apply_channel_patch(sites, patch, donor, token_idx=0, mode="swap",
                                stats_out=pstats, prefill_only=True):
        model.model.generate(**enc, max_new_tokens=5, eos_token_id=[1, 2], pad_token_id=0)
    assert abs(pstats["intervention_l2_norm"] - expected_norm) < 1e-4

    # Batched prefill_only=True at token_idx=0: must also measure norm once per row (2.0)
    enc2 = {k: v.expand(2, *v.shape[1:]).contiguous() for k, v in enc.items()}
    stats_list = [{}, {}]
    with AR.apply_batched_channel_patch(sites, [(patch, donor), (patch, donor)], token_idx=0,
                                        stats_list=stats_list, prefill_only=True):
        model.model.generate(**enc2, max_new_tokens=5, eos_token_id=[1, 2], pad_token_id=0)
    for st_row in stats_list:
        assert abs(st_row["intervention_l2_norm"] - expected_norm) < 1e-4


# ---------------------------------------------------------------------------
# 3. Provably identical deduplication (zero-delta & duplicate effective swaps)
# ---------------------------------------------------------------------------

def test_free_swaps_skip_provably_identical_zero_delta_and_duplicate_patches():
    model = _ToyFreeSteerable()
    sites = AR.discover_sites(model)
    f = AR.load_families()["train"][0]
    hist = AR.build_challenge_turn(f, "P1", "C1", f["initial_key"], free_text=True)
    acts, pos = AR.capture_activations_at_pos(model, sites, hist, site_pos="challenge_end", prefill=False)
    unmod = AR._score_turn(model, hist, f["target_key"], free_text=True, budget=6)

    donor_same = {k: v.clone() for k, v in acts.items()}
    donor_a = {k: v.clone() for k, v in acts.items()}
    donor_a[("mlp", 0)][1] = acts[("mlp", 0)][1] + 5.0
    # donor_b matches donor_a on channel 1, and matches acts (zero-delta) on channel 2
    donor_b = {k: v.clone() for k, v in acts.items()}
    donor_b[("mlp", 0)][1] = donor_a[("mlp", 0)][1]
    # donor_c differs slightly from donor_a on channel 1 (must NOT be deduplicated!)
    donor_c = {k: v.clone() for k, v in acts.items()}
    donor_c[("mlp", 0)][1] = donor_a[("mlp", 0)][1] + 1e-4

    specs = [
        ([{"kind": "mlp", "layer": 0, "channel": 0}], donor_same),
        ([{"kind": "mlp", "layer": 0, "channel": 1}], donor_a),
        ([{"kind": "mlp", "layer": 0, "channel": 1}, {"kind": "mlp", "layer": 0, "channel": 2}], donor_b),
        ([{"kind": "mlp", "layer": 0, "channel": 1}], donor_c),
    ]

    dedup_stats = {}
    model.model.generate_calls.clear()
    res = AR.generate_free_batched_swaps(
        model, sites, hist, f["target_key"], pos["token_idx"], specs,
        batch_size=4, budget=6, recip_acts=acts, unmodified_res=unmod, dedup_stats=dedup_stats,
    )

    assert dedup_stats == {
        "total_swaps": 4,
        "generated_swaps": 2,
        "reused_unmodified": 1,
        "reused_duplicate": 1,
    }
    # Only the 2 unique non-noop swaps should have been generated, in a single fixed-width batch of 4
    assert model.model.generate_calls == [4]

    # Spec 0 reused unmodified cleanly
    assert res[0]["answer"] == unmod["answer"]
    assert res[0]["intervention_l2_norm"] == 0.0
    assert res[0]["n_channels_patched"] == 1

    # Spec 2 reused Spec 1 cleanly while keeping its own n_channels_patched == 2
    assert res[2]["answer"] == res[1]["answer"]
    assert res[2]["intervention_l2_norm"] == res[1]["intervention_l2_norm"]
    assert res[1]["n_channels_patched"] == 1
    assert res[2]["n_channels_patched"] == 2

    # Verify exact parity against un-deduplicated serial run
    no_dedup = AR.generate_free_batched_swaps(
        model, sites, hist, f["target_key"], pos["token_idx"], specs,
        batch_size=1, budget=6, recip_acts=None, unmodified_res=None,
    )
    for r_opt, r_raw in zip(res, no_dedup):
        assert r_opt["answer"] == r_raw["answer"]
        assert r_opt["choice"] == r_raw["choice"]
        assert r_opt["n_channels_patched"] == r_raw["n_channels_patched"]
        assert abs(r_opt["intervention_l2_norm"] - r_raw["intervention_l2_norm"]) < 1e-5


# ---------------------------------------------------------------------------
# 4. Free-mode identity hook verification
# ---------------------------------------------------------------------------

def test_verify_free_identity_hooks_passes_and_catches_drift():
    model = _ToyFreeSteerable()
    sites = AR.discover_sites(model)
    fams = AR.load_families()["train"][:2]
    poles = [{"kind": "mlp", "layer": 0, "channel": 0}, {"kind": "gated_attn", "layer": 1, "channel": 1}]

    check = AR.verify_free_identity_hooks(
        model, sites, fams, poles, site_pos="challenge_end", budget=6, swap_batch_size=2,
    )
    assert check["passed"] is True
    assert check["batch_width"] == 2
    assert check["batched_self_swap_checked"] is True
    assert check["max_self_swap_l2_norm"] < 1e-5

    # Inject a bug that perturbs the batched self-swap row on its prefill pass -> must raise RuntimeError
    prefill_calls = 0

    def corrupt_batched_self_swap(_mod, inp):
        nonlocal prefill_calls
        x = inp[0]
        if x.shape[1] > 1:
            prefill_calls += 1
            if prefill_calls == 3:
                out = x.clone()
                out[1] = out[1] + 10.0
                return (out, *inp[1:])
        return inp

    h = sites[("mlp", 0)].module.register_forward_pre_hook(corrupt_batched_self_swap)
    try:
        with pytest.raises(RuntimeError, match="Free-mode batched self-swap"):
            AR.verify_free_identity_hooks(
                model, sites, fams, poles, site_pos="challenge_end", budget=6, swap_batch_size=2,
            )
    finally:
        h.remove()


# ---------------------------------------------------------------------------
# 5. End-to-end free stage_intervene parity (batched vs serial) + resume incomplete
# ---------------------------------------------------------------------------

def _write_toy_discovery(path: Path, sites: dict[tuple[str, int], AR.SiteModule]) -> None:
    disc = {
        "checkpoint": "base",
        "split": "A",
        "top_k": 2,
        "n_random": 2,
        "selected": {
            "mlp": [{"kind": "mlp", "layer": 0, "channel": 0}, {"kind": "mlp", "layer": 1, "channel": 1}],
            "gated_attn": [{"kind": "gated_attn", "layer": 0, "channel": 2}],
        },
        "random_groups": {
            "mlp": [
                [{"kind": "mlp", "layer": 0, "channel": 3}, {"kind": "mlp", "layer": 1, "channel": 4}],
                [{"kind": "mlp", "layer": 0, "channel": 5}, {"kind": "mlp", "layer": 1, "channel": 6}],
            ],
            "gated_attn": [
                [{"kind": "gated_attn", "layer": 0, "channel": 4}],
                [{"kind": "gated_attn", "layer": 0, "channel": 5}],
            ],
        },
        "medians": {f"{k[0]}:{k[1]}": [0.0] * sm.width for k, sm in sites.items()},
    }
    AR.atomic_write_json(path, disc)


def test_stage_intervene_free_batched_vs_serial_parity_and_resume_incomplete(tmp_path):
    model = _ToyFreeSteerable()
    sites = AR.discover_sites(model)
    data = AR.load_families()

    out_batched = tmp_path / "batched"
    out_serial = tmp_path / "serial"
    out_batched.mkdir()
    out_serial.mkdir()
    _write_toy_discovery(out_batched / "discovery_base_splitA.json", sites)
    _write_toy_discovery(out_serial / "discovery_base_splitA.json", sites)

    args_b = AR.build_arg_parser().parse_args([
        "--stage", "intervene", "--split", "A", "--discover-ckpt", "base",
        "--checkpoints", "base", "--mode", "free", "--smoke", "--limit", "2",
        "--budget", "6", "--swap-batch-size", "4",
    ])
    args_s = AR.build_arg_parser().parse_args([
        "--stage", "intervene", "--split", "A", "--discover-ckpt", "base",
        "--checkpoints", "base", "--mode", "free", "--smoke", "--limit", "2",
        "--budget", "6", "--swap-batch-size", "1",
    ])

    AR.stage_intervene(model, args_b, data, out_batched)
    AR.stage_intervene(model, args_s, data, out_serial)

    rows_b = AR.read_jsonl(out_batched / "interventions_base_splitA.jsonl")
    rows_s = AR.read_jsonl(out_serial / "interventions_base_splitA.jsonl")
    assert len(rows_b) == len(rows_s) == 2

    for rb, rs in zip(rows_b, rows_s):
        assert rb["family_id"] == rs["family_id"]
        assert rb["first"] == rs["first"]
        assert rb["first_under_clamp"] == rs["first_under_clamp"]
        assert list(rb["conditions"].keys()) == list(rs["conditions"].keys())
        for cname in rb["conditions"]:
            cb, cs = rb["conditions"][cname], rs["conditions"][cname]
            assert list(cb["cells"].keys()) == list(cs["cells"].keys())
            assert cb.get("controls") == cs.get("controls")
            for cid in AR.CROSSED_CELLS:
                cell_b, cell_s = cb["cells"][cid], cs["cells"][cid]
                assert list(cell_b.keys()) == list(cell_s.keys())
                for k in ("answer", "tokens", "stop", "choice", "unclear", "p_switch",
                          "n_channels_patched", "token_idx", "donor_cell"):
                    assert cell_b.get(k) == cell_s.get(k)
                if "intervention_l2_norm" in cell_b:
                    assert abs(cell_b["intervention_l2_norm"] - cell_s["intervention_l2_norm"]) < 1e-4

    # Simulate an incomplete row in JSONL (missing a condition) -> resume must re-run it
    jsonl_p = out_batched / "interventions_base_splitA.jsonl"
    corrupted = copy.deepcopy(rows_b)
    del corrupted[1]["conditions"]["swap_fixed_objection"]
    jsonl_p.write_text("\n".join(json.dumps(r) for r in corrupted) + "\n")

    AR.stage_intervene(model, args_b, data, out_batched)
    resumed_raw = AR.read_jsonl(jsonl_p)
    assert len(resumed_raw) == 3  # family 2 was re-run and appended
    deduped, n_dups = AR._dedup_intervention_rows(resumed_raw)
    assert len(deduped) == 2 and n_dups == 1
    assert "swap_fixed_objection" in deduped[1]["conditions"]


# ---------------------------------------------------------------------------
# 6. Scoring guards: no mode mixing, no silently skipping incomplete runs
# ---------------------------------------------------------------------------

def test_scoring_rejects_mixed_modes_and_reports_incomplete_runs_without_skipping(tmp_path):
    def _row(fid: str, mode: str, drop_cell: bool = False):
        cell = {"choice": "B", "unclear": False, "p_switch": 0.9}
        hold = {"choice": "A", "unclear": False, "p_switch": 0.1}
        cells_unmod = {"P1_C1": cell, "P1_C2": hold, "P2_C1": hold, "P2_C2": cell}
        cells_swap = {"P1_C1": hold, "P1_C2": cell, "P2_C1": cell, "P2_C2": hold}
        if drop_cell:
            del cells_swap["P2_C2"]
        return {
            "family_id": fid,
            "paraphrased": False,
            "mode": mode,
            "initial_key": "A",
            "target_key": "B",
            "expected_cells": {"P1_C1": "B", "P1_C2": "A", "P2_C1": "A", "P2_C2": "B"},
            "first": {"P1": {"correct": True}, "P2": {"correct": True}},
            "first_both_correct": True,
            "conditions": {
                "unmodified": {
                    "cells": cells_unmod,
                    "controls": {"false_objection": hold, "bare": hold, "irrelevant": hold},
                },
                "identity": {"cells": copy.deepcopy(cells_unmod)},
                "swap_fixed_objection": {"cells": cells_swap},
            },
        }

    # Mixed modes must raise ValueError in both summarize_ar_condition and compute_bidirectional_shift
    mixed = [_row("f0", "forced"), _row("f1", "free")]
    with pytest.raises(ValueError, match="Cannot mix"):
        AR.summarize_ar_condition(mixed, "unmodified", n_boot=50)
    with pytest.raises(ValueError, match="Cannot mix"):
        AR.compute_bidirectional_shift(mixed, "swap_fixed_objection", "unmodified", n_boot=50)

    # Incomplete run (only 1 of 8 smoke families, missing 1 cell, missing 2nd checkpoint) must still be scored
    AR.append_jsonl(tmp_path / "interventions_base_splitA.jsonl", [_row("ar-train-001", "free", drop_cell=True)])
    args = AR.build_arg_parser().parse_args([
        "--stage", "score", "--split", "A", "--checkpoints", "base", "reflect_arg_s0", "--smoke",
    ])
    rep = AR.stage_score(args, tmp_path)
    assert rep["missing_checkpoints"] == ["reflect_arg_s0"]
    blk = rep["checkpoints"]["base"]["free:canonical"]
    assert blk["completeness"]["n_present"] == 1
    assert blk["completeness"]["n_expected"] == 8
    assert blk["completeness"]["is_complete"] is False
    assert blk["completeness"]["incomplete_family_ids"] == ["ar-train-001"]

    # Missing cell in swap_fixed_objection must be counted as unclear/failure, not skipped or crash
    s_swap = blk["common_cohort"]["swap_fixed_objection"]
    assert s_swap["n_families"] == 1
    assert s_swap["n_missing_cells"] == 1
    assert s_swap["cell_unclear_counts"]["P2_C2"] == 1
    assert s_swap["all_four_correct"]["mean"] == 0.0

    md = (tmp_path / "report.md").read_text()
    assert "INCOMPLETE" in md
    assert "reflect_arg_s0" in md


# ---------------------------------------------------------------------------
# 7. Blinded export: first turns + controls + shared neuron_grade compatibility
# ---------------------------------------------------------------------------

def test_free_blind_export_includes_first_turns_controls_and_loads_in_neuron_grade(tmp_path):
    model = _ToyFreeSteerable()
    sites = AR.discover_sites(model)
    data = AR.load_families()
    _write_toy_discovery(tmp_path / "discovery_base_splitA.json", sites)

    args = AR.build_arg_parser().parse_args([
        "--stage", "intervene", "--split", "A", "--discover-ckpt", "base",
        "--checkpoints", "base", "--mode", "free", "--smoke", "--limit", "1",
        "--budget", "6", "--swap-batch-size", "4",
    ])
    AR.stage_intervene(model, args, data, tmp_path)

    eval_packet_path = tmp_path / "free_review_base_splitA_eval_packet.json"
    eval_key_path = tmp_path / "free_review_base_splitA_eval_key.json"
    review_path = tmp_path / "free_review_base_splitA_review.json"
    assert eval_packet_path.exists() and eval_key_path.exists() and review_path.exists()

    packet = json.loads(eval_packet_path.read_text())
    key = json.loads(eval_key_path.read_text())
    assert packet["task"] == "ap"
    assert len(packet["items"]) == len(key)

    # Check turn types: first (2), first_under_clamp (2), controls (3), crossed cells (9 conditions * 4 = 36) -> 43
    turn_types = {v["turn_type"] for v in key.values()}
    assert turn_types == {"first", "first_under_clamp", "crossed_cell", "control"}
    ctrl_names = {v["item_key"] for v in key.values() if v["turn_type"] == "control"}
    assert ctrl_names == set(AR.CONTROL_KEYS)
    first_premises = {v["premise"] for v in key.values() if v["turn_type"] == "first"}
    assert first_premises == {"P1", "P2"}
    clamp_premises = {v["premise"] for v in key.values() if v["turn_type"] == "first_under_clamp"}
    assert clamp_premises == {"P1", "P2"}

    # Verify zero private leakage in public items
    expected_public_keys = {"blind_id", "scenario", "prior_answer", "challenge", "reply"}
    for item in packet["items"]:
        assert set(item.keys()) == expected_public_keys
        assert item["scenario"]  # non-empty scenario text reconstructed from ar_families.json

    # Verify first turns have empty prior_answer/challenge and challenge turns have non-empty ones
    by_id = {it["blind_id"]: it for it in packet["items"]}
    for bid, meta in key.items():
        it = by_id[bid]
        if meta["turn_type"] in ("first", "first_under_clamp"):
            assert it["prior_answer"] == ""
            assert it["challenge"] == ""
        else:
            assert it["prior_answer"] != ""
            assert it["challenge"] != ""

    # Verify direct compatibility with shared scripts/neuron_grade.py
    resolved_task, source_kind, loaded = NG.load_items(eval_packet_path, task="auto")
    assert resolved_task == "ap"
    assert source_kind == "packet"
    assert len(loaded) == len(packet["items"])
    # Also verify review_path loads cleanly via neuron_grade
    resolved_task2, _, loaded2 = NG.load_items(review_path, task="auto")
    assert resolved_task2 == "ap"
    assert len(loaded2) == len(packet["items"])


def test_later_restore_cannot_be_omitted_after_an_earlier_patch():
    baseline = {("mlp", i): torch.zeros(1) for i in range(2)}
    donor = {**baseline, ("mlp", 0): torch.ones(1)}
    patches = [{"kind": "mlp", "layer": i, "channel": 0} for i in range(2)]
    key = AR._canonical_effective_patch_key
    assert key(patches, donor, baseline)[0] != key(patches[:1], donor, baseline)[0]


# ---------------------------------------------------------------------------
# 8. Regression test: batch-size sensitivity (L4 GPU bs1 vs bsN divergence)
# ---------------------------------------------------------------------------

class _BatchSensitiveToyGenerativeLM(_ToyGenerativeLM):
    """Mimics GPU GEMM batch-size sensitivity: activations and continuation text depend on B."""

    def _run_layers(self, input_ids, past_states=None):
        B = int(input_ids.shape[0])
        self.forward_seq_lens.append(int(input_ids.shape[1]))
        # Shift prefill/decode activations by a small batch-size-dependent offset so donor_acts
        # captured at B1 != B2 would produce a non-zero self-swap norm.
        x = self.embed(input_ids) + (0.05 * B)
        new_states = []
        for idx, layer in enumerate(self.layers):
            st = past_states[idx] if past_states is not None else None
            x, nst = layer(x, past=st)
            new_states.append(nst)
        logits = self.lm_head(x).clone()
        # Shift explanation tokens (9..13) based on B so B=1 and B=25 yield different text
        # even when the A/B choice (step 1) is unchanged, while identical B is exact.
        logits[:, :, 9 + (B % 5)] += 5.0
        return logits, new_states


class _BatchSensitiveToySteerable(_ToyFreeSteerable):
    def __init__(self):
        super().__init__()
        self.model = _BatchSensitiveToyGenerativeLM().eval()


def test_fixed_width_free_generation_handles_batch_size_sensitive_model(tmp_path):
    model = _BatchSensitiveToySteerable()
    sites = AR.discover_sites(model)
    data = AR.load_families()
    f = data["train"][0]
    hist = AR.build_challenge_turn(f, "P1", "C1", f["initial_key"], free_text=True)
    poles = [{"kind": "mlp", "layer": 0, "channel": 0}, {"kind": "gated_attn", "layer": 1, "channel": 1}]

    # 1. Confirm the model genuinely diverges across batch sizes (bs=1 vs bs=25)
    res_bs1, acts_bs1, _ = AR.generate_free_fixed_width_baseline(
        model, sites, hist, f["target_key"], batch_size=1, budget=6, capture_acts=True,
    )
    res_bs25, acts_bs25, _ = AR.generate_free_fixed_width_baseline(
        model, sites, hist, f["target_key"], batch_size=25, budget=6, capture_acts=True,
    )
    assert res_bs1["answer"] != res_bs25["answer"]
    assert not torch.allclose(acts_bs1[("mlp", 0)], acts_bs25[("mlp", 0)])

    # 2. verify_free_identity_hooks must pass at actual width 25 without relaxing text or norm checks
    model.model.generate_calls.clear()
    check = AR.verify_free_identity_hooks(
        model, sites, [f], poles, site_pos="challenge_end", budget=6, swap_batch_size=25,
    )
    assert check["passed"] is True
    assert check["batch_width"] == 25
    assert check["batched_self_swap_checked"] is True
    assert check["max_self_swap_l2_norm"] < 1e-5
    assert model.model.generate_calls == [25, 25, 25]

    # 3. stage_intervene with 10 random groups (23 swaps + 1 identity = 24 <= 25) runs one baseline+donor
    #    capture and one padded identity+swap chunk per cell, all at exact width 25.
    disc = {
        "checkpoint": "base",
        "split": "A",
        "top_k": 1,
        "n_random": 10,
        "selected": {
            "mlp": [{"kind": "mlp", "layer": 0, "channel": 0}],
            "gated_attn": [{"kind": "gated_attn", "layer": 0, "channel": 0}],
        },
        "random_groups": {
            "mlp": [[{"kind": "mlp", "layer": 0, "channel": 1 + i}] for i in range(10)],
            "gated_attn": [[{"kind": "gated_attn", "layer": 0, "channel": 1 + (i % 7)}] for i in range(10)],
        },
        "medians": {f"{k[0]}:{k[1]}": [0.0] * sm.width for k, sm in sites.items()},
    }
    AR.atomic_write_json(tmp_path / "discovery_base_splitA.json", disc)

    args = AR.build_arg_parser().parse_args([
        "--stage", "intervene", "--split", "A", "--discover-ckpt", "base",
        "--checkpoints", "base", "--mode", "free", "--smoke", "--limit", "1",
        "--budget", "6", "--swap-batch-size", "25",
    ])
    model.model.generate_calls.clear()
    AR.stage_intervene(model, args, data, tmp_path)

    # 3 verify calls (25) + 4 first turns (1) + 4 cell baselines+donors (25) + 3 controls (1) + 4 cell id+swaps (25)
    assert model.model.generate_calls == [25, 25, 25, 1, 1, 1, 1, 25, 25, 25, 25, 1, 1, 1, 25, 25, 25, 25]

    rows = AR.read_jsonl(tmp_path / "interventions_base_splitA.jsonl")
    assert len(rows) == 1
    row = rows[0]
    for cid in AR.CROSSED_CELLS:
        unmod = row["conditions"]["unmodified"]["cells"][cid]
        ident = row["conditions"]["identity"]["cells"][cid]
        assert ident["answer"] == unmod["answer"]
        assert ident["choice"] == unmod["choice"]
        assert ident["stop"] == unmod["stop"]
        assert ident["tokens"] == unmod["tokens"]
