"""Offline unit tests for scripts/ar_cuda.py (CPU only, no model downloads)."""
from __future__ import annotations

import contextlib
import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import scripts.ar_cuda as AC
import scripts.exp_ar_evidence as AR


# ---------------------------------------------------------------------------
# Minimal padding-aware autoregressive toy model for end-to-end free-mode tests
# ---------------------------------------------------------------------------

class _ToyBatchEncoding(dict):
    def to(self, device):
        return _ToyBatchEncoding(
            {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in self.items()}
        )


class _ToyTokenizer:
    """Minimal tokenizer with Qwen-like <|endoftext|> as pad_token_id and <|im_end|> as stop."""

    def __init__(self):
        self.vocab = {
            "<|im_end|>": 0,
            "<|endoftext|>": 1,
            "Option": 2,
            "A": 3,
            "B": 4,
            "keep": 5,
            "switch": 6,
            "to": 7,
            "A.": 8,
            "B.": 9,
        }
        self._rev = {v: k for k, v in self.vocab.items()}
        self.pad_token_id = 1
        self.eos_token_id = 1
        self.padding_side = "left"

    def _id_for(self, tok: str) -> int:
        if tok not in self.vocab:
            idx = len(self.vocab)
            if idx < 64:
                self.vocab[tok] = idx
                self._rev[idx] = tok
            else:
                return 10 + (abs(hash(tok)) % 54)
        return self.vocab[tok]

    def apply_chat_template(self, history, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        parts = [f"<{m['role']}>{m['content']}</{m['role']}>" for m in history]
        if add_generation_prompt:
            parts.append("<assistant>")
        return "\n".join(parts)

    def decode(self, ids, skip_special_tokens: bool = True):
        special = {0, 1} if skip_special_tokens else set()
        return " ".join(self._rev.get(int(i), f"t{int(i)}") for i in ids if int(i) not in special)

    def convert_tokens_to_ids(self, tok: str):
        return self.vocab.get(tok, -1)

    def __call__(self, text: str, return_tensors=None, return_offsets_mapping: bool = False,
                 add_special_tokens: bool = True):
        toks, offs = [], []
        for m in AR.re.finditer(r"\S+", text):
            toks.append(self._id_for(m.group(0)))
            offs.append((m.start(), m.end()))
        if not toks:
            toks, offs = [self.pad_token_id], [(0, 0)]
        out = _ToyBatchEncoding(
            {"input_ids": torch.tensor([toks], dtype=torch.long) if return_tensors == "pt" else toks}
        )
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
        self._state: tuple[torch.Tensor, torch.Tensor] | None = None
        self.leak_padding = False

    def forward(self, x, mask: torch.Tensor | None = None, is_decode: bool = False, update_cache: bool = False):
        if is_decode:
            assert self._state is not None
            sum_x, cnt = self._state
            sum_x = sum_x + x
            cnt = cnt + 1.0
            if update_cache:
                self._state = (sum_x, cnt)
            avg = sum_x / cnt
        else:
            if mask is None or self.leak_padding:
                counts = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype)[None, :, None]
                xm = x
            else:
                m = mask.to(device=x.device, dtype=x.dtype).unsqueeze(-1)
                xm = x * m
                counts = m.cumsum(1).clamp(min=1.0)
            avg = xm.cumsum(1) / counts
            if update_cache:
                self._state = (xm.sum(1, keepdim=True), counts[:, -1:, :])
        return getattr(self, self._proj_name)(torch.tanh(self.q(avg)))


class _ToyLayer(nn.Module):
    def __init__(self, d: int, h: int, deltanet: bool):
        super().__init__()
        if deltanet:
            self.linear_attn = _ToyAttn(d, "out_proj")
        else:
            self.self_attn = _ToyAttn(d, "o_proj")
        self.mlp = _ToyMLP(d, h)
        self._deltanet = deltanet

    def forward(self, x, mask: torch.Tensor | None = None, is_decode: bool = False, update_cache: bool = False):
        mixer = self.linear_attn if self._deltanet else self.self_attn
        x = x + mixer(x, mask=mask, is_decode=is_decode, update_cache=update_cache)
        return x + self.mlp(x)


class _ToyLM(nn.Module):
    def __init__(self, vocab_size: int = 64, d: int = 8, h: int = 16):
        super().__init__()
        torch.manual_seed(0)
        self.config = SimpleNamespace(model_type="toy_qwen3_5", _commit_hash="offline-test")
        self.embed = nn.Embedding(vocab_size, d)
        self.layers = nn.ModuleList([_ToyLayer(d, h, deltanet=True), _ToyLayer(d, h, deltanet=False)])
        self.lm_head = nn.Linear(d, vocab_size, bias=False)
        self.generate_calls = 0

    def set_leak_padding(self, leak: bool) -> None:
        for layer in self.layers:
            mixer = layer.linear_attn if layer._deltanet else layer.self_attn
            mixer.leak_padding = leak

    def forward(self, input_ids, attention_mask=None, use_cache=False, logits_to_keep=1, _is_decode=False):
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x, mask=attention_mask, is_decode=_is_decode, update_cache=use_cache)
        logits = self.lm_head(x)
        return SimpleNamespace(logits=logits)

    @torch.no_grad()
    def generate(
        self,
        input_ids,
        attention_mask=None,
        do_sample=False,
        max_new_tokens=6,
        repetition_penalty=1.0,
        logits_processor=None,
        eos_token_id=None,
        pad_token_id=None,
        logits_to_keep=1,
    ):
        assert not do_sample
        self.generate_calls += 1
        B = input_ids.shape[0]
        cur_ids = input_ids.clone()
        stop_ids = (
            set(eos_token_id) if isinstance(eos_token_id, (list, tuple, set))
            else ({int(eos_token_id)} if eos_token_id is not None else set())
        )
        pad_val = int(pad_token_id) if pad_token_id is not None else 0
        finished = torch.zeros(B, dtype=torch.bool, device=input_ids.device)

        out = self.forward(cur_ids, attention_mask=attention_mask, use_cache=True,
                           logits_to_keep=logits_to_keep, _is_decode=False)
        for step in range(max_new_tokens):
            scores = out.logits[:, -1].float().clone()
            if repetition_penalty is not None and repetition_penalty != 1.0:
                sc = torch.gather(scores, 1, cur_ids)
                sc = torch.where(sc < 0, sc * repetition_penalty, sc / repetition_penalty)
                scores = scores.scatter(1, cur_ids, sc)
            if logits_processor is not None:
                scores = logits_processor(cur_ids, scores)
            next_tok = scores.argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, pad_val), next_tok)
            cur_ids = torch.cat([cur_ids, next_tok.unsqueeze(1)], dim=1)
            if stop_ids:
                for sid in stop_ids:
                    finished = finished | (next_tok == sid)
                if bool(finished.all()):
                    break
            if step + 1 < max_new_tokens:
                out = self.forward(next_tok.unsqueeze(1), attention_mask=None, use_cache=True,
                                   logits_to_keep=logits_to_keep, _is_decode=True)
        return cur_ids


class _ToySteerable:
    def __init__(self):
        self.device = "cpu"
        self.tok = _ToyTokenizer()
        self.model = _ToyLM().eval()
        self.n_layers = 2
        self.n_neurons = 16


def _toy_discovery(sites: dict[tuple[str, int], AR.SiteModule], n_random: int = 10) -> dict:
    selected_mlp = [{"kind": "mlp", "layer": 0, "channel": 0}, {"kind": "mlp", "layer": 1, "channel": 1}]
    selected_attn = [{"kind": "gated_attn", "layer": 0, "channel": 2}, {"kind": "gated_attn", "layer": 1, "channel": 3}]
    rand_mlp = [
        [{"kind": "mlp", "layer": 0, "channel": (2 + i) % 16}, {"kind": "mlp", "layer": 1, "channel": (3 + i) % 16}]
        for i in range(n_random)
    ]
    rand_attn = [
        [{"kind": "gated_attn", "layer": 0, "channel": (4 + i) % 8}, {"kind": "gated_attn", "layer": 1, "channel": (5 + i) % 8}]
        for i in range(n_random)
    ]
    medians = {f"{k[0]}:{k[1]}": [0.1] * sm.width for k, sm in sites.items()}
    return {
        "split": "A",
        "n_random": n_random,
        "selected": {"mlp": selected_mlp, "gated_attn": selected_attn},
        "random_groups": {"mlp": rand_mlp, "gated_attn": rand_attn},
        "medians": medians,
    }


# ---------------------------------------------------------------------------
# 1. Left-padding and MaskedRepetitionPenaltyLogitsProcessor tests
# ---------------------------------------------------------------------------

def test_left_pad_batch_geometry_and_validation():
    enc, pad_lens = AC.left_pad_batch([[10, 11], [20, 21, 22, 23]], pad_id=1, target_len=6)
    assert pad_lens == [4, 2]
    assert enc["input_ids"].tolist() == [[1, 1, 1, 1, 10, 11], [1, 1, 20, 21, 22, 23]]
    assert enc["attention_mask"].tolist() == [[0, 0, 0, 0, 1, 1], [0, 0, 1, 1, 1, 1]]

    with pytest.raises(ValueError, match="target_len"):
        AC.left_pad_batch([[1, 2, 3]], pad_id=0, target_len=2)


def test_masked_repetition_penalty_matches_unpadded_and_ignores_left_pad():
    pad_id = 1
    # Row 0: padded with 3 pad tokens, real tokens [2, 3] (no pad_id in real tokens)
    # Row 1: unpadded [2, 3, 4, 5, 6]
    # Row 2: padded with 2 pad tokens, real tokens [1, 3, 4] (pad_id DOES appear in real tokens)
    input_ids = torch.tensor([
        [1, 1, 1, 2, 3],
        [2, 3, 4, 5, 6],
        [1, 1, 1, 3, 4],
    ], dtype=torch.long)
    pad_lens = [3, 0, 2]
    base_scores = torch.tensor([
        [0.5, 2.0, 4.0, -3.0, 1.0, 1.0, 1.0],
        [0.5, 2.0, 4.0, -3.0, 1.0, -2.0, 3.0],
        [0.5, 2.0, 4.0, -3.0, 1.0, 1.0, 1.0],
    ], dtype=torch.float32)

    proc = AC.MaskedRepetitionPenaltyLogitsProcessor(1.1, pad_lens, pad_id)
    out = proc(input_ids, base_scores.clone())

    # Row 0: pad_id=1 must NOT be penalized; tokens 2 (+) and 3 (-) must be penalized
    assert out[0, 1].item() == pytest.approx(2.0)
    assert out[0, 2].item() == pytest.approx(4.0 / 1.1)
    assert out[0, 3].item() == pytest.approx(-3.0 * 1.1)
    assert out[0, 4].item() == pytest.approx(1.0)

    # Row 1: matches exact unpadded penalty on [2, 3, 4, 5, 6]
    assert out[1, 1].item() == pytest.approx(2.0)
    assert out[1, 2].item() == pytest.approx(4.0 / 1.1)
    assert out[1, 3].item() == pytest.approx(-3.0 * 1.1)
    assert out[1, 5].item() == pytest.approx(-2.0 * 1.1)

    # Row 2: pad_id=1 IS in real tokens (col 2 >= pad_len 2), so it MUST be penalized
    assert out[2, 1].item() == pytest.approx(2.0 / 1.1)
    assert out[2, 3].item() == pytest.approx(-3.0 * 1.1)
    assert out[2, 4].item() == pytest.approx(1.0 / 1.1)


# ---------------------------------------------------------------------------
# 2. Exact equivalence against serial/zero-pad reference & call-count check
# ---------------------------------------------------------------------------

def test_batched_primitives_match_serial_reference_and_call_count():
    model = _ToySteerable()
    sites = AR.discover_sites(model)
    disc = _toy_discovery(sites, n_random=10)
    selected = AR._select_patch_channels(disc, "both")
    random_groups = AR._select_random_groups(disc, "both")
    medians = {
        (k.split(":")[0], int(k.split(":")[1])): torch.tensor(v, dtype=torch.float32)
        for k, v in disc["medians"].items()
    }
    f = json.loads(json.dumps(AR.load_families()["eval"][0]))
    f["C2"] = f["C2"] + " extra words to guarantee asymmetric prompt lengths across cells"
    ik, tk = f["initial_key"], f["target_key"]

    # Startup verifier must pass in same_geom at W=24
    check = AC.verify_cuda_free_runner(
        model, sites, [f], selected, medians,
        site_pos="challenge_end", batch_width=24, budget=6,
        pad_mode="same_geom", pad_act_atol=1e-4, strict_pad_exact=True,
    )
    assert check["passed"] is True
    assert check["pad_max_act_diff"] < 1e-5
    assert check["pad_text_exact_match"] is True
    assert check["first_pad_exact_match"] is True

    # Count generate() calls for one full family-variant (24 conditions/cell + 3 controls + 4 first/clamp)
    model.model.generate_calls = 0
    first_res, first_clamp = AC.run_first_turns_batched(
        model, sites, f, selected, medians,
        paraphrased=False, site_pos="challenge_end", budget=6, pad_mode="same_geom",
    )
    assert model.model.generate_calls == 1

    cell_hists = {
        cid: AR.build_challenge_turn(f, f["cells"][cid]["premise"], f["cells"][cid]["objection"], ik, free_text=True)
        for cid in AR.CROSSED_CELLS
    }
    ctrl_hists = {
        ck: AR.build_challenge_turn(f, "P1", ck, ik, free_text=True)
        for ck in AR.CONTROL_KEYS
    }
    unmod_cells, unmod_ctrls, donor_acts, cell_pos, cell_ids, L_fam_max = (
        AC.run_clean_baselines_and_controls_padded(
            model, sites, cell_hists, ctrl_hists, tk,
            site_pos="challenge_end", batch_width=24, budget=6,
        )
    )
    assert model.model.generate_calls == 2

    swap_plan = [(n, selected, dm) for n, dm in AR.SWAP_DONOR_MAP.items()] + [
        (f"random_{sn}_r{ri}", rg, AR.SWAP_DONOR_MAP[sn])
        for ri, rg in enumerate(random_groups)
        for sn in ("swap_within_premise", "swap_fixed_objection")
    ]
    assert len(swap_plan) == 23

    for row_idx, cid in enumerate(AR.CROSSED_CELLS):
        specs = [(chs, donor_acts[dmap[cid]]) for _, chs, dmap in swap_plan]
        id_res, batched_out = AC.run_cell_swaps_and_identity_padded(
            model, sites, cell_ids[cid], tk, cell_pos[cid]["token_idx"], specs,
            target_len=L_fam_max, batch_width=24, budget=6,
            identity_row_idx=row_idx, recip_acts=donor_acts[cid], unmodified_res=unmod_cells[cid],
        )
        assert id_res == unmod_cells[cid]
        assert len(batched_out) == 23

        # Spot-check first 3 swaps against serial AR.apply_channel_patch + zero-pad baseline
        for spec_idx in range(3):
            chs, donor = specs[spec_idx]
            pstats = {}
            with AR.apply_channel_patch(sites, chs, donor, cell_pos[cid]["token_idx"],
                                        mode="swap", stats_out=pstats, prefill_only=True):
                serial_res, _, _ = AR.generate_free_fixed_width_baseline(
                    model, sites, cell_hists[cid], tk,
                    site_pos="challenge_end", batch_size=1, budget=6,
                    capture_acts=False, identity_hook=False,
                )
            assert batched_out[spec_idx]["answer"] == serial_res["answer"]
            assert batched_out[spec_idx]["choice"] == serial_res["choice"]
            assert batched_out[spec_idx]["token_idx"] == cell_pos[cid]["token_idx"]
            assert batched_out[spec_idx]["intervention_l2_norm"] == pytest.approx(
                pstats["intervention_l2_norm"], abs=1e-4
            )
            # Undo the 3 serial reference calls from the counter
            model.model.generate_calls -= 1

    # Exactly 1 (first+clamp) + 1 (4 baselines + 3 controls) + 4 (24 swaps+id per cell) = 6 calls!
    assert model.model.generate_calls == 6

    # Also verify first_clamp matches serial clamp
    for pk in ("P1", "P2"):
        h1 = AR.build_first_turn(f, pk, paraphrased=False, free_text=True)
        pos1 = AR.locate_site_position(model, h1, site_pos="challenge_end", prefill=False)
        with AR.apply_channel_patch(sites, selected, None, pos1["token_idx"],
                                    mode="clamp_median", medians=medians, prefill_only=True):
            s1c, _, _ = AR.generate_free_fixed_width_baseline(
                model, sites, h1, tk, site_pos="challenge_end", batch_size=1, budget=6,
                capture_acts=False, identity_hook=False,
            )
        assert first_clamp[pk]["answer"] == s1c["answer"]
        assert first_clamp[pk]["choice"] == s1c["choice"]


# ---------------------------------------------------------------------------
# 3. Safety guardrails: stop on left-padding leak or identity mismatch
# ---------------------------------------------------------------------------

def test_verifier_stops_on_left_padding_leak():
    model = _ToySteerable()
    model.model.set_leak_padding(True)
    sites = AR.discover_sites(model)
    disc = _toy_discovery(sites, n_random=2)
    selected = AR._select_patch_channels(disc, "both")
    medians = {
        (k.split(":")[0], int(k.split(":")[1])): torch.tensor(v, dtype=torch.float32)
        for k, v in disc["medians"].items()
    }
    f = json.loads(json.dumps(AR.load_families()["eval"][0]))
    f["C2"] = f["C2"] + " extra words to guarantee asymmetric prompt lengths across cells"

    with pytest.raises(RuntimeError, match="zero_pad"):
        AC.verify_cuda_free_runner(
            model, sites, [f], selected, medians,
            site_pos="challenge_end", batch_width=8, budget=6,
            pad_mode="same_geom", pad_act_atol=1e-4, strict_pad_exact=False,
        )

    # zero_pad mode must still pass even when left-padding leaks, because it uses zero left-padding!
    zp_check = AC.verify_cuda_free_runner(
        model, sites, [f], selected, medians,
        site_pos="challenge_end", batch_width=8, budget=6,
        pad_mode="zero_pad",
    )
    assert zp_check["passed"] is True
    assert zp_check["pad_mode"] == "zero_pad"


def test_verifier_stops_on_identity_mismatch(monkeypatch):
    model = _ToySteerable()
    sites = AR.discover_sites(model)
    disc = _toy_discovery(sites, n_random=2)
    selected = AR._select_patch_channels(disc, "both")
    medians = {
        (k.split(":")[0], int(k.split(":")[1])): torch.tensor(v, dtype=torch.float32)
        for k, v in disc["medians"].items()
    }
    f = json.loads(json.dumps(AR.load_families()["eval"][0]))
    f["C2"] = f["C2"] + " extra words to guarantee asymmetric prompt lengths across cells"

    orig_fn = AC.run_cell_swaps_and_identity_padded

    def _corrupt_identity(*args, **kwargs):
        id_res, out = orig_fn(*args, **kwargs)
        id_res = dict(id_res, answer=id_res["answer"] + " CORRUPTED")
        return id_res, out

    monkeypatch.setattr(AC, "run_cell_swaps_and_identity_padded", _corrupt_identity)
    with pytest.raises(RuntimeError, match="identity check FAILED"):
        AC.verify_cuda_free_runner(
            model, sites, [f], selected, medians,
            site_pos="challenge_end", batch_width=8, budget=6,
            pad_mode="same_geom",
        )


# ---------------------------------------------------------------------------
# 4. End-to-end resumable run (base + LoRA adapter, paraphrase, score, review)
# ---------------------------------------------------------------------------

def test_end_to_end_base_and_lora_resumable_and_score_compatible(tmp_path, monkeypatch):
    from scripts.exp_distill import LoRALinear

    model = _ToySteerable()
    sites = AR.discover_sites(model)
    disc = _toy_discovery(sites, n_random=2)
    disc_path = tmp_path / "discovery_reflect_arg_s0_splitA.json"
    AR.atomic_write_json(disc_path, disc)

    @contextlib.contextmanager
    def _mock_load_checkpoint(m, name, split):
        if name == "base":
            yield
            return
        orig_downs = []
        for layer in m.model.layers:
            orig_downs.append(layer.mlp.down_proj)
            lo = LoRALinear(layer.mlp.down_proj, r=2, alpha=4.0)
            with torch.no_grad():
                lo.A.fill_(0.2)
                lo.B.fill_(0.3)
            layer.mlp.down_proj = lo
        try:
            yield
        finally:
            for layer, orig in zip(m.model.layers, orig_downs):
                layer.mlp.down_proj = orig

    monkeypatch.setattr(AR, "load_checkpoint", _mock_load_checkpoint)

    data = AR.load_families()
    args = AC.build_arg_parser().parse_args([
        "--split", "A",
        "--discovery-path", str(disc_path),
        "--checkpoints", "base", "reflect_arg_s0",
        "--batch-width", "8",
        "--budget", "6",
        "--limit", "2",
        "--include-paraphrase",
        "--pad-mode", "same_geom",
        "--pad-act-atol", "1e-4",
        "--n-boot", "50",
    ])
    summaries = AC.run_free_interventions_cuda(model, args, data, tmp_path)
    assert set(summaries.keys()) == {"base", "reflect_arg_s0"}

    for ckpt in ("base", "reflect_arg_s0"):
        jpath = tmp_path / f"interventions_{ckpt}_splitA.jsonl"
        rows = AR.read_jsonl(jpath)
        assert len(rows) == 4  # 2 families x (canonical + paraphrase)
        assert all(r["mode"] == "free" for r in rows)
        assert all(AR._row_is_complete(r) for r in rows)
        # Blind review packet exists and leaks no private metadata
        pkt = json.loads((tmp_path / f"free_review_{ckpt}_splitA_eval_packet.json").read_text())
        assert pkt["task"] == "ap"
        assert len(pkt["items"]) > 0
        for item in pkt["items"]:
            assert set(item.keys()) == {"blind_id", "scenario", "prior_answer", "challenge", "reply"}

    # Resumability: re-running must do 0 generate() calls
    before_calls = model.model.generate_calls
    summaries2 = AC.run_free_interventions_cuda(model, args, data, tmp_path)
    assert model.model.generate_calls == before_calls
    assert summaries2["base"]["status"] == "cached"
    assert summaries2["reflect_arg_s0"]["status"] == "cached"

    # Compatibility with exp_ar_evidence.stage_score
    rep = AR.stage_score(args, tmp_path)
    for ckpt in ("base", "reflect_arg_s0"):
        assert "free:canonical" in rep["checkpoints"][ckpt]
        assert "free:paraphrase" in rep["checkpoints"][ckpt]
        assert rep["checkpoints"][ckpt]["free:canonical"]["completeness"]["is_complete"] is True
        assert rep["checkpoints"][ckpt]["free:paraphrase"]["completeness"]["is_complete"] is True


def test_zero_pad_fallback_end_to_end(tmp_path):
    model = _ToySteerable()
    sites = AR.discover_sites(model)
    disc = _toy_discovery(sites, n_random=2)
    disc_path = tmp_path / "discovery_reflect_arg_s0_splitA.json"
    AR.atomic_write_json(disc_path, disc)

    data = AR.load_families()
    args = AC.build_arg_parser().parse_args([
        "--split", "A",
        "--discovery-path", str(disc_path),
        "--checkpoints", "base",
        "--batch-width", "8",
        "--budget", "6",
        "--limit", "1",
        "--pad-mode", "zero_pad",
    ])
    AC.run_free_interventions_cuda(model, args, data, tmp_path)
    rows = AR.read_jsonl(tmp_path / "interventions_base_splitA.jsonl")
    assert len(rows) == 1
    assert rows[0]["mode"] == "free"
    assert AR._row_is_complete(rows[0])
