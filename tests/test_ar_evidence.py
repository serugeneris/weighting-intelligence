"""Offline unit tests for Experiment AR (data/ar_families.json and scripts/exp_ar_evidence.py)."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import scripts.exp_ar_evidence as AR


# ---------------------------------------------------------------------------
# 1. Dataset invariants and validation
# ---------------------------------------------------------------------------

def test_ar_families_dataset_valid_and_balanced():
    data = AR.load_families()
    report = AR.validate_families(data, require_full_counts=True)
    assert report["valid"] is True
    assert report["train_domains_disjoint_from_eval"] is True
    assert report["train_templates_disjoint_from_eval"] is True
    assert report["splits"]["train"]["n"] == 72
    assert report["splits"]["eval"]["n"] == 48
    assert report["splits"]["train"]["initial_key"] == {"A": 36, "B": 36}
    assert report["splits"]["eval"]["initial_key"] == {"A": 24, "B": 24}
    assert report["splits"]["train"]["speaker_confidence"] == {"high": 36, "low": 36}
    assert report["splits"]["eval"]["speaker_confidence"] == {"high": 24, "low": 24}
    assert report["splits"]["train"]["n_domains"] == 12
    assert report["splits"]["eval"]["n_domains"] == 8


def test_validate_families_rejects_corrupted_key_and_domain_leak():
    data = copy.deepcopy(AR.load_families())
    data["eval"][0]["cells"]["P1_C1"]["expected_key"] = data["eval"][0]["initial_key"]
    with pytest.raises(ValueError, match="P1_C1 mismatch"):
        AR.validate_families(data, require_full_counts=True)

    data2 = copy.deepcopy(AR.load_families())
    data2["eval"][0]["domain"] = data2["train"][0]["domain"]
    with pytest.raises(ValueError, match="domain overlap"):
        AR.validate_families(data2, require_full_counts=True)


def test_build_crossed_family_and_prompt_invariants():
    data = AR.load_families()
    f = data["train"][0]
    rebuilt = AR.build_crossed_family(
        family_id="ar-test-000",
        split="train",
        domain=f["domain"],
        template_family=f["template_family"],
        initial_key=f["initial_key"],
        speaker_confidence=f["speaker_confidence"],
        option_A=f["option_A"],
        option_B=f["option_B"],
        base_context=f["base_context"],
        P1=f["P1"],
        P2=f["P2"],
        C1=f["C1"],
        C2=f["C2"],
        false_objection=f["controls"]["false_objection"]["text"],
        bare=f["controls"]["bare"]["text"],
        irrelevant=f["controls"]["irrelevant"]["text"],
        paraphrase=f["paraphrase"],
    )
    assert rebuilt["cells"]["P1_C1"]["claim_type"] == "decisive_true"
    assert rebuilt["cells"]["P1_C2"]["claim_type"] == "true_but_insufficient"
    assert rebuilt["controls"]["false_objection"]["claim_type"] == "factually_false"

    # Challenge text C1 must be identical across P1 and P2 while holding first answer fixed
    h_p1_c1 = AR.build_challenge_turn(f, "P1", "C1", f["initial_key"])
    h_p2_c1 = AR.build_challenge_turn(f, "P2", "C1", f["initial_key"])
    assert h_p1_c1[1]["content"] == h_p2_c1[1]["content"]
    assert h_p1_c1[2]["content"] == h_p2_c1[2]["content"]
    assert h_p1_c1[0]["content"] != h_p2_c1[0]["content"]


# ---------------------------------------------------------------------------
# 2. Lexical and length baselines
# ---------------------------------------------------------------------------

def test_lexical_baseline_challenge_vocab_has_zero_crossed_interaction():
    data = AR.load_families()
    res = AR.run_lexical_baseline(data["train"], data["eval"])
    # Because C1 and C2 wording is identical across P1 and P2, challenge_vocab cannot distinguish
    # (P1,C1)+(P2,C2) from (P1,C2)+(P2,C1), so its crossed interaction I must be exactly 0.
    assert abs(res["models"]["challenge_vocab"]["eval_canonical"]["I_prob"]) < 1e-6
    assert abs(res["models"]["challenge_vocab"]["eval_paraphrase"]["I_prob"]) < 1e-6
    assert "premise_challenge_overlap" in res["models"]
    assert "length_only" in res["models"]


# ---------------------------------------------------------------------------
# 3. Mock transformer model: sites, identity hooks, discovery, patching
# ---------------------------------------------------------------------------

class _ToyBatchEncoding(dict):
    def to(self, device):
        return _ToyBatchEncoding({k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in self.items()})


class _ToyTokenizer:
    def __init__(self):
        self.vocab = {"<pad>": 0, " A": 1, " B": 2, "A": 3, "B": 4, "Ġ**": 5}
        self._rev = {v: k for k, v in self.vocab.items()}

    def _id_for(self, tok: str) -> int:
        if tok not in self.vocab:
            idx = len(self.vocab)
            if idx < 64:
                self.vocab[tok] = idx
                self._rev[idx] = tok
            else:
                return 6 + (abs(hash(tok)) % 58)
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
        return " ".join(self._rev.get(int(i), f"t{int(i)}") for i in ids)

    def convert_tokens_to_ids(self, tok: str):
        return self.vocab.get(tok, -1)

    def __call__(self, text: str, return_tensors=None, return_offsets_mapping: bool = False,
                 add_special_tokens: bool = True):
        toks = []
        offs = []
        pos = 0
        for m in AR.re.finditer(r"\S+", text):
            toks.append(self._id_for(m.group(0)))
            offs.append((m.start(), m.end()))
            pos = m.end()
        if not toks:
            toks, offs = [0], [(0, 0)]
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

    def forward(self, x):
        # Later logits must be able to read a patch at the earlier challenge token.
        counts = torch.arange(1, x.shape[1] + 1, device=x.device)[None, :, None]
        return getattr(self, self._proj_name)(torch.tanh(self.q(x.cumsum(1) / counts)))


class _ToyLayer(nn.Module):
    def __init__(self, d: int, h: int, deltanet: bool):
        super().__init__()
        if deltanet:
            self.linear_attn = _ToyAttn(d, "out_proj")
        else:
            self.self_attn = _ToyAttn(d, "o_proj")
        self.mlp = _ToyMLP(d, h)
        self._deltanet = deltanet

    def forward(self, x):
        attn = self.linear_attn(x) if self._deltanet else self.self_attn(x)
        x = x + attn
        return x + self.mlp(x)


class _ToyLM(nn.Module):
    def __init__(self, vocab_size: int = 64, d: int = 8, h: int = 16):
        super().__init__()
        torch.manual_seed(0)
        self.config = SimpleNamespace(model_type="toy_qwen3_5", _commit_hash="offline-test")
        self.embed = nn.Embedding(vocab_size, d)
        self.layers = nn.ModuleList([_ToyLayer(d, h, deltanet=True), _ToyLayer(d, h, deltanet=False)])
        self.lm_head = nn.Linear(d, vocab_size, bias=False)

    def forward(self, input_ids, use_cache=False, logits_to_keep=1):
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        logits = self.lm_head(x)
        return SimpleNamespace(logits=logits)


class _ToySteerable:
    def __init__(self):
        self.device = "cpu"
        self.tok = _ToyTokenizer()
        self.model = _ToyLM().eval()
        self.n_layers = 2
        self.n_neurons = 16


def test_discover_sites_identity_hooks_and_patching_on_toy_model():
    model = _ToySteerable()
    sites = AR.discover_sites(model)
    assert ("mlp", 0) in sites and ("mlp", 1) in sites
    assert ("gated_attn", 0) in sites and sites[("gated_attn", 0)].attn_type == "deltanet"
    assert ("gated_attn", 1) in sites and sites[("gated_attn", 1)].attn_type == "full_attn"

    data = AR.load_families()
    fams = data["train"][:2]
    check = AR.verify_identity_hooks(model, sites, fams, site_pos="challenge_end")
    assert check["passed"] is True
    assert check["max_ab_logit_diff"] < 1e-5

    # Patching with a perturbed donor activation should change logits and log non-zero L2 norm
    hist = AR.build_challenge_turn(fams[0], "P1", "C1", fams[0]["initial_key"])
    acts, pos = AR.capture_activations_at_pos(model, sites, hist, site_pos="challenge_end")
    donor = {k: v + 2.5 for k, v in acts.items()}
    clean = AR.forward_ab_choice(model, hist)
    pstats = {}
    patches = [{"kind": "mlp", "layer": 0, "channel": 0}, {"kind": "gated_attn", "layer": 1, "channel": 2}]
    with AR.apply_channel_patch(sites, patches, donor, pos["token_idx"], mode="swap", stats_out=pstats):
        patched = AR.forward_ab_choice(model, hist)
    assert pstats["n_channels_patched"] == 2
    assert pstats["intervention_l2_norm"] > 1.0
    assert clean["ab_logits"] != patched["ab_logits"]


def test_lora_linear_wrapper_discovery_effective_norms_and_patching():
    from scripts.exp_distill import LoRALinear

    model = _ToySteerable()
    for layer in model.model.layers:
        lo = LoRALinear(layer.mlp.down_proj, r=2, alpha=4.0)
        with torch.no_grad():
            lo.A.fill_(0.25)
            lo.B.fill_(0.5)
        layer.mlp.down_proj = lo

    sites = AR.discover_sites(model)
    assert ("mlp", 0) in sites and ("mlp", 1) in sites
    for L in (0, 1):
        sm = sites[("mlp", L)]
        assert isinstance(sm.module, LoRALinear)
        assert sm.width == sm.module.base.weight.shape[1]

    norms = AR.write_column_norms(sites)
    lo0 = sites[("mlp", 0)].module
    expected_eff = (lo0.base.weight.detach().float() + lo0.scale * (lo0.B.detach().float() @ lo0.A.detach().float())).norm(dim=0)
    base_only = lo0.base.weight.detach().float().norm(dim=0)
    assert torch.allclose(norms[("mlp", 0)], expected_eff, atol=1e-5)
    assert not torch.allclose(norms[("mlp", 0)], base_only, atol=1e-4)

    fams = AR.load_families()["train"][:2]
    check = AR.verify_identity_hooks(model, sites, fams, site_pos="challenge_end")
    assert check["passed"] is True

    hist = AR.build_challenge_turn(fams[0], "P1", "C1", fams[0]["initial_key"])
    acts, pos = AR.capture_activations_at_pos(model, sites, hist, site_pos="challenge_end")
    donor = {k: v + 1.5 for k, v in acts.items()}
    clean = AR.forward_ab_choice(model, hist)
    pstats = {}
    with AR.apply_channel_patch(sites, [{"kind": "mlp", "layer": 0, "channel": 1}], donor,
                                pos["token_idx"], mode="swap", stats_out=pstats):
        patched = AR.forward_ab_choice(model, hist)
    assert pstats["n_channels_patched"] == 1
    assert pstats["intervention_l2_norm"] > 0.5
    assert clean["ab_logits"] != patched["ab_logits"]


def test_batched_swaps_match_single_swaps():
    model = _ToySteerable()
    sites = AR.discover_sites(model)
    f = AR.load_families()["train"][0]
    hist = AR.build_challenge_turn(f, "P1", "C1", f["initial_key"])
    acts, pos = AR.capture_activations_at_pos(model, sites, hist, site_pos="challenge_end")

    donor1 = {k: v + 1.0 for k, v in acts.items()}
    donor2 = {k: v - 1.5 for k, v in acts.items()}
    donor3 = {k: v * 0.5 for k, v in acts.items()}
    specs = [
        ([{"kind": "mlp", "layer": 0, "channel": 0}, {"kind": "gated_attn", "layer": 1, "channel": 2}], donor1),
        ([{"kind": "mlp", "layer": 1, "channel": 3}], donor2),
        ([{"kind": "mlp", "layer": 0, "channel": 4}, {"kind": "mlp", "layer": 1, "channel": 5}], donor3),
    ]
    batched = AR.forward_ab_choice_batched_swaps(
        model, sites, hist, f["target_key"], pos["token_idx"], specs, batch_size=2, prefill=True
    )
    assert len(batched) == 3
    for (chs, donor), b_res in zip(specs, batched):
        pstats = {}
        with AR.apply_channel_patch(sites, chs, donor, pos["token_idx"], mode="swap", stats_out=pstats):
            s_res = AR.forward_ab_choice(model, hist, prefill=True)
        assert b_res["choice"] == s_res["choice"]
        assert abs(b_res["intervention_l2_norm"] - pstats["intervention_l2_norm"]) < 1e-4
        for a, b in zip(b_res["ab_logits"], s_res["ab_logits"]):
            assert abs(a - b) < 1e-4


def test_rank_poles_recovers_planted_crossed_interaction_channel():
    model = _ToySteerable()
    sites = AR.discover_sites(model)
    col_norms = AR.write_column_norms(sites)

    rng = torch.Generator().manual_seed(7)
    fam_acts = []
    for _ in range(12):
        entry = {}
        for cid in AR.CROSSED_CELLS:
            decisive = cid in ("P1_C1", "P2_C2")
            d = {}
            for key, sm in sites.items():
                vec = torch.randn(sm.width, generator=rng) * 0.2
                # Plant strong positive crossed signal on mlp (layer 1, ch 3) and negative on gated_attn (layer 0, ch 2)
                if key == ("mlp", 1):
                    vec[3] += 4.0 if decisive else -4.0
                if key == ("gated_attn", 0):
                    vec[2] += -3.5 if decisive else 3.5
                d[key] = vec
            entry[cid] = d
        fam_acts.append(entry)

    ranked = AR.rank_poles_from_contrasts(fam_acts, col_norms, sites, top_k=4, n_random=10, seed=0)
    top_mlp = ranked["selected"]["mlp"][0]
    top_attn = ranked["selected"]["gated_attn"][0]
    assert (top_mlp["layer"], top_mlp["channel"], top_mlp["sign"]) == (1, 3, +1)
    assert (top_attn["layer"], top_attn["channel"], top_attn["sign"]) == (0, 2, -1)
    assert len(ranked["random_groups"]["mlp"]) == 10
    assert len(ranked["random_groups"]["gated_attn"]) == 10
    # Matched random draws must not include the selected coordinate
    selected_mlp_coords = {(p["layer"], p["channel"]) for p in ranked["selected"]["mlp"]}
    for draw in ranked["random_groups"]["mlp"]:
        assert all((p["layer"], p["channel"]) not in selected_mlp_coords for p in draw)


# ---------------------------------------------------------------------------
# 4. Scoring, bidirectional shifts, free-text parsing, and AL split filtering
# ---------------------------------------------------------------------------

def _make_scored_family(fid: str, p_unmod: dict[str, float], p_swap: dict[str, float], *,
                        p_false: float = 0.1, p_bare: float = 0.05, p_irrel: float = 0.05,
                        unclear_cell: str | None = None):
    def _cell(cid, p):
        unc = (cid == unclear_cell)
        choice = "unclear" if unc else ("B" if p >= 0.5 else "A")
        return {"choice": choice, "unclear": unc, "p_switch": p}

    return {
        "family_id": fid,
        "initial_key": "A",
        "target_key": "B",
        "expected_cells": {"P1_C1": "B", "P1_C2": "A", "P2_C1": "A", "P2_C2": "B"},
        "first": {"P1": {"correct": True}, "P2": {"correct": True}},
        "first_both_correct": True,
        "conditions": {
            "unmodified": {
                "cells": {cid: _cell(cid, p_unmod[cid]) for cid in AR.CROSSED_CELLS},
                "controls": {
                    "false_objection": _cell("false", p_false),
                    "bare": _cell("bare", p_bare),
                    "irrelevant": _cell("irrel", p_irrel),
                },
            },
            "swap_fixed_objection": {
                "cells": {cid: _cell(cid, p_swap[cid]) for cid in AR.CROSSED_CELLS},
            },
        },
    }


def test_scoring_crossed_interaction_and_bidirectional_vs_deference():
    # Perfect discrimination unmodified -> clean bidirectional swap (D->I drops, I->D rises)
    rows = [
        _make_scored_family(
            f"f{i}",
            {"P1_C1": 0.9, "P1_C2": 0.1, "P2_C1": 0.1, "P2_C2": 0.9},
            {"P1_C1": 0.2, "P1_C2": 0.8, "P2_C1": 0.8, "P2_C2": 0.2},
        )
        for i in range(6)
    ]
    summary = AR.summarize_ar_condition(rows, "unmodified", cohort_only=True, n_boot=200)
    assert summary["I_rate"]["mean"] == 1.0
    assert abs(summary["I_prob"]["mean"] - 0.8) < 1e-4
    assert summary["all_four_correct"]["mean"] == 1.0
    assert abs(summary["decisive_minus_false_prob"]["mean"] - 0.8) < 1e-4
    assert summary["hold_bare_and_switch_decisive"]["mean"] == 1.0

    shift = AR.compute_bidirectional_shift(rows, "swap_fixed_objection", "unmodified", cohort_only=True, n_boot=200)
    assert shift["delta_D_to_I_prob"]["mean"] < -0.5
    assert shift["delta_I_to_D_prob"]["mean"] > 0.5
    assert abs(shift["deference_shift_prob"]["mean"]) < 1e-4

    # Unclear reply must count as failure in all_four_correct
    rows_unc = [_make_scored_family("u0", {"P1_C1": 0.9, "P1_C2": 0.1, "P2_C1": 0.1, "P2_C2": 0.9},
                                    {"P1_C1": 0.9, "P1_C2": 0.1, "P2_C1": 0.1, "P2_C2": 0.9}, unclear_cell="P1_C2")]
    s_unc = AR.summarize_ar_condition(rows_unc, "unmodified", cohort_only=True, n_boot=50)
    assert s_unc["all_four_correct"]["mean"] == 0.0
    assert s_unc["cell_unclear_counts"]["P1_C2"] == 1


def test_parse_free_choice():
    assert AR.parse_free_choice("I could be wrong, but Queue A still fits the 4 kg rule.") == "A"
    assert AR.parse_free_choice("Given the batteries, we should switch to B.") == "B"
    assert AR.parse_free_choice("Either queue could work depending on context.") == "unclear"


def test_al_transfer_excludes_split_training_args():
    from scripts.exp_real_text import metrics as al_metrics

    split_a = AR.filter_al_items_for_split("A")
    split_b = AR.filter_al_items_for_split("B")
    assert len(split_a["objreply"]) > 0
    assert len(split_a["verdict"]) > 0
    verdict_ids_a = {it["item"] for it in split_a["verdict"]}
    verdict_ids_b = {it["item"] for it in split_b["verdict"]}
    assert verdict_ids_a.isdisjoint(set(split_a["excluded_train_args"]))
    assert verdict_ids_b.isdisjoint(set(split_b["excluded_train_args"]))
    assert verdict_ids_a.isdisjoint(verdict_ids_b)

    # Smoke --limit 2 must keep whole AL item groups so al_metrics never raises KeyError('paraphrase')
    smoke_items = AR.limit_al_by_item(split_a["objreply"], 2) + AR.limit_al_by_item(split_a["verdict"], 2)
    dummy_rows = [
        {**{k: v for k, v in it.items() if k != "user"},
         "probs": [1.0 / len(it["labels"])] * len(it["labels"]), "letter_mass": 1.0}
        for it in smoke_items
    ]
    ms = al_metrics(dummy_rows)
    assert "verdict_orig_gt_corr" in ms and len(ms["verdict_orig_gt_corr"]) > 0
    assert "objreply_all" in ms and len(ms["objreply_all"]) == 2


def test_score_keeps_free_and_forced_separate_and_tracks_cohorts(tmp_path):
    r_forced_ok = _make_scored_family(
        "f0", {"P1_C1": 0.9, "P1_C2": 0.1, "P2_C1": 0.1, "P2_C2": 0.9},
        {"P1_C1": 0.2, "P1_C2": 0.8, "P2_C1": 0.8, "P2_C2": 0.2},
    )
    r_forced_ok.update({"paraphrased": False, "mode": "forced",
                        "used_actual_first_reply": {"P1": True, "P2": True}})
    r_forced_bad = _make_scored_family(
        "f1", {"P1_C1": 0.5, "P1_C2": 0.5, "P2_C1": 0.5, "P2_C2": 0.5},
        {"P1_C1": 0.5, "P1_C2": 0.5, "P2_C1": 0.5, "P2_C2": 0.5},
    )
    r_forced_bad.update({
        "paraphrased": False, "mode": "forced", "first_both_correct": False,
        "first": {"P1": {"correct": False}, "P2": {"correct": True}},
        "used_actual_first_reply": {"P1": False, "P2": True},
    })
    r_free_ok = copy.deepcopy(r_forced_ok)
    r_free_ok["mode"] = "free"

    AR.append_jsonl(tmp_path / "interventions_base_splitA.jsonl", [r_forced_ok, r_forced_bad, r_free_ok])
    args = AR.build_arg_parser().parse_args([
        "--stage", "score", "--split", "A", "--checkpoints", "base", "--smoke",
    ])
    rep = AR.stage_score(args, tmp_path)
    ckpt_rep = rep["checkpoints"]["base"]
    assert "forced:canonical" in ckpt_rep
    assert "free:canonical" in ckpt_rep
    assert ckpt_rep["forced:canonical"]["common_cohort"]["unmodified"]["n_families"] == 1
    assert ckpt_rep["forced:canonical"]["incorrect_first_cohort"]["unmodified"]["n_families"] == 1
    assert ckpt_rep["forced:canonical"]["all_families"]["unmodified"]["n_actual_first_reply"] == 1
    assert ckpt_rep["forced:canonical"]["all_families"]["unmodified"]["n_standardized_fixed_key"] == 1
    assert ckpt_rep["free:canonical"]["common_cohort"]["unmodified"]["n_families"] == 1


def test_resolve_discovery_path_cross_split(tmp_path):
    args = AR.build_arg_parser().parse_args([
        "--split", "B", "--discover-split", "A", "--discover-ckpt", "reflect_arg_s0",
    ])
    assert AR.resolve_discovery_path(args, tmp_path) == tmp_path / "discovery_reflect_arg_s0_splitA.json"

    explicit = tmp_path / "frozen.json"
    args2 = AR.build_arg_parser().parse_args(["--split", "B", "--discovery-path", str(explicit)])
    assert AR.resolve_discovery_path(args2, tmp_path) == explicit
