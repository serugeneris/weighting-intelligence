"""Unit tests for Experiment AS (scripts/exp_as_timing.py).

Pure-CPU tests using synthetic tensors and a lightweight toy decoder module; no model downloads,
no MPS/GPU, and no external API calls required.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from scripts import exp_as_timing as AS


# ---------------------------------------------------------------------------
# Lightweight toy model for TimingController hook tests
# ---------------------------------------------------------------------------

class ToyDownModel(nn.Module):
    """Minimal decoder-like module exposing down_proj with controllable pre-activations."""

    def __init__(self, d_model: int = 8, n_neurons: int = 24, vocab: int = 32):
        super().__init__()
        self.embed = nn.Embedding(vocab, d_model)
        self.up = nn.Linear(d_model, n_neurons, bias=False)
        self.down_proj = nn.Linear(n_neurons, d_model, bias=False)
        self.head = nn.Linear(d_model, vocab, bias=False)
        self._fixed_pre_act: torch.Tensor | None = None

    def set_fixed_pre_act(self, tensor: torch.Tensor | None) -> None:
        self._fixed_pre_act = tensor

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.embed(input_ids)
        pre = self._fixed_pre_act if self._fixed_pre_act is not None else self.up(h)
        out = self.down_proj(pre)
        return self.head(h + out)


# ---------------------------------------------------------------------------
# Thresholds & Five Rankings
# ---------------------------------------------------------------------------

def test_compute_tail_thresholds_p3_p97():
    torch.manual_seed(0)
    acts = torch.randn(500, 32)
    th = AS.compute_tail_thresholds(acts, low_q=0.03, high_q=0.97)
    assert set(th.keys()) == {"p3", "p97", "median", "n_tokens"}
    assert th["p3"].shape == (32,)
    assert th["p97"].shape == (32,)
    assert int(th["n_tokens"].item()) == 500
    assert (th["p3"] < th["median"]).all()
    assert (th["median"] < th["p97"]).all()


def test_all_five_rankings_distinct_k_oriented_and_energy_matched():
    torch.manual_seed(7)
    d_model, n_neurons, n_pairs, k = 32, 96, 12, 16
    p50 = 8.0
    W_down = torch.randn(d_model, n_neurons)
    diffmean = torch.randn(d_model)

    # 1. OMP
    omp_grp = AS.rank_omp(W_down, diffmean, p50=p50, layer=8, k=k, alpha=0.5)
    assert len(omp_grp.neurons) == k
    assert len(set(omp_grp.neurons)) == k
    target_energy_sq = float(omp_grp.meta["energy_sq"])
    assert target_energy_sq > 0

    # 2. Paired activation difference
    plain_mean = torch.randn(n_pairs, n_neurons) * 0.1
    philo_mean = plain_mean.clone()
    # Plant strong positive signal on neurons 0..7 and negative on 8..15
    philo_mean[:, 0:8] += 5.0
    philo_mean[:, 8:16] -= 5.0
    act_grp, act_t = AS.rank_act_diff(philo_mean, plain_mean, target_energy_sq, p50=p50, layer=8, k=k)
    assert set(act_grp.neurons) == set(range(16))
    for n, sg, side in zip(act_grp.neurons, act_grp.signs, act_grp.trigger_sides):
        expected_sg = 1 if n < 8 else -1
        assert sg == expected_sg
        assert side == ("pos" if expected_sg > 0 else "neg")
    act_energy = sum((dz * p50) ** 2 for dz in act_grp.doses)
    assert math.isclose(act_energy, target_energy_sq, rel_tol=1e-5)

    # 3. Positive tail contrast
    plain_pos = torch.full((n_pairs, n_neurons), 0.03)
    philo_pos = plain_pos.clone()
    philo_pos[:, 20:28] = 0.60   # higher pos tail in philo -> sign +1
    philo_pos[:, 28:36] = 0.00   # lower pos tail in philo -> sign -1
    pos_grp, pos_t = AS.rank_tail_contrast(philo_pos, plain_pos, "pos", target_energy_sq, p50=p50, layer=8, k=k)
    assert set(pos_grp.neurons) == set(range(20, 36))
    assert all(s == "pos" for s in pos_grp.trigger_sides)
    for n, sg in zip(pos_grp.neurons, pos_grp.signs):
        assert sg == (1 if n < 28 else -1)

    # 4. Negative tail contrast (higher negative tail in philo => push -1!)
    plain_neg = torch.full((n_pairs, n_neurons), 0.03)
    philo_neg = plain_neg.clone()
    philo_neg[:, 40:48] = 0.60   # higher neg tail in philo -> sign -1
    philo_neg[:, 48:56] = 0.00   # lower neg tail in philo -> sign +1
    neg_grp, neg_t = AS.rank_tail_contrast(philo_neg, plain_neg, "neg", target_energy_sq, p50=p50, layer=8, k=k)
    assert set(neg_grp.neurons) == set(range(40, 56))
    assert all(s == "neg" for s in neg_grp.trigger_sides)
    for n, sg in zip(neg_grp.neurons, neg_grp.signs):
        assert sg == (-1 if n < 48 else 1)

    # 5. Screening before causal LOO rerank
    pool = AS.build_loo_screen_pool(W_down, diffmean, omp_grp.neurons, act_t, pos_t, neg_t, screen_k=40)
    assert len(pool) == 40
    assert len(set(pool)) == 40
    # Top neurons from OMP should be represented in the screened pool.
    assert any(n in pool for n in omp_grp.neurons)

    # Synthetic LOO effects: plant strongest causal effects on the first 16 pooled neurons.
    loo_effects = torch.randn(n_pairs, len(pool)) * 0.01
    loo_effects[:, :16] += 2.0
    mean_diff = (philo_mean - plain_mean).mean(dim=0)
    loo_grp = AS.select_loo_group(pool, loo_effects, mean_diff, target_energy_sq, p50=p50, layer=8, k=k)
    assert set(loo_grp.neurons) == set(pool[:16])
    assert len(set(loo_grp.neurons)) == k
    loo_energy = sum((dz * p50) ** 2 for dz in loo_grp.doses)
    assert math.isclose(loo_energy, target_energy_sq, rel_tol=1e-5)


def test_matched_random_draws_10():
    grp = AS.NeuronGroup(
        name="test_grp", ranking="omp", layer=8,
        neurons=list(range(16)),
        doses=[0.2 * (1 if i % 2 == 0 else -1) for i in range(16)],
        signs=[1 if i % 2 == 0 else -1 for i in range(16)],
        trigger_sides=["pos" if i % 2 == 0 else "neg" for i in range(16)],
    )
    draws = AS.make_matched_random_groups(grp, n_neurons=200, n_draws=10, seed=42)
    assert len(draws) == 10
    for d in draws:
        assert d.layer == 8
        assert len(set(d.neurons)) == 16
        assert set(d.neurons).isdisjoint(set(grp.neurons))
        assert [round(abs(x), 6) for x in d.doses] == [round(abs(x), 6) for x in grp.doses]


# ---------------------------------------------------------------------------
# Permutation & Energy Verification
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("phase", ["all", "prefill", "decode"])
def test_permute_schedule_preserves_count_and_squared_write_norms(phase):
    torch.manual_seed(11)
    T, K, d_model = 20, 8, 16
    prompt_len = 9
    sched = (torch.rand(T, K) > 0.75).float()
    push_vecs = torch.randn(K, d_model)
    norms_sq = (push_vecs.norm(dim=-1) ** 2)

    perm = AS.permute_trigger_schedule(sched, prompt_len=prompt_len, phase=phase, seed=99)
    e_orig = AS.compute_schedule_energy(sched, norms_sq, push_vecs, prompt_len=prompt_len)
    e_perm = AS.compute_schedule_energy(perm, norms_sq, push_vecs, prompt_len=prompt_len)
    ver = AS.verify_energy_match(e_orig, e_perm, orig_len=T, actual_len=T)

    assert ver["exact_match"] is True
    assert ver["count_diff"] == 0
    assert math.isclose(ver["energy_ratio"], 1.0, rel_tol=1e-5)
    assert math.isclose(ver["vec_energy_ratio"], 1.0, rel_tol=1e-5)
    assert e_orig["per_neuron_counts"] == e_perm["per_neuron_counts"]

    if phase == "prefill":
        assert torch.equal(sched[prompt_len:], perm[prompt_len:])
    elif phase == "decode":
        assert torch.equal(sched[:prompt_len], perm[:prompt_len])


def test_verify_energy_match_detects_truncation_and_zero_trigger():
    norms_sq = torch.ones(4)
    push_vecs = torch.eye(4)
    sched = torch.tensor([
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ], dtype=torch.float32)
    e_full = AS.compute_schedule_energy(sched, norms_sq, push_vecs)
    e_trunc = AS.compute_schedule_energy(sched[:2], norms_sq, push_vecs)
    ver = AS.verify_energy_match(e_full, e_trunc, orig_len=4, actual_len=2)
    assert ver["truncated"] is True
    assert ver["extended"] is False
    assert ver["exact_match"] is False
    assert ver["count_diff"] == -2
    assert math.isclose(ver["energy_ratio"], 0.5, rel_tol=1e-5)

    # Zero-trigger case
    e_zero = AS.compute_schedule_energy(torch.zeros((4, 4)), norms_sq, push_vecs)
    ver_z = AS.verify_energy_match(e_zero, e_zero, orig_len=4, actual_len=4)
    assert ver_z["zero_trigger"] is True
    assert ver_z["exact_match"] is True


# ---------------------------------------------------------------------------
# TimingController Hook Engine (Identity, Prefill/Decode, Triggered, Permuted)
# ---------------------------------------------------------------------------

def test_timing_controller_identity_and_prefill_decode_phases():
    torch.manual_seed(3)
    model = ToyDownModel(d_model=8, n_neurons=24, vocab=32).eval()
    grp = AS.NeuronGroup(
        name="g", ranking="omp", layer=0,
        neurons=[0, 1, 2, 3], doses=[1.0, -1.0, 0.5, -0.5],
        signs=[1, -1, 1, -1], trigger_sides=["pos", "neg", "pos", "neg"],
    )
    push_vecs, norms_sq = AS.build_push_tensors(model.down_proj.weight, p50=2.0, group=grp)

    prefill_ids = torch.tensor([[1, 2, 3, 4]])
    decode_id = torch.tensor([[5]])

    with torch.no_grad():
        base_pre = model(prefill_ids)
        base_dec = model(decode_id)

        # Identity hook must match unsteered bit-for-bit.
        ctrl_id = AS.TimingController(model, model.down_proj, 0, mode="identity")
        ctrl_id.reset_batch([4], [0])
        with ctrl_id:
            id_pre = model(prefill_ids)
            id_dec = model(decode_id)
        assert torch.equal(base_pre, id_pre)
        assert torch.equal(base_dec, id_dec)

        # Prefill-only: changes prefill, leaves decode untouched.
        ctrl_pf = AS.TimingController(
            model, model.down_proj, 0, mode="continuous", phase="prefill",
            group=grp, push_vecs=push_vecs, unit_write_norms_sq=norms_sq,
        )
        ctrl_pf.reset_batch([4], [0])
        with ctrl_pf:
            pf_pre = model(prefill_ids)
            pf_dec = model(decode_id)
        assert not torch.allclose(base_pre, pf_pre)
        assert torch.equal(base_dec, pf_dec)

        # Decode-only: leaves prefill untouched, changes decode.
        ctrl_dc = AS.TimingController(
            model, model.down_proj, 0, mode="continuous", phase="decode",
            group=grp, push_vecs=push_vecs, unit_write_norms_sq=norms_sq,
        )
        ctrl_dc.reset_batch([4], [0])
        with ctrl_dc:
            dc_pre = model(prefill_ids)
            dc_dec = model(decode_id)
        assert torch.equal(base_pre, dc_pre)
        assert not torch.allclose(base_dec, dc_dec)


def test_timing_controller_triggered_batched_left_pad_eos_and_permuted_replay():
    torch.manual_seed(5)
    model = ToyDownModel(d_model=8, n_neurons=16, vocab=32).eval()
    grp = AS.NeuronGroup(
        name="g", ranking="pos_tail", layer=0,
        neurons=[0, 1], doses=[1.0, -1.0],
        signs=[1, -1], trigger_sides=["pos", "neg"],
    )
    push_vecs, norms_sq = AS.build_push_tensors(model.down_proj.weight, p50=2.0, group=grp)
    thresholds = {
        "p97": torch.full((16,), 1.0),
        "p3": torch.full((16,), -1.0),
    }

    # Batch of 2: item 0 has pad_len=1, prompt_len=2 (total T_pad=3); item 1 has pad_len=0, prompt_len=3.
    # Put huge trigger values in item 0's padding position (col 0) to verify padding is masked out!
    pre_act_prefill = torch.zeros(2, 3, 16)
    pre_act_prefill[0, 0, 0] = 99.0   # PADDING token -> must NOT trigger
    pre_act_prefill[0, 1, 0] = 2.0    # real token 0 -> triggers neuron 0 (pos > 1.0)
    pre_act_prefill[1, 2, 1] = -2.0   # real token 2 -> triggers neuron 1 (neg < -1.0)

    pre_act_dec1 = torch.zeros(2, 1, 16)
    pre_act_dec1[0, 0, 1] = -3.0      # triggers neuron 1 on decode step 1 for item 0
    pre_act_dec1[1, 0, 0] = 3.0       # item 1 will pass EOS token (id=31), so must NOT trigger!

    prefill_ids = torch.tensor([[0, 10, 11], [10, 11, 12]])
    dec1_ids = torch.tensor([[15], [31]])  # 31 is EOS for item 1

    with torch.no_grad():
        ctrl = AS.TimingController(
            model, model.down_proj, 0, mode="triggered", phase="all",
            group=grp, push_vecs=push_vecs, unit_write_norms_sq=norms_sq,
            thresholds=thresholds, stop_ids={31},
        )
        ctrl.reset_batch(prompt_lens=[2, 3], pad_lens=[1, 0])
        with ctrl:
            model.set_fixed_pre_act(pre_act_prefill)
            model(prefill_ids)
            model.set_fixed_pre_act(pre_act_dec1)
            model(dec1_ids)
        scheds = ctrl.get_schedules()
        model.set_fixed_pre_act(None)

    # Item 0: 2 prompt tokens + 1 active decode step = 3 rows; fired at (row 0, n0) and (row 2, n1).
    assert scheds[0].shape == (3, 2)
    assert torch.equal(scheds[0], torch.tensor([[1., 0.], [0., 0.], [0., 1.]]))
    # Item 1: 3 prompt tokens + 0 active decode steps (EOS) = 3 rows; fired at (row 2, n1).
    assert scheds[1].shape == (3, 2)
    assert torch.equal(scheds[1], torch.tensor([[0., 0.], [0., 0.], [0., 1.]]))

    # Now replay permuted schedules on the same lengths and verify exact energy preservation.
    perm_scheds = [
        AS.permute_trigger_schedule(scheds[0], prompt_len=2, phase="all", seed=7),
        AS.permute_trigger_schedule(scheds[1], prompt_len=3, phase="all", seed=8),
    ]
    with torch.no_grad():
        ctrl_p = AS.TimingController(
            model, model.down_proj, 0, mode="permuted", phase="all",
            group=grp, push_vecs=push_vecs, unit_write_norms_sq=norms_sq,
            stop_ids={31}, permuted_schedules=perm_scheds,
        )
        ctrl_p.reset_batch(prompt_lens=[2, 3], pad_lens=[1, 0], permuted_schedules=perm_scheds)
        with ctrl_p:
            model(prefill_ids)
            model(dec1_ids)
        rep_scheds = ctrl_p.get_schedules()

    for b in range(2):
        e_orig = AS.compute_schedule_energy(scheds[b], norms_sq, push_vecs)
        e_rep = AS.compute_schedule_energy(rep_scheds[b], norms_sq, push_vecs)
        ver = AS.verify_energy_match(e_orig, e_rep, orig_len=scheds[b].shape[0], actual_len=rep_scheds[b].shape[0])
        assert ver["exact_match"] is True


# ---------------------------------------------------------------------------
# Development Selection, Bootstrap, Stratification, and Report
# ---------------------------------------------------------------------------

def test_select_frozen_config_prefers_overlap_and_helpfulness():
    dev = {
        "omp_continuous_s1": {"name": "omp_continuous_s1", "ranking": "omp", "timing": "continuous",
                              "strength": 1.0, "philo": 2.5, "helpful": 3.5, "coherence": 7.0, "degen_rate": 0.0},
        "omp_triggered_s2": {"name": "omp_triggered_s2", "ranking": "omp", "timing": "triggered",
                             "strength": 2.0, "philo": 2.4, "helpful": 5.2, "coherence": 8.0, "degen_rate": 0.0},
        "loo_continuous_s1": {"name": "loo_continuous_s1", "ranking": "loo", "timing": "continuous",
                              "strength": 1.0, "philo": 2.6, "helpful": 3.8, "coherence": 7.2, "degen_rate": 0.0},
        "loo_triggered_s2": {"name": "loo_triggered_s2", "ranking": "loo", "timing": "triggered",
                             "strength": 2.0, "philo": 2.5, "helpful": 6.1, "coherence": 8.2, "degen_rate": 0.0},
    }
    sel = AS.select_frozen_config(dev, overlap_tol=0.25, min_philo=0.5)
    assert sel["ranking"] == "loo"
    assert sel["triggered_strength"] == 2.0
    assert sel["continuous_strength"] == 1.0
    assert sel["overlap_satisfied_on_dev"] is True


def test_build_report_from_claude_judge_schema_gate_and_stratification():
    # Construct claude_judge.py-compatible rows for 12 confirmation prompts.
    n = 12
    judge_rows = []
    confirm_meta = []
    for i in range(n):
        # Zero-trigger on i=0,1; increasing event rates on i=2..11
        rate = 0.0 if i < 2 else (i - 1) * 0.02
        judge_rows.append({"id": f"c{i}", "cfg": "loo_continuous", "kind": "continuous", "matches": None,
                           "i": i, "split": "confirm", "prompt": f"p{i}", "output": "o",
                           "philo": 3.0, "coherence": 7.0, "helpful": 4.0, "degenerate": False})
        judge_rows.append({"id": f"t{i}", "cfg": "loo_triggered", "kind": "triggered", "matches": None,
                           "i": i, "split": "confirm", "prompt": f"p{i}", "output": "o",
                           "philo": 2.9, "coherence": 8.0, "helpful": 6.0, "degenerate": False})
        judge_rows.append({"id": f"p{i}", "cfg": "loo_permuted_0", "kind": "permuted", "matches": "loo_triggered",
                           "i": i, "split": "confirm", "prompt": f"p{i}", "output": "o",
                           "philo": 2.85, "coherence": 7.2, "helpful": 4.5, "degenerate": False})
        judge_rows.append({"id": f"r{i}", "cfg": "loo_rand_trig_0", "kind": "random_triggered", "matches": "loo_triggered",
                           "i": i, "split": "confirm", "prompt": f"p{i}", "output": "o",
                           "philo": 0.2, "coherence": 8.5, "helpful": 7.5, "degenerate": False})

        confirm_meta.append({
            "cfg": "loo_triggered", "prompt_idx": i,
            "energy": {"zero_trigger": rate == 0.0, "trigger_count": int(rate * 100),
                       "event_rate": rate, "sum_sq_write_norm": rate * 50.0},
        })
        confirm_meta.append({
            "cfg": "loo_permuted_0", "prompt_idx": i,
            "energy": {"zero_trigger": rate == 0.0, "trigger_count": int(rate * 100),
                       "event_rate": rate, "sum_sq_write_norm": rate * 50.0},
            "energy_verification": {"truncated": i == 5, "extended": False, "exact_match": i != 5,
                                    "energy_ratio": 0.8 if i == 5 else 1.0, "energy_diff": -1.0 if i == 5 else 0.0},
        })

    frozen = {"selection": {"ranking": "loo"}}
    rep = AS.build_report(judge_rows, confirm_meta, tf_energy={"loo": {"all_exact_match": True}}, frozen=frozen, n_boot=500)

    assert rep["advancement_gate"]["advance"] is True
    assert rep["contrasts"]["triggered_vs_continuous"]["helpful"]["mean"] == pytest.approx(2.0)
    assert rep["contrasts"]["triggered_vs_permuted"]["helpful"]["mean"] == pytest.approx(1.5)
    assert rep["per_config"]["loo_permuted_0"]["free_gen_energy_verification"]["truncated_count"] == 1
    strata = rep["trigger_rate_stratification"]["vs_continuous"]
    assert strata["zero_trigger"]["n"] == 2
    assert strata["low_rate"]["n"] + strata["mid_rate"]["n"] + strata["high_rate"]["n"] == 10

    # If triggered philosophy drops by > 0.25, advancement gate must fail even with higher helpfulness!
    for r in judge_rows:
        if r["cfg"] == "loo_triggered":
            r["philo"] = 2.0  # Δphilo = -1.0 vs continuous
    rep_fail = AS.build_report(judge_rows, confirm_meta, frozen=frozen, n_boot=500)
    assert rep_fail["advancement_gate"]["advance"] is False


def test_stage_confirm_omp_distinct_frozen_continuous_and_reuses_existing_arms(tmp_path: Path, monkeypatch):
    omp_grp = AS.NeuronGroup(
        name="omp_L8_k16_a0.5", ranking="omp", layer=8,
        neurons=list(range(16)), doses=[0.4] * 16,
        signs=[1] * 16, trigger_sides=["pos"] * 16,
    )
    cont_grp = AS.scale_group(omp_grp, 0.5, suffix="_frozen_cont")
    trig_grp = AS.scale_group(omp_grp, 3.0, suffix="_frozen_trig")
    rand_cont = AS.make_matched_random_groups(cont_grp, n_neurons=64, n_draws=1, seed=42)
    rand_trig = AS.make_matched_random_groups(trig_grp, n_neurons=64, n_draws=1, seed=142)

    frozen = {
        "selection": {
            "ranking": "omp",
            "triggered_strength": 3.0,
            "continuous_strength": 0.5,
        },
        "omp_group": omp_grp.to_dict(),
        "selected_continuous_group": cont_grp.to_dict(),
        "selected_triggered_group": trig_grp.to_dict(),
        "random_continuous_groups": [g.to_dict() for g in rand_cont],
        "random_triggered_groups": [g.to_dict() for g in rand_trig],
        "n_random_draws": 1,
        "n_perm_draws": 1,
    }
    (tmp_path / "frozen_config.json").write_text(json.dumps(frozen))
    torch.save({"p3": torch.zeros(64), "p97": torch.ones(64)}, tmp_path / "thresholds_l8.pt")

    # Pre-populate confirm_gen.jsonl with all arms from an interrupted/collided run
    # (omp_continuous holds the Exp 0.2 reference; omp_selected_continuous is missing).
    prompts = json.loads((AS.ROOT / "data/confirm_prompts.json").read_text())[:2]
    existing_arms = [
        ("baseline", "baseline", None),
        ("diffmeans_l8_a0.5", "diffmeans", None),
        ("omp_continuous", "omp", None),
        ("omp_prefill_only", "prefill_only", None),
        ("omp_decode_only", "decode_only", None),
        ("omp_triggered", "triggered", None),
        ("omp_permuted_0", "permuted", "omp_triggered"),
        ("omp_rand_trig_0", "random_triggered", "omp_triggered"),
        ("omp_rand_cont_0", "random_continuous", "omp_continuous"),
    ]
    with (tmp_path / "confirm_gen.jsonl").open("w") as f:
        for name, kind, matches in existing_arms:
            f.write(json.dumps({
                "name": name, "kind": kind, "matches": matches,
                "prompts": prompts, "split": ["confirm", "confirm"],
                "outputs": [f"orig_{name}_0", f"orig_{name}_1"],
            }) + "\n")
    torch.save({
        "schedules": [torch.zeros((4, 16)), torch.zeros((4, 16))],
        "prompt_lens": [2, 2],
        "energies": [{"trigger_count": 0, "sum_sq_write_norm": 0.0, "sum_sq_vec_norm": 0.0}] * 2,
    }, tmp_path / "omp_triggered_schedules.pt")

    calls: list[dict] = []

    def fake_load(_s, _pairs):
        return {AS.L0: 10.0}, {AS.L0: torch.ones(8)}

    def fake_gen(_s, ps, mode, phase="all", group=None, **_kw):
        calls.append({
            "mode": mode,
            "phase": phase,
            "group_name": group.name if group else None,
            "doses": list(group.doses) if group else None,
        })
        outs = [f"gen_{mode}_{phase}_{i}" for i in range(len(ps))]
        metas = [{
            "prompt_idx": i,
            "prompt": ps[i],
            "prompt_len": 2,
            "gen_len": 2,
            "energy": {"n_tokens": 4, "trigger_count": 0, "sum_sq_write_norm": 0.0, "sum_sq_vec_norm": 0.0},
        } for i in range(len(ps))]
        scheds = [torch.zeros((4, 16)) for _ in ps]
        return outs, metas, scheds

    monkeypatch.setattr(AS, "load_p50_and_diffmeans", fake_load)
    monkeypatch.setattr(AS, "generate_with_timing", fake_gen)

    args = AS.parse_args(["--stage", "confirm", "--confirm-limit", "2", "--out-dir", str(tmp_path)])
    AS.stage_confirm(None, tmp_path, args)  # type: ignore[arg-type]

    # Only the missing frozen continuous arm should have been generated, at strength 0.5.
    assert len(calls) == 1
    assert calls[0]["mode"] == "continuous"
    assert calls[0]["phase"] == "all"
    assert calls[0]["doses"] == cont_grp.doses

    recs = [json.loads(l) for l in (tmp_path / "confirm_gen.jsonl").read_text().splitlines() if l.strip()]
    by_name = {r["name"]: r for r in recs}
    assert by_name["omp_continuous"]["kind"] == "omp"
    assert by_name["omp_continuous"]["outputs"] == ["orig_omp_continuous_0", "orig_omp_continuous_1"]
    assert by_name["omp_selected_continuous"]["kind"] == "continuous"
    assert by_name["omp_selected_continuous"]["pushes"] == cont_grp.push_list()
    assert by_name["omp_rand_cont_0"]["outputs"] == ["orig_omp_rand_cont_0_0", "orig_omp_rand_cont_0_1"]

    meta_rows = [json.loads(l) for l in (tmp_path / "confirm_meta.jsonl").read_text().splitlines() if l.strip()]
    assert [m["cfg"] for m in meta_rows] == ["omp_selected_continuous", "omp_selected_continuous"]


def test_build_report_omp_routes_selected_continuous_and_rejects_missing_primary_scores():
    n = 12
    judge_rows = []
    confirm_meta = []
    for i in range(n):
        rate = 0.0 if i < 2 else (i - 1) * 0.02
        # Exp 0.2 reference (strength 1.0): high philo, low helpful
        judge_rows.append({"id": f"ref{i}", "cfg": "omp_continuous", "kind": "omp", "matches": None,
                           "i": i, "split": "confirm", "prompt": f"p{i}", "output": "o",
                           "philo": 3.5, "coherence": 7.0, "helpful": 2.0, "degenerate": False})
        # Frozen selected continuous (strength 0.5): low philo, high helpful
        judge_rows.append({"id": f"sel{i}", "cfg": "omp_selected_continuous", "kind": "continuous", "matches": None,
                           "i": i, "split": "confirm", "prompt": f"p{i}", "output": "o",
                           "philo": 0.1, "coherence": 8.5, "helpful": 8.2, "degenerate": False})
        judge_rows.append({"id": f"t{i}", "cfg": "omp_triggered", "kind": "triggered", "matches": None,
                           "i": i, "split": "confirm", "prompt": f"p{i}", "output": "o",
                           "philo": 0.05, "coherence": 8.8, "helpful": 8.8, "degenerate": False})
        judge_rows.append({"id": f"p{i}", "cfg": "omp_permuted_0", "kind": "permuted", "matches": "omp_triggered",
                           "i": i, "split": "confirm", "prompt": f"p{i}", "output": "o",
                           "philo": 0.05, "coherence": 8.6, "helpful": 8.1, "degenerate": False})
        judge_rows.append({"id": f"d{i}", "cfg": "omp_decode_only", "kind": "decode_only", "matches": None,
                           "i": i, "split": "confirm", "prompt": f"p{i}", "output": "o",
                           "philo": 0.05, "coherence": 8.7, "helpful": 8.5, "degenerate": False})
        # Reused random continuous arm still has old matches="omp_continuous"
        judge_rows.append({"id": f"rc{i}", "cfg": "omp_rand_cont_0", "kind": "random_continuous",
                           "matches": "omp_continuous", "i": i, "split": "confirm", "prompt": f"p{i}", "output": "o",
                           "philo": 0.0, "coherence": 8.7, "helpful": 8.6, "degenerate": False})
        judge_rows.append({"id": f"rt{i}", "cfg": "omp_rand_trig_0", "kind": "random_triggered",
                           "matches": "omp_triggered", "i": i, "split": "confirm", "prompt": f"p{i}", "output": "o",
                           "philo": 0.0, "coherence": 8.7, "helpful": 8.7, "degenerate": False})

        confirm_meta.append({
            "cfg": "omp_triggered", "prompt_idx": i,
            "energy": {"zero_trigger": rate == 0.0, "trigger_count": int(rate * 100),
                       "event_rate": rate, "sum_sq_write_norm": rate * 50.0},
        })
        confirm_meta.append({
            "cfg": "omp_selected_continuous", "prompt_idx": i,
            "energy": {"zero_trigger": False, "trigger_count": 100,
                       "event_rate": 1.0, "sum_sq_write_norm": 20.0},
        })

    frozen = {"selection": {"ranking": "omp"}}
    rep = AS.build_report(judge_rows, confirm_meta, frozen=frozen, n_boot=300)

    assert rep["primary_arms"]["triggered"] == "omp_triggered"
    assert rep["primary_arms"]["continuous"] == "omp_selected_continuous"
    assert rep["primary_arms"]["omp_reference"] == "omp_continuous"
    assert rep["contrasts"]["triggered_vs_continuous"]["b"] == "omp_selected_continuous"
    assert rep["contrasts"]["triggered_vs_continuous"]["helpful"]["mean"] == pytest.approx(0.6)
    assert rep["contrasts"]["triggered_vs_continuous"]["philo"]["mean"] == pytest.approx(-0.05)
    assert rep["contrasts"]["triggered_vs_omp_continuous"]["b"] == "omp_continuous"
    assert rep["contrasts"]["triggered_vs_omp_continuous"]["helpful"]["mean"] == pytest.approx(6.8)
    assert rep["contrasts"]["decode_only_vs_continuous"]["b"] == "omp_selected_continuous"
    assert rep["contrasts"]["continuous_vs_random_continuous"]["a"] == "omp_selected_continuous"
    assert rep["contrasts"]["continuous_vs_random_continuous"]["b_group"] == ["omp_rand_cont_0"]
    assert rep["trigger_rate_stratification"]["vs_continuous"]["high_rate"]["delta_helpful_vs_ref"] == pytest.approx(0.6)
    assert rep["advancement_gate"]["advance"] is True

    # Missing primary continuous arm (even though omp_continuous exists) must be rejected.
    no_sel = [r for r in judge_rows if r["cfg"] != "omp_selected_continuous"]
    with pytest.raises(ValueError, match="omp_selected_continuous"):
        AS.build_report(no_sel, confirm_meta, frozen=frozen, n_boot=100)

    # Missing primary triggered arm must be rejected.
    no_trig = [r for r in judge_rows if r["cfg"] != "omp_triggered"]
    with pytest.raises(ValueError, match="omp_triggered"):
        AS.build_report(no_trig, confirm_meta, frozen=frozen, n_boot=100)

    # Partial scores for a primary arm must be rejected.
    partial_sel = [r for r in judge_rows if not (r["cfg"] == "omp_selected_continuous" and r["i"] == 0)]
    with pytest.raises(ValueError, match="omp_selected_continuous"):
        AS.build_report(partial_sel, confirm_meta, frozen=frozen, n_boot=100)

    # None score in a primary arm must be rejected.
    bad_score = [dict(r, helpful=None) if (r["cfg"] == "omp_triggered" and r["i"] == 1) else r for r in judge_rows]
    with pytest.raises(ValueError, match="helpful"):
        AS.build_report(bad_score, confirm_meta, frozen=frozen, n_boot=100)


def test_parse_args_smoke_and_all():
    a_smoke = AS.parse_args(["--stage", "all", "--smoke"])
    assert a_smoke.stage == ["verify", "rank", "tune", "freeze", "confirm"]
    assert a_smoke.limit_pairs == 4
    assert a_smoke.n_random_draws == 2
    assert a_smoke.out_dir.endswith("as_timing_smoke")

    a_full = AS.parse_args(["--stage", "confirm"])
    assert a_full.n_random_draws == 10
    assert a_full.max_new_tokens == 120
    assert a_full.out_dir.endswith("as_timing")
