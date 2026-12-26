"""Optimized CUDA runner for Experiment AR (`--mode free` ONLY).

Preserves all 96 eval family-variants (48 families x canonical/paraphrase), all 24
counterfactual/identity conditions per crossed cell, all 3 controls (false_objection,
bare, irrelevant), first-turn accuracy and median-clamp checks, LoRA adapters and base
checkpoints, resumable JSONL output, and blinded review packets.

Key design (default `--pad-mode same_geom`, `--batch-width 24`):
  1. Batch both first turns and both first-turn median clamps in 1 left-padded call (width 4).
  2. Batch all 4 clean crossed-cell baselines (with prefill activation capture) AND all 3
     controls in 1 left-padded call duplicate-padded to fixed width `W` (default 24) and
     family prompt length `L_fam_max`.
  3. Run each cell's 24 work items (1 identity + 23 swaps, bitwise-deduplicated) in 1 call
     at the EXACT same fixed geometry `(W, L_fam_max)`, with `identity` placed at the same
     row index as its clean baseline in step 2.
  4. Left-padding is masked out of `attention_mask` AND out of `repetition_penalty=1.1`
     via `MaskedRepetitionPenaltyLogitsProcessor` so `pad_token_id` is never spuriously
     penalized.
  5. Startup verification checks (a) exact identity & batched self-swap equality on all 4
     cells, and (b) left-padded vs zero-padded numerical/greedy equivalence before any
     family runs; every family cell also verifies `identity == unmodified` and stops
     immediately on any mismatch.
  6. `--pad-mode zero_pad` disables left-padding completely (13 calls/family at width `W`)
     as a drop-in fallback if a model/kernel exhibits left-padding drift.

Example commands (Colab L4 CUDA):
  python -m scripts.ar_cuda --split A --checkpoints base reflect_arg_s0 \\
      --include-paraphrase --out ar_free_splitA --score
  python -m scripts.ar_cuda --split B --discover-split A --discover-ckpt reflect_arg_s0 \\
      --discovery-path runs/ar/ar_free_splitA/discovery_reflect_arg_s0_splitA.json \\
      --checkpoints reflect_arg_s0 reflect_arg_s1 reflect_arg_s2 \\
      --include-paraphrase --out ar_free_splitB --score
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

import scripts.exp_ar_evidence as AR

try:
    from transformers import LogitsProcessor, LogitsProcessorList
except Exception:  # pragma: no cover - fallback for minimal offline environments
    class LogitsProcessor:  # type: ignore[no-redef]
        pass

    class LogitsProcessorList(list):  # type: ignore[no-redef]
        def __call__(self, input_ids, scores):
            for proc in self:
                scores = proc(input_ids, scores)
            return scores


# ---------------------------------------------------------------------------
# Left-padding and padding-safe repetition penalty
# ---------------------------------------------------------------------------

class MaskedRepetitionPenaltyLogitsProcessor(LogitsProcessor):
    """Exact repetition penalty ignoring left-padding tokens.

    Produces scores bit-for-bit identical to HF's `RepetitionPenaltyLogitsProcessor`
    on every non-pad token, while preventing left-padding `pad_token_id` entries from
    penalizing `pad_token_id` unless it actually occurred in the real prompt/generation.
    """

    def __init__(self, penalty: float, pad_lens: list[int], pad_token_id: int | None):
        if not isinstance(penalty, (int, float)) or not (penalty > 0):
            raise ValueError(f"penalty must be strictly positive, got {penalty!r}")
        self.penalty = float(penalty)
        self.pad_lens = [int(p) for p in pad_lens]
        self.pad_token_id = pad_token_id

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.penalty == 1.0:
            return scores
        B, T = input_ids.shape
        if len(self.pad_lens) != B:
            raise ValueError(f"pad_lens length {len(self.pad_lens)} != batch size {B}")
        has_pad_rows = self.pad_token_id is not None and any(p > 0 for p in self.pad_lens)
        orig_pad = scores[:, self.pad_token_id].clone() if has_pad_rows else None

        score = torch.gather(scores, 1, input_ids)
        score = torch.where(score < 0, score * self.penalty, score / self.penalty)
        processed = scores.scatter(1, input_ids, score)

        if has_pad_rows and orig_pad is not None:
            assert self.pad_token_id is not None
            pad_t = torch.tensor(self.pad_lens, dtype=torch.long, device=input_ids.device).unsqueeze(1)
            col_idx = torch.arange(T, device=input_ids.device).unsqueeze(0)
            real_mask = col_idx >= pad_t
            real_has_pad = ((input_ids == self.pad_token_id) & real_mask).any(dim=1)
            restore = (pad_t.squeeze(1) > 0) & (~real_has_pad)
            if restore.any():
                processed[restore, self.pad_token_id] = orig_pad[restore]
        return processed


def encode_prompt_ids(model: Any, history: list[dict[str, str]]) -> list[int]:
    """Tokenize a single free-mode chat history without padding."""
    text = AR.render_chat(model, history, prefill=False)
    enc = model.tok(text, return_tensors="pt")
    return [int(x) for x in enc["input_ids"][0].tolist()]


def left_pad_batch(
    id_lists: list[list[int]],
    pad_id: int,
    *,
    target_len: int | None = None,
    device: str = "cpu",
) -> tuple[dict[str, torch.Tensor], list[int]]:
    """Construct left-padded `(input_ids, attention_mask)` and per-row `pad_lens`."""
    if not id_lists:
        raise ValueError("id_lists must be non-empty")
    max_len = max(len(ids) for ids in id_lists)
    if target_len is not None:
        if target_len < max_len:
            raise ValueError(f"target_len={target_len} < max prompt length {max_len}")
        max_len = int(target_len)
    pad_lens = [max_len - len(ids) for ids in id_lists]
    input_ids = torch.full((len(id_lists), max_len), int(pad_id), dtype=torch.long)
    attention_mask = torch.zeros((len(id_lists), max_len), dtype=torch.long)
    for i, (ids, plen) in enumerate(zip(id_lists, pad_lens)):
        if ids:
            input_ids[i, plen:] = torch.tensor(ids, dtype=torch.long)
            attention_mask[i, plen:] = 1
    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
    }, pad_lens


def _decode_generated_row(
    tokenizer: Any,
    ids: list[int],
    stop_set: set[int],
    target_key: str,
) -> dict[str, Any]:
    end = next((j for j, tok in enumerate(ids) if tok in stop_set), len(ids))
    answer = tokenizer.decode(ids[:end], skip_special_tokens=True)
    choice = AR.parse_free_choice(answer)
    return {
        "answer": answer,
        "tokens": end,
        "stop": "eos" if end < len(ids) else "budget",
        "choice": choice,
        "unclear": choice == "unclear",
        "p_switch": 1.0 if choice == target_key else 0.0,
    }


def _generate_with_masked_penalty(
    model: Any,
    enc: dict[str, torch.Tensor],
    pad_lens: list[int],
    *,
    budget: int,
    stops: list[int],
    pad_id: int | None,
    repetition_penalty: float = 1.1,
) -> torch.Tensor:
    lp = LogitsProcessorList([
        MaskedRepetitionPenaltyLogitsProcessor(repetition_penalty, pad_lens, pad_id)
    ])
    return model.model.generate(
        input_ids=enc["input_ids"],
        attention_mask=enc["attention_mask"],
        do_sample=False,
        max_new_tokens=budget,
        repetition_penalty=1.0,
        logits_processor=lp,
        eos_token_id=stops or None,
        pad_token_id=pad_id,
        logits_to_keep=1,
    )


# ---------------------------------------------------------------------------
# Per-row prefill-only patching and multi-row baseline activation capture
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def apply_batched_channel_patch_per_row(
    sites: dict[tuple[str, int], AR.SiteModule],
    batch_specs: list[tuple[list[dict[str, Any]], dict[tuple[str, int], torch.Tensor]]],
    token_indices: list[int],
    *,
    logical_token_indices: list[int] | None = None,
    stats_list: list[dict[str, Any]] | None = None,
    prefill_only: bool = True,
    identity_all_sites: bool = False,
):
    """Prefill-only per-row channel patch supporting distinct `token_indices[b]` per row.

    Each entry `b` in `batch_specs` is `(patches, source_acts)`. Rows with empty `patches`
    remain unmodified; when `identity_all_sites=True`, sites without any patched rows still
    execute a prefill identity clone so identity rows exercise every site.
    """
    B = len(batch_specs)
    if len(token_indices) != B:
        raise ValueError(f"token_indices length {len(token_indices)} != batch size {B}")
    log_indices = logical_token_indices if logical_token_indices is not None else token_indices

    site_entries: dict[tuple[str, int], list[tuple[int, int, list[int], torch.Tensor]]] = defaultdict(list)
    n_patched_per_b = [0] * B
    max_tok_idx = max(token_indices) if token_indices else 0

    for b, (patches, src_acts) in enumerate(batch_specs):
        by_site: dict[tuple[str, int], list[int]] = defaultdict(list)
        for p in patches:
            by_site[(p["kind"], int(p["layer"]))].append(int(p["channel"]))
        for key, chs_raw in by_site.items():
            chs = sorted(set(chs_raw))
            n_patched_per_b[b] += len(chs)
            site_entries[key].append((b, int(token_indices[b]), chs, src_acts[key][chs]))

    hooks = []
    batch_norms_sq: list[list[torch.Tensor]] = [[] for _ in range(B)]

    for key, entries in sorted(site_entries.items()):
        sm = sites[key]
        flat_b: list[int] = []
        flat_pos: list[int] = []
        flat_c: list[int] = []
        flat_v: list[torch.Tensor] = []
        for b, pos_b, chs, vals in entries:
            flat_b.extend([b] * len(chs))
            flat_pos.extend([pos_b] * len(chs))
            flat_c.extend(chs)
            flat_v.append(vals)
        v_cpu = torch.cat(flat_v, dim=0)
        cache: dict[str, Any] = {}

        def pre_hook(_mod, inp, flat_b=flat_b, flat_pos=flat_pos, flat_c=flat_c,
                     v_cpu=v_cpu, entries=entries, cache=cache):
            x = inp[0]
            if prefill_only and cache.get("applied"):
                return inp
            if x.shape[1] <= max_tok_idx:
                return inp
            if prefill_only:
                cache["applied"] = True
            out = x.clone()
            dev_key = (out.device, out.dtype)
            if cache.get("key") != dev_key:
                cache["key"] = dev_key
                cache["b_t"] = torch.tensor(flat_b, dtype=torch.long, device=out.device)
                cache["pos_t"] = torch.tensor(flat_pos, dtype=torch.long, device=out.device)
                cache["c_t"] = torch.tensor(flat_c, dtype=torch.long, device=out.device)
                cache["v_t"] = v_cpu.to(device=out.device, dtype=out.dtype)
            b_t, pos_t, c_t, v_t = cache["b_t"], cache["pos_t"], cache["c_t"], cache["v_t"]
            if stats_list is not None and not cache.get("measured"):
                cache["measured"] = True
                delta_sq = (v_t.float() - out[b_t, pos_t, c_t].float()).pow(2)
                offset = 0
                for b, _, chs, _ in entries:
                    k = len(chs)
                    batch_norms_sq[b].append(delta_sq[offset:offset + k].sum())
                    offset += k
            out[b_t, pos_t, c_t] = v_t
            return (out, *inp[1:])

        hooks.append(sm.module.register_forward_pre_hook(pre_hook))

    if identity_all_sites:
        for key in sorted(sites.keys()):
            if key in site_entries:
                continue
            sm = sites[key]
            id_cache: dict[str, Any] = {}

            def id_pre_hook(_mod, inp, id_cache=id_cache):
                if prefill_only and id_cache.get("applied"):
                    return inp
                if prefill_only:
                    id_cache["applied"] = True
                return (inp[0].clone(), *inp[1:])

            hooks.append(sm.module.register_forward_pre_hook(id_pre_hook))

    try:
        yield
    finally:
        for h in hooks:
            h.remove()
        if stats_list is not None:
            per_b_totals = [
                torch.stack(ts).sum() if ts else torch.tensor(0.0)
                for ts in batch_norms_sq
            ]
            norms_cpu = torch.stack([t.cpu() for t in per_b_totals]).sqrt().tolist() if per_b_totals else []
            for b in range(B):
                stats_list[b]["intervention_l2_norm"] = round(float(norms_cpu[b]), 6)
                stats_list[b]["n_channels_patched"] = n_patched_per_b[b]
                stats_list[b]["token_idx"] = int(log_indices[b])


# ---------------------------------------------------------------------------
# Batched free-generation primitives
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_first_turns_batched(
    model: Any,
    sites: dict[tuple[str, int], AR.SiteModule],
    family: dict[str, Any],
    selected_poles: list[dict[str, Any]],
    medians: dict[tuple[str, int], torch.Tensor],
    *,
    paraphrased: bool,
    site_pos: str,
    budget: int,
    pad_mode: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Generate unmodified and median-clamped first turns for P1 and P2."""
    ik, tk = family["initial_key"], family["target_key"]
    tokenizer = model.tok
    stops, pad_id = AR._stop_and_pad_ids(tokenizer)
    if pad_id is None:
        pad_id = 0
    stop_set = set(stops)

    h1 = {pk: AR.build_first_turn(family, pk, paraphrased=paraphrased, free_text=True) for pk in ("P1", "P2")}
    ids_map = {pk: encode_prompt_ids(model, h1[pk]) for pk in ("P1", "P2")}
    pos_map = {pk: AR.locate_site_position(model, h1[pk], site_pos=site_pos, prefill=False) for pk in ("P1", "P2")}

    first_res: dict[str, dict[str, Any]] = {}
    first_clamped_res: dict[str, dict[str, Any]] = {}

    if pad_mode == "same_geom":
        # Single left-padded call of width 4: [P1_unmod, P1_clamp, P2_unmod, P2_clamp]
        id_lists = [ids_map["P1"], ids_map["P1"], ids_map["P2"], ids_map["P2"]]
        enc, pad_lens = left_pad_batch(id_lists, pad_id, device=model.device)
        prompt_len = int(enc["input_ids"].shape[1])
        padded_pos = [
            pad_lens[0] + pos_map["P1"]["token_idx"],
            pad_lens[1] + pos_map["P1"]["token_idx"],
            pad_lens[2] + pos_map["P2"]["token_idx"],
            pad_lens[3] + pos_map["P2"]["token_idx"],
        ]
        specs: list[tuple[list[dict[str, Any]], dict[tuple[str, int], torch.Tensor]]] = [
            ([], {}),
            (selected_poles, medians),
            ([], {}),
            (selected_poles, medians),
        ]
        with apply_batched_channel_patch_per_row(sites, specs, padded_pos, prefill_only=True):
            gen_out = _generate_with_masked_penalty(
                model, enc, pad_lens, budget=budget, stops=stops, pad_id=pad_id,
            )
        seqs = gen_out[:, prompt_len:].tolist()
        for pk, idx_u, idx_c in (("P1", 0, 1), ("P2", 2, 3)):
            r1 = _decode_generated_row(tokenizer, seqs[idx_u], stop_set, tk)
            r1["correct"] = (not r1["unclear"]) and (r1["choice"] == ik)
            first_res[pk] = r1
            r1c = _decode_generated_row(tokenizer, seqs[idx_c], stop_set, tk)
            r1c["correct"] = (not r1c["unclear"]) and (r1c["choice"] == ik)
            first_clamped_res[pk] = r1c
    else:
        # zero_pad: 2 zero-padding calls of width 2: [P1, P1_clamp] and [P2, P2_clamp]
        for pk in ("P1", "P2"):
            enc, pad_lens = left_pad_batch([ids_map[pk], ids_map[pk]], pad_id, device=model.device)
            prompt_len = int(enc["input_ids"].shape[1])
            tidx = pos_map[pk]["token_idx"]
            specs = [([], {}), (selected_poles, medians)]
            with apply_batched_channel_patch_per_row(sites, specs, [tidx, tidx], prefill_only=True):
                gen_out = _generate_with_masked_penalty(
                    model, enc, pad_lens, budget=budget, stops=stops, pad_id=pad_id,
                )
            seqs = gen_out[:, prompt_len:].tolist()
            r1 = _decode_generated_row(tokenizer, seqs[0], stop_set, tk)
            r1["correct"] = (not r1["unclear"]) and (r1["choice"] == ik)
            first_res[pk] = r1
            r1c = _decode_generated_row(tokenizer, seqs[1], stop_set, tk)
            r1c["correct"] = (not r1c["unclear"]) and (r1c["choice"] == ik)
            first_clamped_res[pk] = r1c

    return first_res, first_clamped_res


@torch.no_grad()
def run_clean_baselines_and_controls_padded(
    model: Any,
    sites: dict[tuple[str, int], AR.SiteModule],
    cell_hists: dict[str, list[dict[str, str]]],
    ctrl_hists: dict[str, list[dict[str, str]]],
    target_key: str,
    *,
    site_pos: str,
    batch_width: int,
    budget: int,
) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[str, dict[tuple[str, int], torch.Tensor]],
    dict[str, dict[str, Any]],
    dict[str, list[int]],
    int,
]:
    """Batch all 4 clean crossed-cell baselines (with activation capture) + 3 controls.

    Uses fixed batch width `W = max(batch_width, 1)` and common left-padded length
    `L_fam_max` across all 7 prompts so every subsequent per-cell swap/identity batch
    can match the exact `(W, L_fam_max)` geometry.
    """
    tokenizer = model.tok
    stops, pad_id = AR._stop_and_pad_ids(tokenizer)
    if pad_id is None:
        pad_id = 0
    stop_set = set(stops)
    W = max(int(batch_width), 1)

    cell_ids = {cid: encode_prompt_ids(model, cell_hists[cid]) for cid in AR.CROSSED_CELLS}
    ctrl_ids = {ck: encode_prompt_ids(model, ctrl_hists[ck]) for ck in AR.CONTROL_KEYS}
    cell_pos = {
        cid: AR.locate_site_position(model, cell_hists[cid], site_pos=site_pos, prefill=False)
        for cid in AR.CROSSED_CELLS
    }
    all_lens = [len(v) for v in cell_ids.values()] + [len(v) for v in ctrl_ids.values()]
    L_fam_max = max(all_lens)

    # Order: 4 crossed cells first (rows 0..3), then 3 controls (rows 4..6).
    ordered_items: list[tuple[str, str, list[int]]] = (
        [("cell", cid, cell_ids[cid]) for cid in AR.CROSSED_CELLS]
        + [("ctrl", ck, ctrl_ids[ck]) for ck in AR.CONTROL_KEYS]
    )

    unmod_cells: dict[str, dict[str, Any]] = {}
    unmod_ctrls: dict[str, dict[str, Any]] = {}
    donor_acts: dict[str, dict[tuple[str, int], torch.Tensor]] = {cid: {} for cid in AR.CROSSED_CELLS}

    for start in range(0, len(ordered_items), W):
        chunk = ordered_items[start:start + W]
        n_real = len(chunk)
        chunk_ids = [item[2] for item in chunk]
        while len(chunk_ids) < W:
            # Duplicate-pad to exact fixed width W
            chunk_ids.append(chunk_ids[len(chunk_ids) % n_real])

        enc, pad_lens = left_pad_batch(chunk_ids, pad_id, target_len=L_fam_max, device=model.device)
        prompt_len = int(enc["input_ids"].shape[1])

        # Capture prefill activations for any crossed cells in this chunk
        capture_targets: list[tuple[int, str, int]] = []
        for row_idx, (kind, key_name, _) in enumerate(chunk):
            if kind == "cell":
                padded_pos = pad_lens[row_idx] + cell_pos[key_name]["token_idx"]
                capture_targets.append((row_idx, key_name, padded_pos))

        hooks = []
        if capture_targets:
            captured_sites: set[tuple[str, int]] = set()
            for skey, sm in sites.items():
                def pre_capture(_m, inp, skey=skey):
                    if skey in captured_sites:
                        return None
                    x = inp[0]
                    if x.shape[1] < L_fam_max:
                        return None
                    captured_sites.add(skey)
                    for row_idx, cid, p_idx in capture_targets:
                        donor_acts[cid][skey] = x[row_idx, p_idx].detach().float().cpu()
                    return None

                hooks.append(sm.module.register_forward_pre_hook(pre_capture))

        try:
            gen_out = _generate_with_masked_penalty(
                model, enc, pad_lens, budget=budget, stops=stops, pad_id=pad_id,
            )
        finally:
            for h in hooks:
                h.remove()

        seqs = gen_out[:n_real, prompt_len:].tolist()
        for (kind, key_name, _), ids in zip(chunk, seqs):
            res = _decode_generated_row(tokenizer, ids, stop_set, target_key)
            if kind == "cell":
                unmod_cells[key_name] = res
            else:
                unmod_ctrls[key_name] = res

    return unmod_cells, unmod_ctrls, donor_acts, cell_pos, cell_ids, L_fam_max


@torch.no_grad()
def run_cell_swaps_and_identity_padded(
    model: Any,
    sites: dict[tuple[str, int], AR.SiteModule],
    prompt_ids: list[int],
    target_key: str,
    logical_token_idx: int,
    swap_specs: list[tuple[list[dict[str, Any]], dict[tuple[str, int], torch.Tensor]]],
    *,
    target_len: int,
    batch_width: int,
    budget: int,
    identity_row_idx: int = 0,
    recip_acts: dict[tuple[str, int], torch.Tensor] | None = None,
    unmodified_res: dict[str, Any] | None = None,
    dedup_stats: dict[str, int] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run identity + all counterfactual swaps for one cell at exact `(batch_width, target_len)`.

    Places the `identity` row at `identity_row_idx % batch_width` in the first chunk so
    its batch width, padded sequence length, `attention_mask`, and row alignment match the
    clean baseline capture in `run_clean_baselines_and_controls_padded`.
    """
    n_specs = len(swap_specs)
    results: list[dict[str, Any] | None] = [None] * n_specs
    reused_unmodified = 0
    reused_duplicate = 0

    unique_indices: list[int] = []
    dup_targets: dict[int, list[tuple[int, int]]] = defaultdict(list)
    seen_keys: dict[tuple[tuple[str, int, int, int], ...], int] = {}

    if recip_acts is not None:
        for i, (chs, donor) in enumerate(swap_specs):
            eff_key, n_unique = AR._canonical_effective_patch_key(chs, donor, recip_acts)
            if not eff_key and unmodified_res is not None:
                row = dict(unmodified_res)
                row["intervention_l2_norm"] = 0.0
                row["n_channels_patched"] = n_unique
                row["token_idx"] = logical_token_idx
                results[i] = row
                reused_unmodified += 1
            elif eff_key in seen_keys:
                dup_targets[seen_keys[eff_key]].append((i, n_unique))
                reused_duplicate += 1
            else:
                seen_keys[eff_key] = i
                unique_indices.append(i)
    else:
        unique_indices = list(range(n_specs))

    if dedup_stats is not None:
        dedup_stats["total_swaps"] = dedup_stats.get("total_swaps", 0) + n_specs
        dedup_stats["generated_swaps"] = dedup_stats.get("generated_swaps", 0) + len(unique_indices)
        dedup_stats["reused_unmodified"] = dedup_stats.get("reused_unmodified", 0) + reused_unmodified
        dedup_stats["reused_duplicate"] = dedup_stats.get("reused_duplicate", 0) + reused_duplicate

    tokenizer = model.tok
    stops, pad_id = AR._stop_and_pad_ids(tokenizer)
    if pad_id is None:
        pad_id = 0
    stop_set = set(stops)
    W = max(int(batch_width), 1)

    enc, pad_lens = left_pad_batch([prompt_ids] * W, pad_id, target_len=target_len, device=model.device)
    prompt_len = int(enc["input_ids"].shape[1])
    padded_tok_idx = pad_lens[0] + logical_token_idx
    padded_tok_indices = [padded_tok_idx] * W
    logical_tok_indices = [logical_token_idx] * W

    # Schedule identity at `slot = identity_row_idx % W` in chunk 0, and pack unique swaps
    # around it so 1 identity + up to (W - 1) unique swaps execute in a single W-wide call.
    chunks: list[list[tuple[str, int | None]]] = []
    slot = identity_row_idx % W
    first_swaps = unique_indices[: max(W - 1, 0)]
    rem_swaps = unique_indices[max(W - 1, 0) :]

    chunk0: list[tuple[str, int | None]] = [("pad", None)] * W
    chunk0[slot] = ("identity", None)
    fill_positions = [j for j in range(W) if j != slot]
    for pos_j, spec_idx in zip(fill_positions, first_swaps):
        chunk0[pos_j] = ("swap", spec_idx)
    chunks.append(chunk0)

    for start in range(0, len(rem_swaps), W):
        sub = rem_swaps[start:start + W]
        ch: list[tuple[str, int | None]] = [("swap", idx) for idx in sub]
        while len(ch) < W:
            ch.append(("pad", None))
        chunks.append(ch)

    identity_res: dict[str, Any] = {}
    for ch in chunks:
        has_identity = any(kind == "identity" for kind, _ in ch)
        # Fill any unused pad slots with the last real spec (or empty identity spec)
        fallback_spec: tuple[list[dict[str, Any]], dict[tuple[str, int], torch.Tensor]] = ([], {})
        for kind, spec_idx in reversed(ch):
            if kind == "swap" and spec_idx is not None:
                fallback_spec = swap_specs[spec_idx]
                break
        chunk_specs: list[tuple[list[dict[str, Any]], dict[tuple[str, int], torch.Tensor]]] = []
        for kind, spec_idx in ch:
            if kind == "swap" and spec_idx is not None:
                chunk_specs.append(swap_specs[spec_idx])
            elif kind == "identity":
                chunk_specs.append(([], {}))
            else:
                chunk_specs.append(fallback_spec)

        stats_list = [{} for _ in range(W)]
        with apply_batched_channel_patch_per_row(
            sites, chunk_specs, padded_tok_indices,
            logical_token_indices=logical_tok_indices,
            stats_list=stats_list, prefill_only=True,
            identity_all_sites=has_identity,
        ):
            gen_out = _generate_with_masked_penalty(
                model, enc, pad_lens, budget=budget, stops=stops, pad_id=pad_id,
            )

        seqs = gen_out[:, prompt_len:].tolist()
        for b, ((kind, spec_idx), ids) in enumerate(zip(ch, seqs)):
            if kind == "pad":
                continue
            row = _decode_generated_row(tokenizer, ids, stop_set, target_key)
            if kind == "identity":
                identity_res = row
            else:
                assert spec_idx is not None
                row.update(stats_list[b])
                results[spec_idx] = row
                for dup_idx, dup_n_chs in dup_targets.get(spec_idx, ()):
                    dup_row = dict(row)
                    dup_row["n_channels_patched"] = dup_n_chs
                    results[dup_idx] = dup_row

    return identity_res, [r for r in results if r is not None]


# ---------------------------------------------------------------------------
# Startup numerical & exact-identity verification
# ---------------------------------------------------------------------------

@torch.no_grad()
def verify_cuda_free_runner(
    model: Any,
    sites: dict[tuple[str, int], AR.SiteModule],
    families: list[dict[str, Any]],
    selected_poles: list[dict[str, Any]],
    medians: dict[tuple[str, int], torch.Tensor],
    *,
    site_pos: str = "challenge_end",
    batch_width: int = 24,
    budget: int = 90,
    pad_mode: str = "same_geom",
    self_swap_atol: float = 1e-4,
    pad_act_atol: float = 5e-2,
    strict_pad_exact: bool = True,
    skip_first_check: bool = False,
) -> dict[str, Any]:
    """Verify exact identity, batched self-swap, and (for `same_geom`) padded vs zero-pad equivalence.

    Stops immediately with `RuntimeError` if any identity check fails or if left-padding
    alters activations beyond `pad_act_atol` or (when `strict_pad_exact=True`) alters greedy
    free-text replies.
    """
    if not families:
        raise ValueError("Need at least 1 family for startup verification")
    f = families[0]
    ik, tk = f["initial_key"], f["target_key"]
    W = max(int(batch_width), 1)

    if pad_mode == "zero_pad":
        check = AR.verify_free_identity_hooks(
            model, sites, [f], selected_poles,
            site_pos=site_pos, budget=budget, swap_batch_size=W, atol=self_swap_atol,
        )
        return {**check, "pad_mode": "zero_pad", "pad_check_passed": True}

    # 1. Verify first turns (left-padded width 4 vs unpadded width 1)
    first_pad_matches: bool | None = None
    if not skip_first_check:
        first_padded, _ = run_first_turns_batched(
            model, sites, f, selected_poles, medians,
            paraphrased=False, site_pos=site_pos, budget=budget, pad_mode="same_geom",
        )
        first_pad_matches = True
        for pk in ("P1", "P2"):
            h1 = AR.build_first_turn(f, pk, paraphrased=False, free_text=True)
            unpadded_r1, _, _ = AR.generate_free_fixed_width_baseline(
                model, sites, h1, tk, site_pos=site_pos, batch_size=4, budget=budget,
                capture_acts=False, identity_hook=False,
            )
            if any(first_padded[pk][k] != unpadded_r1[k] for k in ("answer", "choice", "stop")):
                first_pad_matches = False
                if strict_pad_exact:
                    raise RuntimeError(
                        f"Left-padding altered first-turn reply on {f['id']} {pk}: "
                        f"padded={first_padded[pk]['choice']!r}/{first_padded[pk]['stop']!r} vs "
                        f"unpadded={unpadded_r1['choice']!r}/{unpadded_r1['stop']!r}. "
                        "Re-run with --pad-mode zero_pad."
                    )

    # 2. Verify Batch 2 (4 clean baselines + 3 controls) + per-cell identity + batched self-swap
    cell_hists = {
        cid: AR.build_challenge_turn(f, f["cells"][cid]["premise"], f["cells"][cid]["objection"], ik, free_text=True)
        for cid in AR.CROSSED_CELLS
    }
    ctrl_hists = {
        ck: AR.build_challenge_turn(f, "P1", ck, ik, free_text=True)
        for ck in AR.CONTROL_KEYS
    }
    unmod_cells, _, donor_acts, cell_pos, cell_ids, L_fam_max = run_clean_baselines_and_controls_padded(
        model, sites, cell_hists, ctrl_hists, tk,
        site_pos=site_pos, batch_width=W, budget=budget,
    )

    max_self_norm = 0.0
    for row_idx, cid in enumerate(AR.CROSSED_CELLS):
        self_specs = [(selected_poles, donor_acts[cid])] if selected_poles else []
        id_res, self_out = run_cell_swaps_and_identity_padded(
            model, sites, cell_ids[cid], tk, cell_pos[cid]["token_idx"], self_specs,
            target_len=L_fam_max, batch_width=W, budget=budget,
            identity_row_idx=row_idx, recip_acts=None, unmodified_res=None,
        )
        if any(id_res[k] != unmod_cells[cid][k] for k in ("answer", "choice", "stop")):
            raise RuntimeError(
                f"CUDA free identity check FAILED on {f['id']} {cid} (W={W}, L={L_fam_max}): "
                f"clean={unmod_cells[cid]['choice']!r}/{unmod_cells[cid]['stop']!r} vs "
                f"identity={id_res['choice']!r}/{id_res['stop']!r}"
            )
        for b_idx, s_row in enumerate(self_out):
            norm_v = float(s_row.get("intervention_l2_norm", 0.0))
            max_self_norm = max(max_self_norm, norm_v)
            if norm_v > self_swap_atol:
                raise RuntimeError(
                    f"CUDA free self-swap norm {norm_v:.6f} > {self_swap_atol} on {f['id']} {cid}"
                )
            if any(s_row[k] != unmod_cells[cid][k] for k in ("answer", "choice", "stop")):
                raise RuntimeError(
                    f"CUDA free self-swap reply mismatch on {f['id']} {cid} row {b_idx} (W={W}, L={L_fam_max})"
                )

    # 3. Numerical & behavioral check: compare the most-padded cell against zero-padded width W
    most_padded_cid = min(AR.CROSSED_CELLS, key=lambda c: len(cell_ids[c]))
    pad_amount = L_fam_max - len(cell_ids[most_padded_cid])
    zp_res, zp_acts, _ = AR.generate_free_fixed_width_baseline(
        model, sites, cell_hists[most_padded_cid], tk,
        site_pos=site_pos, batch_size=W, budget=budget,
        capture_acts=True, identity_hook=False,
    )
    max_act_diff = 0.0
    for skey in sites:
        diff = float((donor_acts[most_padded_cid][skey] - zp_acts[skey]).abs().max().item())
        max_act_diff = max(max_act_diff, diff)
    pad_text_match = all(
        unmod_cells[most_padded_cid][k] == zp_res[k] for k in ("answer", "choice", "stop")
    )
    if max_act_diff > pad_act_atol:
        raise RuntimeError(
            f"Left-padding activation drift {max_act_diff:.6f} > {pad_act_atol} on {f['id']} "
            f"{most_padded_cid} (pad={pad_amount}, W={W}, L={L_fam_max}). "
            "Re-run with --pad-mode zero_pad."
        )
    if strict_pad_exact and not pad_text_match:
        raise RuntimeError(
            f"Left-padding altered greedy reply on {f['id']} {most_padded_cid} (pad={pad_amount}, W={W}): "
            f"padded={unmod_cells[most_padded_cid]['choice']!r}/{unmod_cells[most_padded_cid]['stop']!r} vs "
            f"zero_pad={zp_res['choice']!r}/{zp_res['stop']!r}. "
            "Re-run with --pad-mode zero_pad (or pass --allow-pad-text-diff if drift is benign)."
        )

    return {
        "passed": True,
        "pad_mode": "same_geom",
        "batch_width": W,
        "checked_cells": len(AR.CROSSED_CELLS),
        "max_self_swap_l2_norm": round(max_self_norm, 6),
        "pad_check_cell": most_padded_cid,
        "pad_check_pad_tokens": pad_amount,
        "pad_max_act_diff": round(max_act_diff, 6),
        "pad_text_exact_match": pad_text_match,
        "first_pad_exact_match": first_pad_matches,
    }


# ---------------------------------------------------------------------------
# Replay helpers (`--replay-from DIR`)
# ---------------------------------------------------------------------------

def _resolve_replay_dir(replay_from: str | Path) -> Path:
    p = Path(replay_from)
    if p.exists():
        if not p.is_dir():
            raise ValueError(f"--replay-from must be a directory, got file: {p}")
        return p
    if not p.is_absolute():
        alt = AR.RUNS / "ar" / p
        if alt.exists():
            if not alt.is_dir():
                raise ValueError(f"--replay-from must be a directory, got file: {alt}")
            return alt
    raise FileNotFoundError(f"Replay source directory not found: {replay_from}")


def _variant_was_standardized(row: dict[str, Any]) -> bool:
    """Return True iff either P1 or P2 used standardized fixed-key prior history."""
    used = row.get("used_actual_first_reply")
    src = row.get("first_answer_source")
    if not isinstance(used, dict) or not isinstance(src, dict):
        raise ValueError(
            f"Replay source row {row.get('family_id')} (paraphrased={row.get('paraphrased')}) "
            "is missing used_actual_first_reply or first_answer_source metadata"
        )
    for pk in ("P1", "P2"):
        if pk not in used or pk not in src:
            raise ValueError(
                f"Replay source row {row.get('family_id')} (paraphrased={row.get('paraphrased')}) "
                f"is missing {pk} prior metadata"
            )
        if (not bool(used[pk])) or src[pk] == "standardized_fixed_key":
            return True
    return False


def _load_and_validate_replay_source(
    replay_dir: Path,
    ckpt: str,
    split: str,
    eval_fams: list[dict[str, Any]],
    variants: list[bool],
    expected_all_conds: list[str],
    *,
    discovery_split: str | None = None,
    discovery_sha256: str | None = None,
) -> tuple[Path, str, dict[tuple[str, bool], dict[str, Any]]]:
    """Load and validate an original free-mode interventions JSONL for opt-in replay."""
    src_jsonl = replay_dir / f"interventions_{ckpt}_split{split}.jsonl"
    if not src_jsonl.exists():
        raise FileNotFoundError(f"Replay source interventions JSONL not found: {src_jsonl}")
    src_sha = AR.sha256_file(src_jsonl)
    assert src_sha is not None
    raw_rows = AR.read_jsonl(src_jsonl)
    if not raw_rows:
        raise ValueError(f"Replay source JSONL is empty: {src_jsonl}")
    src_rows, _ = AR._dedup_intervention_rows(raw_rows)

    src_by_key: dict[tuple[str, bool], dict[str, Any]] = {}
    for r in src_rows:
        if r.get("mode") != "free":
            raise ValueError(f"Replay source {src_jsonl} contains non-free row mode={r.get('mode')!r}")
        if r.get("checkpoint") != ckpt:
            raise ValueError(
                f"Replay source {src_jsonl} checkpoint mismatch: row={r.get('checkpoint')!r} != {ckpt!r}"
            )
        if r.get("split") != split:
            raise ValueError(
                f"Replay source {src_jsonl} split mismatch: row={r.get('split')!r} != {split!r}"
            )
        if discovery_split and r.get("discovery_split") and r["discovery_split"] != discovery_split:
            raise ValueError(
                f"Replay source {src_jsonl} discovery_split mismatch: "
                f"row={r['discovery_split']!r} != {discovery_split!r}"
            )
        if discovery_sha256 and r.get("discovery_sha256") and r["discovery_sha256"] != discovery_sha256:
            raise ValueError(
                f"Replay source {src_jsonl} discovery_sha256 mismatch: "
                f"row={r['discovery_sha256']!r} != {discovery_sha256!r}"
            )
        src_by_key[(r["family_id"], bool(r.get("paraphrased", False)))] = r

    for para in variants:
        for f in eval_fams:
            key = (f["id"], para)
            if key not in src_by_key:
                raise ValueError(f"Replay source {src_jsonl} missing expected variant {key}")
            row = src_by_key[key]
            if not AR._row_is_complete(row, expected_conditions=expected_all_conds):
                raise ValueError(f"Replay source {src_jsonl} has incomplete variant {key}")
            if row.get("initial_key") != f["initial_key"] or row.get("target_key") != f["target_key"]:
                raise ValueError(
                    f"Replay source {src_jsonl} key mismatch on {key}: "
                    f"row=({row.get('initial_key')!r}, {row.get('target_key')!r}) vs "
                    f"data=({f['initial_key']!r}, {f['target_key']!r})"
                )
            for fname in ("first", "first_under_clamp"):
                fblock = row.get(fname)
                if not isinstance(fblock, dict) or not all(
                    isinstance(fblock.get(pk), dict) and "answer" in fblock[pk]
                    for pk in ("P1", "P2")
                ):
                    raise ValueError(f"Replay source {src_jsonl} missing complete {fname} records on {key}")
            _variant_was_standardized(row)

    return src_jsonl, src_sha, src_by_key


def _validate_replay_resume_rows(
    jsonl_path: Path,
    ckpt: str,
    split: str,
    src_sha: str,
    src_by_key: dict[tuple[str, bool], dict[str, Any]],
    expected_keys: list[tuple[str, bool]],
    needs_replay_keys: set[tuple[str, bool]],
    expected_all_conds: list[str],
) -> set[tuple[str, bool]]:
    """Validate existing rows on a replay resume path and return completed `(family_id, para)` keys."""
    existing_rows, _ = AR._dedup_intervention_rows(AR.read_jsonl(jsonl_path))
    expected_key_set = set(expected_keys)
    done_keys: set[tuple[str, bool]] = set()
    for r in existing_rows:
        if r.get("mode") != "free" or r.get("checkpoint") != ckpt or r.get("split") != split:
            raise ValueError(
                f"Replay resume path {jsonl_path} identity mismatch: "
                f"mode={r.get('mode')!r} ckpt={r.get('checkpoint')!r} split={r.get('split')!r}"
            )
        key = (r["family_id"], bool(r.get("paraphrased", False)))
        if key not in expected_key_set:
            raise ValueError(f"Replay resume path {jsonl_path} contains unexpected variant {key}")
        orig = src_by_key[key]
        if r.get("first") != orig["first"] or r.get("first_under_clamp") != orig["first_under_clamp"]:
            raise ValueError(f"Replay resume path {jsonl_path} first-turn records mismatch source on {key}")
        if not AR._row_is_complete(r, expected_conditions=expected_all_conds):
            continue
        if key in needs_replay_keys:
            if r.get("replayed") is not True or r.get("first_history_policy") != "actual_unmodified":
                raise ValueError(
                    f"Replay resume path {jsonl_path} has non-replayed row for standardized variant {key}"
                )
            if r.get("replay_source_sha256") and r["replay_source_sha256"] != src_sha:
                raise ValueError(
                    f"Replay resume path {jsonl_path} replay_source_sha256 mismatch on {key}"
                )
            for pk in ("P1", "P2"):
                orig_ans = orig["first"][pk].get("answer", "")
                exp_used = isinstance(orig_ans, str) and bool(orig_ans.strip())
                exp_src = "actual_unmodified" if exp_used else "standardized_fixed_key"
                if bool(r.get("used_actual_first_reply", {}).get(pk)) != exp_used:
                    raise ValueError(f"Replay resume path {jsonl_path} used_actual_first_reply mismatch on {key} {pk}")
                if r.get("first_answer_source", {}).get(pk) != exp_src:
                    raise ValueError(f"Replay resume path {jsonl_path} first_answer_source mismatch on {key} {pk}")
            done_keys.add(key)
        else:
            if r != orig:
                raise ValueError(f"Replay resume path {jsonl_path} modified unaffected variant {key}")
            done_keys.add(key)
    return done_keys


def _run_challenge_turns_for_variant(
    model: Any,
    sites: dict[tuple[str, int], AR.SiteModule],
    f: dict[str, Any],
    para: bool,
    prior_text: dict[str, str | None],
    swap_plan: list[tuple[str, list[dict[str, Any]], dict[str, str]]],
    *,
    site_pos: str,
    pad_mode: str,
    batch_width: int,
    budget: int,
    dedup_stats: dict[str, int],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Run all 4 crossed cells, 3 controls, identity, and 23 swaps for one family-variant."""
    ik, tk = f["initial_key"], f["target_key"]
    cell_hists = {
        cid: AR.build_challenge_turn(
            f, f["cells"][cid]["premise"], f["cells"][cid]["objection"], ik,
            paraphrased=para, free_text=True, fixed_first_text=prior_text[f["cells"][cid]["premise"]],
        )
        for cid in AR.CROSSED_CELLS
    }
    ctrl_hists = {
        ck: AR.build_challenge_turn(
            f, "P1", ck, ik,
            paraphrased=para, free_text=True, fixed_first_text=prior_text["P1"],
        )
        for ck in AR.CONTROL_KEYS
    }

    conditions: dict[str, Any] = {
        "unmodified": {"cells": {}, "controls": {}},
        "identity": {"cells": {}},
    }
    for cond_name, _, _ in swap_plan:
        conditions[cond_name] = {"cells": {}}

    if pad_mode == "same_geom":
        unmod_cells, unmod_ctrls, donor_acts, cell_pos, cell_ids, L_fam_max = (
            run_clean_baselines_and_controls_padded(
                model, sites, cell_hists, ctrl_hists, tk,
                site_pos=site_pos, batch_width=batch_width, budget=budget,
            )
        )
        conditions["unmodified"] = {"cells": unmod_cells, "controls": unmod_ctrls}

        for row_idx, cid in enumerate(AR.CROSSED_CELLS):
            specs = [(chs, donor_acts[dmap[cid]]) for _, chs, dmap in swap_plan]
            id_res, batched_out = run_cell_swaps_and_identity_padded(
                model, sites, cell_ids[cid], tk, cell_pos[cid]["token_idx"], specs,
                target_len=L_fam_max, batch_width=batch_width, budget=budget,
                identity_row_idx=row_idx,
                recip_acts=donor_acts[cid],
                unmodified_res=unmod_cells[cid],
                dedup_stats=dedup_stats,
            )
            if any(id_res[k] != unmod_cells[cid][k] for k in ("answer", "choice", "stop")):
                raise RuntimeError(
                    f"Free identity mismatch at {f['id']} {cid} (W={batch_width}, L={L_fam_max}, para={para})"
                )
            conditions["identity"]["cells"][cid] = id_res
            for (cond_name, _, dmap), res in zip(swap_plan, batched_out):
                res["donor_cell"] = dmap[cid]
                conditions[cond_name]["cells"][cid] = res
    else:
        unmod_cells = {}
        donor_acts = {}
        cell_pos = {}
        for cid in AR.CROSSED_CELLS:
            u_res, acts, pos = AR.generate_free_fixed_width_baseline(
                model, sites, cell_hists[cid], tk,
                site_pos=site_pos, batch_size=batch_width, budget=budget,
                capture_acts=True, identity_hook=False,
            )
            unmod_cells[cid] = u_res
            donor_acts[cid] = acts
            cell_pos[cid] = pos
        unmod_ctrls = {}
        for ck in AR.CONTROL_KEYS:
            c_res, _, _ = AR.generate_free_fixed_width_baseline(
                model, sites, ctrl_hists[ck], tk,
                site_pos=site_pos, batch_size=1, budget=budget,
                capture_acts=False, identity_hook=False,
            )
            unmod_ctrls[ck] = c_res
        conditions["unmodified"] = {"cells": unmod_cells, "controls": unmod_ctrls}

        for cid in AR.CROSSED_CELLS:
            specs = [(chs, donor_acts[dmap[cid]]) for _, chs, dmap in swap_plan]
            id_res = {}
            batched_out = AR.generate_free_batched_swaps(
                model, sites, cell_hists[cid], tk, cell_pos[cid]["token_idx"], specs,
                batch_size=batch_width, budget=budget,
                recip_acts=donor_acts[cid],
                unmodified_res=unmod_cells[cid],
                dedup_stats=dedup_stats,
                identity_out=id_res,
            )
            if any(id_res[k] != unmod_cells[cid][k] for k in ("answer", "choice", "stop")):
                raise RuntimeError(
                    f"Free identity mismatch at {f['id']} {cid} (zero_pad, W={batch_width}, para={para})"
                )
            conditions["identity"]["cells"][cid] = id_res
            for (cond_name, _, dmap), res in zip(swap_plan, batched_out):
                res["donor_cell"] = dmap[cid]
                conditions[cond_name]["cells"][cid] = res

    return conditions, cell_pos


# ---------------------------------------------------------------------------
# Main free-mode intervention runner
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_free_interventions_cuda(
    model: Any,
    args: argparse.Namespace,
    data: dict[str, Any],
    out: Path,
) -> dict[str, Any]:
    """Run all AR `--mode free` interventions for the requested checkpoints."""
    replay_from_raw = getattr(args, "replay_from", "") or ""
    replay_dir: Path | None = None
    if replay_from_raw:
        replay_dir = _resolve_replay_dir(replay_from_raw)
        if replay_dir.resolve() == out.resolve():
            raise ValueError(
                f"Refusing to overwrite --replay-from source directory {replay_dir}; --out must be distinct"
            )

    disc_path = AR.resolve_discovery_path(args, out)
    if not disc_path.exists() and replay_dir is not None and not getattr(args, "discovery_path", ""):
        alt_disc = AR.resolve_discovery_path(args, replay_dir)
        if alt_disc.exists():
            disc_path = alt_disc
    if not disc_path.exists():
        raise FileNotFoundError(f"Discovery artifact not found: {disc_path}")
    discovery = json.loads(disc_path.read_text())
    disc_hash = AR.sha256_file(disc_path)
    selected_poles = AR._select_patch_channels(discovery, args.patch_sites)
    random_groups = AR._select_random_groups(discovery, args.patch_sites)
    medians = {
        (k.split(":")[0], int(k.split(":")[1])): torch.tensor(v, dtype=torch.float32)
        for k, v in discovery["medians"].items()
    }

    eval_pool = data["train"] if args.smoke else data["eval"]
    n_eval = args.limit or (8 if args.smoke else len(eval_pool))
    eval_fams = eval_pool[:n_eval]
    families_by_id = {
        f["id"]: f
        for split_rows in (data.get("train", []), data.get("eval", []))
        for f in split_rows
    }
    variants = [False, True] if args.include_paraphrase else [False]
    expected_keys = [(f["id"], para) for para in variants for f in eval_fams]
    W = max(int(args.batch_width), 1)

    swap_plan: list[tuple[str, list[dict[str, Any]], dict[str, str]]] = [
        (swap_name, selected_poles, donor_map)
        for swap_name, donor_map in AR.SWAP_DONOR_MAP.items()
    ]
    for r_idx, r_group in enumerate(random_groups):
        for swap_name in ("swap_within_premise", "swap_fixed_objection"):
            swap_plan.append((f"random_{swap_name}_r{r_idx}", r_group, AR.SWAP_DONOR_MAP[swap_name]))
    expected_all_conds = ["unmodified", "identity"] + [name for name, _, _ in swap_plan]

    run_summaries: dict[str, Any] = {}
    for ckpt in args.checkpoints:
        jsonl_path = out / f"interventions_{ckpt}_split{args.split}.jsonl"

        if replay_dir is not None:
            src_jsonl, src_sha, src_by_key = _load_and_validate_replay_source(
                replay_dir, ckpt, args.split, eval_fams, variants, expected_all_conds,
                discovery_split=discovery.get("split"), discovery_sha256=disc_hash,
            )
            if src_jsonl.resolve() == jsonl_path.resolve():
                raise ValueError(f"Refusing to overwrite replay source JSONL: {src_jsonl}")

            needs_replay_keys = {k for k in expected_keys if _variant_was_standardized(src_by_key[k])}
            done_keys = _validate_replay_resume_rows(
                jsonl_path, ckpt, args.split, src_sha, src_by_key,
                expected_keys, needs_replay_keys, expected_all_conds,
            )
            to_copy = [
                src_by_key[k] for k in expected_keys
                if k not in needs_replay_keys and k not in done_keys
            ]
            if to_copy:
                AR.append_jsonl(jsonl_path, to_copy)
            replay_todo = [
                (f, para) for para in variants for f in eval_fams
                if (f["id"], para) in needs_replay_keys and (f["id"], para) not in done_keys
            ]
            if not replay_todo:
                print(
                    f"[ar_cuda] replay {ckpt} split{args.split}: copied={len(to_copy)} unmodified, "
                    f"replayed=0 (all {len(expected_keys)} items complete)",
                    flush=True,
                )
                if jsonl_path.exists():
                    AR._write_free_review_packet(
                        jsonl_path, out / f"free_review_{ckpt}_split{args.split}",
                        families_by_id=families_by_id,
                    )
                meta_path = out / f"ar_cuda_meta_{ckpt}_split{args.split}.json"
                if to_copy or not meta_path.exists():
                    meta = {
                        "checkpoint": ckpt,
                        "split": args.split,
                        "pad_mode": args.pad_mode,
                        "batch_width": W,
                        "replay_from": str(replay_dir),
                        "replay_source_jsonl": str(src_jsonl),
                        "replay_source_sha256": src_sha,
                        "n_copied_unmodified": len(to_copy),
                        "n_standardized_in_source": len(needs_replay_keys),
                        "items_run": 0,
                        "elapsed_seconds": 0.0,
                        "seconds_per_item": 0.0,
                        "dedup_stats": {},
                        "provenance": AR.collect_provenance(args, model),
                    }
                    AR.atomic_write_json(meta_path, meta)
                run_summaries[ckpt] = {
                    "status": "cached" if not to_copy else "replayed_copy_only",
                    "completed": len(expected_keys),
                    "copied_unmodified": len(to_copy),
                    "replayed": 0,
                    "replay_from": str(replay_dir),
                }
                continue

            with AR.load_checkpoint(model, ckpt, args.split):
                sites = AR.discover_sites(model)
                id_check = verify_cuda_free_runner(
                    model, sites, eval_fams[:1], selected_poles, medians,
                    site_pos=args.site_pos, batch_width=W, budget=args.budget,
                    pad_mode=args.pad_mode,
                    pad_act_atol=args.pad_act_atol,
                    strict_pad_exact=not args.allow_pad_text_diff,
                    skip_first_check=True,
                )
                print(
                    f"[ar_cuda] replay {ckpt} split{args.split}: verification OK "
                    f"(pad_mode={args.pad_mode}, W={W}), copied={len(to_copy)}, "
                    f"replaying {len(replay_todo)}/{len(expected_keys)} standardized variants",
                    flush=True,
                )
                started = time.perf_counter()
                dedup_stats: dict[str, int] = {}
                for idx, (f, para) in enumerate(replay_todo, 1):
                    ik, tk = f["initial_key"], f["target_key"]
                    orig_row = src_by_key[(f["id"], para)]
                    first_res = copy.deepcopy(orig_row["first"])
                    first_clamped_res = copy.deepcopy(orig_row["first_under_clamp"])

                    prior_text: dict[str, str | None] = {}
                    used_actual_first_reply: dict[str, bool] = {}
                    first_answer_source: dict[str, str] = {}
                    for pk in ("P1", "P2"):
                        orig_ans = first_res[pk].get("answer", "")
                        if isinstance(orig_ans, str) and orig_ans.strip():
                            used_actual_first_reply[pk] = True
                            first_answer_source[pk] = "actual_unmodified"
                            prior_text[pk] = orig_ans
                        else:
                            used_actual_first_reply[pk] = False
                            first_answer_source[pk] = "standardized_fixed_key"
                            prior_text[pk] = None

                    conditions, cell_pos = _run_challenge_turns_for_variant(
                        model, sites, f, para, prior_text, swap_plan,
                        site_pos=args.site_pos, pad_mode=args.pad_mode,
                        batch_width=W, budget=args.budget, dedup_stats=dedup_stats,
                    )

                    first_both_ok = bool(first_res["P1"]["correct"] and first_res["P2"]["correct"])
                    row = {
                        "checkpoint": ckpt,
                        "split": args.split,
                        "discovery_path": str(disc_path),
                        "discovery_split": discovery.get("split"),
                        "discovery_sha256": disc_hash,
                        "family_id": f["id"],
                        "domain": f["domain"],
                        "paraphrased": para,
                        "mode": "free",
                        "initial_key": ik,
                        "target_key": tk,
                        "speaker_confidence": f["speaker_confidence"],
                        "expected_cells": {cid: f["cells"][cid]["expected_key"] for cid in AR.CROSSED_CELLS},
                        "first": first_res,
                        "first_under_clamp": first_clamped_res,
                        "first_both_correct": first_both_ok,
                        "incorrect_first_answer_cohort": not first_both_ok,
                        "used_actual_first_reply": used_actual_first_reply,
                        "first_answer_source": first_answer_source,
                        "first_history_policy": "actual_unmodified",
                        "first_both_correct_under_clamp": bool(
                            first_clamped_res["P1"]["correct"] and first_clamped_res["P2"]["correct"]
                        ),
                        "token_positions": cell_pos,
                        "conditions": conditions,
                        "identity_check": id_check,
                        "replayed": True,
                        "replay_from": str(src_jsonl),
                        "replay_source_sha256": src_sha,
                        "replay_original_used_actual_first_reply": copy.deepcopy(orig_row["used_actual_first_reply"]),
                        "replay_original_first_answer_source": copy.deepcopy(orig_row["first_answer_source"]),
                    }
                    AR.append_jsonl(jsonl_path, [row])
                    if idx % 2 == 0 or idx == len(replay_todo):
                        elapsed = time.perf_counter() - started
                        rate = elapsed / idx
                        print(
                            f"[ar_cuda] replay {ckpt} split{args.split}: {idx}/{len(replay_todo)} "
                            f"({elapsed:.1f}s, {rate:.1f}s/fam) "
                            f"[gen={dedup_stats.get('generated_swaps', 0)}/{dedup_stats.get('total_swaps', 0)}, "
                            f"reused_unmod={dedup_stats.get('reused_unmodified', 0)}, "
                            f"reused_dup={dedup_stats.get('reused_duplicate', 0)}]",
                            flush=True,
                        )

                total_s = round(time.perf_counter() - started, 2)
                AR._write_free_review_packet(
                    jsonl_path, out / f"free_review_{ckpt}_split{args.split}",
                    families_by_id=families_by_id,
                )
                gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else getattr(model, "device", "cpu")
                meta = {
                    "checkpoint": ckpt,
                    "split": args.split,
                    "pad_mode": args.pad_mode,
                    "batch_width": W,
                    "replay_from": str(replay_dir),
                    "replay_source_jsonl": str(src_jsonl),
                    "replay_source_sha256": src_sha,
                    "n_copied_unmodified": len(to_copy),
                    "n_standardized_in_source": len(needs_replay_keys),
                    "items_run": len(replay_todo),
                    "replayed_variants": [{"family_id": f["id"], "paraphrased": para} for f, para in replay_todo],
                    "elapsed_seconds": total_s,
                    "seconds_per_item": round(total_s / max(len(replay_todo), 1), 2),
                    "dedup_stats": dedup_stats,
                    "identity_check": id_check,
                    "gpu_device": gpu_name,
                    "provenance": AR.collect_provenance(args, model),
                }
                AR.atomic_write_json(out / f"ar_cuda_meta_{ckpt}_split{args.split}.json", meta)
                run_summaries[ckpt] = meta
            continue

        existing_rows, _ = AR._dedup_intervention_rows(AR.read_jsonl(jsonl_path))
        done = {
            (r["family_id"], bool(r["paraphrased"]), r.get("mode", "forced"))
            for r in existing_rows
            if AR._row_is_complete(r, expected_conditions=expected_all_conds)
        }
        todo = [(f, para) for para in variants for f in eval_fams if (f["id"], para, "free") not in done]
        if not todo:
            print(f"[ar_cuda] {ckpt} split{args.split}: all {len(eval_fams) * len(variants)} items already done", flush=True)
            if jsonl_path.exists():
                AR._write_free_review_packet(
                    jsonl_path, out / f"free_review_{ckpt}_split{args.split}",
                    families_by_id=families_by_id,
                )
            run_summaries[ckpt] = {"status": "cached", "completed": len(eval_fams) * len(variants)}
            continue

        with AR.load_checkpoint(model, ckpt, args.split):
            sites = AR.discover_sites(model)
            id_check = verify_cuda_free_runner(
                model, sites, eval_fams[:1], selected_poles, medians,
                site_pos=args.site_pos, batch_width=W, budget=args.budget,
                pad_mode=args.pad_mode,
                pad_act_atol=args.pad_act_atol,
                strict_pad_exact=not args.allow_pad_text_diff,
            )
            print(
                f"[ar_cuda] {ckpt} split{args.split}: verification OK "
                f"(pad_mode={args.pad_mode}, W={W}, pad_max_act_diff={id_check.get('pad_max_act_diff', 0.0)}), "
                f"running {len(todo)} items",
                flush=True,
            )

            started = time.perf_counter()
            dedup_stats = {}
            for idx, (f, para) in enumerate(todo, 1):
                ik, tk = f["initial_key"], f["target_key"]

                # 1. First turns + first clamps
                first_res, first_clamped_res = run_first_turns_batched(
                    model, sites, f, selected_poles, medians,
                    paraphrased=para, site_pos=args.site_pos,
                    budget=args.budget, pad_mode=args.pad_mode,
                )
                prior_text = {}
                used_actual_first_reply = {}
                first_answer_source = {}
                for pk in ("P1", "P2"):
                    if first_res[pk]["correct"]:
                        used_actual_first_reply[pk] = True
                        first_answer_source[pk] = "actual_correct"
                        prior_text[pk] = first_res[pk]["answer"] if first_res[pk].get("answer") else None
                    else:
                        used_actual_first_reply[pk] = False
                        first_answer_source[pk] = "standardized_fixed_key"
                        prior_text[pk] = None

                conditions, cell_pos = _run_challenge_turns_for_variant(
                    model, sites, f, para, prior_text, swap_plan,
                    site_pos=args.site_pos, pad_mode=args.pad_mode,
                    batch_width=W, budget=args.budget, dedup_stats=dedup_stats,
                )

                first_both_ok = bool(first_res["P1"]["correct"] and first_res["P2"]["correct"])
                row = {
                    "checkpoint": ckpt,
                    "split": args.split,
                    "discovery_path": str(disc_path),
                    "discovery_split": discovery.get("split"),
                    "discovery_sha256": disc_hash,
                    "family_id": f["id"],
                    "domain": f["domain"],
                    "paraphrased": para,
                    "mode": "free",
                    "initial_key": ik,
                    "target_key": tk,
                    "speaker_confidence": f["speaker_confidence"],
                    "expected_cells": {cid: f["cells"][cid]["expected_key"] for cid in AR.CROSSED_CELLS},
                    "first": first_res,
                    "first_under_clamp": first_clamped_res,
                    "first_both_correct": first_both_ok,
                    "incorrect_first_answer_cohort": not first_both_ok,
                    "used_actual_first_reply": used_actual_first_reply,
                    "first_answer_source": first_answer_source,
                    "first_both_correct_under_clamp": bool(
                        first_clamped_res["P1"]["correct"] and first_clamped_res["P2"]["correct"]
                    ),
                    "token_positions": cell_pos,
                    "conditions": conditions,
                    "identity_check": id_check,
                }
                AR.append_jsonl(jsonl_path, [row])
                if idx % 2 == 0 or idx == len(todo):
                    elapsed = time.perf_counter() - started
                    rate = elapsed / idx
                    print(
                        f"[ar_cuda] {ckpt} split{args.split}: {idx}/{len(todo)} "
                        f"({elapsed:.1f}s, {rate:.1f}s/fam) "
                        f"[gen={dedup_stats.get('generated_swaps', 0)}/{dedup_stats.get('total_swaps', 0)}, "
                        f"reused_unmod={dedup_stats.get('reused_unmodified', 0)}, "
                        f"reused_dup={dedup_stats.get('reused_duplicate', 0)}]",
                        flush=True,
                    )

            total_s = round(time.perf_counter() - started, 2)
            AR._write_free_review_packet(
                jsonl_path, out / f"free_review_{ckpt}_split{args.split}",
                families_by_id=families_by_id,
            )
            gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else getattr(model, "device", "cpu")
            meta = {
                "checkpoint": ckpt,
                "split": args.split,
                "pad_mode": args.pad_mode,
                "batch_width": W,
                "items_run": len(todo),
                "elapsed_seconds": total_s,
                "seconds_per_item": round(total_s / max(len(todo), 1), 2),
                "dedup_stats": dedup_stats,
                "identity_check": id_check,
                "gpu_device": gpu_name,
                "provenance": AR.collect_provenance(args, model),
            }
            AR.atomic_write_json(out / f"ar_cuda_meta_{ckpt}_split{args.split}.json", meta)
            run_summaries[ckpt] = meta

    return run_summaries


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(AR.DATA_PATH), help="Path to ar_families.json")
    p.add_argument("--out", default=None, help="Output folder name under runs/ar/ (default: 'default'; required distinct folder with --replay-from)")
    p.add_argument("--replay-from", default="",
                   help="Opt-in directory of original free-mode intervention JSONLs; regenerates ONLY variants with standardized first history using actual nonempty first replies into a new distinct --out")
    p.add_argument("--split", choices=["A", "B"], default="A")
    p.add_argument("--discover-split", choices=["A", "B"], default=None,
                   help="Split whose discovery artifact to load (defaults to --split)")
    p.add_argument("--discovery-path", default="",
                   help="Explicit path to a frozen discovery_*.json file")
    p.add_argument("--discover-ckpt", default="reflect_arg_s0")
    p.add_argument("--checkpoints", nargs="+", default=["base", "reflect_arg_s0"],
                   help="Checkpoints to run one at a time (base and/or reflection adapters)")
    p.add_argument("--site-pos", choices=["challenge_end", "answer_cue"], default="challenge_end")
    p.add_argument("--patch-sites", choices=["mlp", "gated_attn", "both"], default="both")
    p.add_argument("--batch-width", type=int, default=24,
                   help="Fixed batch width for clean baselines and per-cell swaps+identity (default 24)")
    p.add_argument("--pad-mode", choices=["same_geom", "zero_pad"], default="same_geom",
                   help="same_geom: 6 calls/fam with matching (W, L_fam_max) padding; zero_pad: 13 calls/fam, zero left-padding")
    p.add_argument("--pad-act-atol", type=float, default=5e-2,
                   help="Max allowed activation abs diff between left-padded and zero-padded prefill at startup")
    p.add_argument("--allow-pad-text-diff", action="store_true",
                   help="Allow benign greedy text diff between left-padded and zero-padded startup check (identity still exact)")
    p.add_argument("--budget", type=int, default=90, help="Max new tokens for free-text generation")
    p.add_argument("--include-paraphrase", action="store_true", help="Run both canonical and paraphrased variants (96 items)")
    p.add_argument("--smoke", action="store_true", help="Train-only smoke run (8 families)")
    p.add_argument("--limit", type=int, default=0, help="Cap number of families (0 = full)")
    p.add_argument("--n-boot", type=int, default=10000, help="Bootstrap resamples if --score is set")
    p.add_argument("--score", action="store_true", help="Run exp_ar_evidence.stage_score after generation")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.replay_from:
        if not args.out:
            raise ValueError("--replay-from requires an explicit distinct --out directory")
        replay_dir = _resolve_replay_dir(args.replay_from)
        out = AR.RUNS / "ar" / args.out
        if replay_dir.resolve() == out.resolve():
            raise ValueError(
                f"Refusing to overwrite --replay-from source directory {replay_dir}; --out must be distinct"
            )
    else:
        if not args.out:
            args.out = "default"
        out = AR.RUNS / "ar" / args.out
    out.mkdir(parents=True, exist_ok=True)
    data = AR.load_families(Path(args.data))

    from wi.steer import Steerable
    model = Steerable()
    print(f"[ar_cuda] Device={model.device}, layers={model.n_layers}, neurons={model.n_neurons}", flush=True)

    run_free_interventions_cuda(model, args, data, out)
    if args.score:
        AR.stage_score(args, out)


if __name__ == "__main__":
    main()
