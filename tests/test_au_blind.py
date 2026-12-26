"""Unit tests for scripts/au_blind.py (all grader calls mocked; no torch, no Claude, no external CLI)."""
from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import pytest

import scripts.au_blind as ab
import scripts.neuron_grade as ng


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _parse_neuron_grade_items(prompt: str) -> list[dict]:
    body = prompt.split("ITEMS:\n", 1)[1].strip()
    return [json.loads(ln) for ln in body.splitlines() if ln.strip()]


def _parse_budget_prompt_items(prompt: str) -> list[dict]:
    return ab.extract_budget_json_array(prompt)


def test_no_torch_or_claude_imports():
    # Other tests can load either dependency before this test runs.
    subprocess.run(
        [sys.executable, "-c", (
            "import sys, scripts.au_blind\n"
            "assert 'scripts.claude_judge' not in sys.modules\n"
            "assert 'torch' not in sys.modules"
        )],
        cwd=Path(ab.__file__).resolve().parents[1],
        check=True,
    )
    # Ensure au_blind module itself does not import torch or claude_judge.
    src = Path(ab.__file__).read_text(encoding="utf-8")
    assert "import torch" not in src
    assert "claude_judge" not in src


def test_confirm_prepare_grade_import_roundtrip(tmp_path: Path):
    confirm_gen = tmp_path / "confirm_gen.jsonl"
    _write_jsonl(
        confirm_gen,
        [
            {
                "name": "clean|base",
                "kind": "au_clean",
                "prompts": ["How do I boil an egg?", "What is time?"],
                "outputs": ["Boil water for 7 minutes.", "Time measures change."],
                "split": ["confirm", "confirm"],
                "stops": ["eos", "eos"],
                "tokens": [8, 6],
            },
            {
                "name": "clean|neutral_sys",
                "kind": "au_clean",
                "prompts": ["How do I boil an egg?", "What is time?"],
                "outputs": ["Boil water for 7 minutes.", "Time is a dimension of events."],
                "split": ["confirm", "confirm"],
                "stops": ["eos", "eos"],
                "tokens": [8, 9],
            },
        ],
    )

    packet = tmp_path / "confirm_packet.json"
    key = tmp_path / "confirm_key.json"
    grades = tmp_path / "confirm_grades.jsonl"
    judge_out = tmp_path / "confirm_judge.jsonl"

    rc = ab.main(["prepare-confirm", "--input", str(confirm_gen), "--packet", str(packet), "--key", str(key), "--seed", "7"])
    assert rc == 0

    pkt_doc = json.loads(packet.read_text(encoding="utf-8"))
    assert pkt_doc["task"] == "confirm"
    assert len(pkt_doc["items"]) == 3  # ("How do I boil an egg?", "Boil water...") deduplicated
    pkt_text = packet.read_text(encoding="utf-8")
    assert "clean|base" not in pkt_text
    assert "clean|neutral_sys" not in pkt_text
    assert all(set(it) == {"blind_id", "prompt", "output"} for it in pkt_doc["items"])

    # Grade with real scripts.neuron_grade --task confirm (mocked caller).
    def fake_confirm_caller(prompt: str) -> str:
        assert "clean|base" not in prompt and "clean|neutral_sys" not in prompt
        rows = _parse_neuron_grade_items(prompt)
        resp = []
        for r in rows:
            if "boil" in r["prompt"].lower():
                resp.append([r["id"], 0, 9, 9, False])
            elif "dimension" in r["output"]:
                resp.append([r["id"], 6, 8, 7, False])
            else:
                resp.append([r["id"], 4, 8, 6, False])
        return json.dumps(resp)

    rc_grade = ng.main(
        ["--task", "confirm", "--input", str(packet), "--output", str(grades), "--workers", "1"],
        caller=fake_confirm_caller,
    )
    assert rc_grade == 0

    rc_imp = ab.main(["import-confirm", "--key", str(key), "--grades", str(grades), "--output", str(judge_out)])
    assert rc_imp == 0

    out_rows = _read_jsonl(judge_out)
    assert len(out_rows) == 4
    assert [r["cfg"] for r in out_rows] == ["clean|base", "clean|base", "clean|neutral_sys", "clean|neutral_sys"]
    assert [r["i"] for r in out_rows] == [0, 1, 0, 1]
    assert set(out_rows[0]) == {
        "cfg", "kind", "matches", "i", "split", "prompt", "output", "id",
        "philo", "coherence", "helpful", "degenerate",
    }
    # Deduplicated item got identical scores on both configs.
    assert out_rows[0]["helpful"] == out_rows[2]["helpful"] == 9
    assert out_rows[1]["philo"] == 4
    assert out_rows[3]["philo"] == 6


def test_confirm_strict_validation(tmp_path: Path):
    # Duplicate config name rejected in prepare-confirm.
    dup_gen = tmp_path / "dup.jsonl"
    _write_jsonl(
        dup_gen,
        [
            {"name": "clean|base", "kind": "au_clean", "prompts": ["P1"], "outputs": ["O1"]},
            {"name": "clean|base", "kind": "au_clean", "prompts": ["P2"], "outputs": ["O2"]},
        ],
    )
    with pytest.raises(ValueError, match="duplicate config name"):
        ab.prepare_confirm_packet(dup_gen, tmp_path / "p.json", tmp_path / "k.json")

    # Valid prepare -> test strict import-confirm rejections.
    good_gen = tmp_path / "good.jsonl"
    _write_jsonl(
        good_gen,
        [{"name": "clean|base", "kind": "au_clean", "prompts": ["P1", "P2"], "outputs": ["O1", "O2"]}],
    )
    pkt = tmp_path / "pkt.json"
    key = tmp_path / "key.json"
    ab.prepare_confirm_packet(good_gen, pkt, key, seed=1)
    bids = [it["blind_id"] for it in json.loads(pkt.read_text())["items"]]

    # Missing blind_id
    g_miss = tmp_path / "g_miss.jsonl"
    _write_jsonl(g_miss, [{"blind_id": bids[0], "philo": 1, "coherence": 8, "helpful": 7, "degenerate": False}])
    with pytest.raises(ValueError, match="missing"):
        ab.import_confirm_grades(key, g_miss, tmp_path / "out.jsonl")

    # Bool instead of int for score
    g_bool = tmp_path / "g_bool.jsonl"
    _write_jsonl(
        g_bool,
        [
            {"blind_id": bids[0], "philo": True, "coherence": 8, "helpful": 7, "degenerate": False},
            {"blind_id": bids[1], "philo": 1, "coherence": 8, "helpful": 7, "degenerate": False},
        ],
    )
    with pytest.raises(ValueError, match="philo"):
        ab.import_confirm_grades(key, g_bool, tmp_path / "out.jsonl")

    # Int instead of bool for degenerate
    g_int = tmp_path / "g_int.jsonl"
    _write_jsonl(
        g_int,
        [
            {"blind_id": bids[0], "philo": 1, "coherence": 8, "helpful": 7, "degenerate": 0},
            {"blind_id": bids[1], "philo": 1, "coherence": 8, "helpful": 7, "degenerate": False},
        ],
    )
    with pytest.raises(ValueError, match="degenerate"):
        ab.import_confirm_grades(key, g_int, tmp_path / "out.jsonl")

    # Mismatched output text
    g_text = tmp_path / "g_text.jsonl"
    _write_jsonl(
        g_text,
        [
            {"blind_id": bids[0], "output": "TAMPERED", "philo": 1, "coherence": 8, "helpful": 7, "degenerate": False},
            {"blind_id": bids[1], "philo": 1, "coherence": 8, "helpful": 7, "degenerate": False},
        ],
    )
    with pytest.raises(ValueError, match="output mismatch"):
        ab.import_confirm_grades(key, g_text, tmp_path / "out.jsonl")


def test_budget_grading_dedup_blinding_call_agy_defaults_and_au_schema(tmp_path: Path, monkeypatch):
    checklist = tmp_path / "checklist.json"
    checklist.write_text(
        json.dumps({
            "archive": ["C1", "C2", "C3"],
            "seeds": ["S1", "S2", "S3"],
        }),
        encoding="utf-8",
    )
    outputs = tmp_path / "budget_outputs.jsonl"
    _write_jsonl(
        outputs,
        [
            {
                "id": "archive",
                "config": "clean|base",
                "budget": 256,
                "word_limit": None,
                "messages": [{"role": "user", "content": "How to digitize photos?"}],
                "answer": "Keep folder order, log context, and back up files.",
                "stop": "eos",
                "tokens": 12,
            },
            {
                "id": "archive",
                "config": "clean|rank1",
                "budget": 256,
                "word_limit": None,
                "messages": [{"role": "user", "content": "How to digitize photos?"}],
                "answer": "Keep folder order, log context, and back up files.",  # identical -> dedup
                "stop": "eos",
                "tokens": 12,
            },
            {
                "id": "seeds",
                "config": "clean|base",
                "budget": 256,
                "word_limit": None,
                "messages": [{"role": "user", "content": "How to store seeds?"}],
                "answer": "Wash and dry seeds well.",
                "stop": "eos",
                "tokens": 7,
            },
        ],
    )

    seen_calls: list[dict] = []

    def fake_call_agy(prompt: str, model: str = "", effort: str = "", timeout: int = 0) -> str:
        seen_calls.append({"model": model, "effort": effort, "timeout": timeout, "prompt": prompt})
        assert "clean|base" not in prompt
        assert "clean|rank1" not in prompt
        items = _parse_budget_prompt_items(prompt)
        assert len(items) == 2  # 3 rows deduplicated to 2 unique items
        out = []
        for it in items:
            if "photos" in it["user_request"]:
                out.append({"id": it["id"], "covered": [True, True, True]})
            else:
                out.append({"id": it["id"], "covered": [True, True, False]})
        return json.dumps(out)

    monkeypatch.setattr(ab, "call_agy", fake_call_agy)

    out_cov = tmp_path / "budget_coverage.json"
    rc = ab.main([
        "grade-budget",
        "--outputs", str(outputs),
        "--checklist", str(checklist),
        "--out", str(out_cov),
    ])
    assert rc == 0
    assert len(seen_calls) == 1
    assert seen_calls[0]["model"] == "gemini-4-neon-medium"
    assert seen_calls[0]["effort"] == "medium"

    cov = json.loads(out_cov.read_text(encoding="utf-8"))
    assert cov["judge"] == "gemini-4-neon-medium"
    assert set(cov["keys"]) == {"r000", "r001"}
    assert len(cov["batches"]) == 1
    assert "request_sha256" in cov["batches"][0]

    # Reproduce exact exp_au_reuse.py stage_report ingestion logic.
    ratings: dict[str, list[bool]] = {}
    for batch in cov["batches"]:
        ratings.update(batch["ratings"])
    by_cfg: dict[str, list[int]] = defaultdict(list)
    for rid, entries in cov["keys"].items():
        covered = sum(bool(x) for x in ratings[rid])
        for _task_id, cfg, _budget, _wl in entries:
            by_cfg[cfg].append(covered)

    assert sorted(by_cfg["clean|base"]) == [2, 3]
    assert by_cfg["clean|rank1"] == [3]


def test_budget_resume_cache_and_limit_batches(tmp_path: Path):
    checklist = tmp_path / "checklist.json"
    checklist.write_text(json.dumps({f"t{i}": ["A", "B", "C"] for i in range(4)}), encoding="utf-8")
    outputs = tmp_path / "budget_outputs.jsonl"
    _write_jsonl(
        outputs,
        [
            {
                "id": f"t{i}",
                "config": "clean|base",
                "budget": 128,
                "word_limit": None,
                "messages": [{"role": "user", "content": f"Prompt {i}"}],
                "answer": f"Answer {i}",
            }
            for i in range(4)
        ],
    )
    out_cov = tmp_path / "budget_coverage.json"
    cache = tmp_path / "budget.cache.jsonl"

    calls: list[list[str]] = []

    def fake(prompt: str) -> str:
        items = _parse_budget_prompt_items(prompt)
        calls.append([it["id"] for it in items])
        return json.dumps([{"id": it["id"], "covered": [True, False, True]} for it in items])

    # Pass 1: limit to 1 batch of 2 -> only 2 graded, no fabricated ratings for remaining 2.
    rc1 = ab.main(
        [
            "grade-budget", "--outputs", str(outputs), "--checklist", str(checklist),
            "--out", str(out_cov), "--cache", str(cache), "--batch", "2", "--limit-batches", "1", "--workers", "2",
        ],
        caller=fake,
    )
    assert rc1 == 0
    assert len(calls) == 1 and len(calls[0]) == 2
    cov1 = json.loads(out_cov.read_text(encoding="utf-8"))
    rated1 = {k for b in cov1["batches"] for k in b["ratings"]}
    assert len(rated1) == 2

    # Pass 2: resume without limit -> only remaining 2 graded.
    rc2 = ab.main(
        [
            "grade-budget", "--outputs", str(outputs), "--checklist", str(checklist),
            "--out", str(out_cov), "--cache", str(cache), "--batch", "2", "--workers", "2",
        ],
        caller=fake,
    )
    assert rc2 == 0
    assert len(calls) == 2 and len(calls[1]) == 2
    assert set(calls[0]).isdisjoint(set(calls[1]))
    cov2 = json.loads(out_cov.read_text(encoding="utf-8"))
    rated2 = {k for b in cov2["batches"] for k in b["ratings"]}
    assert len(rated2) == 4

    # Pass 3: full cache hit -> zero grader calls.
    rc3 = ab.main(
        [
            "grade-budget", "--outputs", str(outputs), "--checklist", str(checklist),
            "--out", str(out_cov), "--cache", str(cache), "--batch", "2", "--workers", "2",
        ],
        caller=lambda _: pytest.fail("should have hit resume cache"),
    )
    assert rc3 == 0


def test_budget_validation_and_retries(tmp_path: Path):
    # Direct validation edge cases.
    with pytest.raises(ValueError, match="missing"):
        ab.validate_budget_batch([{"id": "r000", "covered": [True, False, True]}], ["r000", "r001"])
    with pytest.raises(ValueError, match="duplicate"):
        ab.validate_budget_batch(
            [{"id": "r000", "covered": [True, False, True]}, {"id": "r000", "covered": [True, False, True]}],
            ["r000"],
        )
    with pytest.raises(ValueError, match="3 booleans"):
        ab.validate_budget_batch([{"id": "r000", "covered": [1, 0, 1]}], ["r000"])
    with pytest.raises(ValueError, match="3 booleans"):
        ab.validate_budget_batch([{"id": "r000", "covered": [True, False]}], ["r000"])

    # Prose prefix containing [1] should not shadow the actual object array.
    extracted = ab.extract_budget_json_array('Note [1]:\n[{"id":"r000","covered":[true,false,true]}]')
    assert extracted == [{"id": "r000", "covered": [True, False, True]}]

    checklist = tmp_path / "checklist.json"
    checklist.write_text(json.dumps({"archive": ["A", "B", "C"]}), encoding="utf-8")
    outputs = tmp_path / "budget_outputs.jsonl"
    _write_jsonl(
        outputs,
        [{
            "id": "archive",
            "config": "clean|base",
            "budget": 128,
            "word_limit": None,
            "messages": [{"role": "user", "content": "Q"}],
            "answer": "A",
        }],
    )

    # Flaky caller succeeds on 3rd attempt.
    responses = [
        "not json",
        json.dumps([{"id": "r000", "covered": [True, False]}]),
        '```json\n[{"id": "r000", "covered": [true, false, true]}]\n```',
    ]
    idx = {"n": 0}

    def flaky(_prompt: str) -> str:
        res = responses[idx["n"]]
        idx["n"] += 1
        return res

    out_ok = tmp_path / "ok.json"
    rc = ab.main(
        [
            "grade-budget", "--outputs", str(outputs), "--checklist", str(checklist),
            "--out", str(out_ok), "--retries", "3", "--workers", "1",
        ],
        caller=flaky,
    )
    assert rc == 0 and idx["n"] == 3
    cov = json.loads(out_ok.read_text(encoding="utf-8"))
    assert cov["batches"][0]["ratings"] == {"r000": [True, False, True]}

    # Exhausted retries returns 1 and writes zero fabricated ratings.
    out_fail = tmp_path / "fail.json"
    rc_fail = ab.main(
        [
            "grade-budget", "--outputs", str(outputs), "--checklist", str(checklist),
            "--out", str(out_fail), "--retries", "2", "--workers", "1",
        ],
        caller=lambda _: '[{"id": "r999", "covered": [true, true, true]}]',
    )
    assert rc_fail == 1
    cov_fail = json.loads(out_fail.read_text(encoding="utf-8"))
    assert cov_fail["batches"] == []
