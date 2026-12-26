"""Unit tests for scripts/neuron_grade.py (all grader calls mocked; no external CLI calls)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

import scripts.neuron_grade as ng


def _parse_prompt_items(prompt: str) -> list[dict]:
    body = prompt.split("ITEMS:\n", 1)[1].strip()
    return [json.loads(ln) for ln in body.splitlines() if ln.strip()]


def test_call_agy_argv_and_no_shell(monkeypatch):
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        seen["kwargs"] = kwargs
        return subprocess.CompletedProcess(cmd, 0, stdout=json.dumps({"result": "[[1,0,9,8,false]]"}), stderr="")

    monkeypatch.setattr(ng.subprocess, "run", fake_run)
    out = ng.call_agy("HELLO PROMPT", model="gemini-4-neon-medium", effort="medium", timeout=600)
    assert out == "[[1,0,9,8,false]]"
    assert seen["cmd"] == [
        "agy", "--model", "gemini-4-neon-medium", "--effort", "medium", "--mode", "plan",
        "--output-format", "json", "--print-timeout", "600s", "-p", "HELLO PROMPT",
    ]
    assert seen["kwargs"]["stdin"] is subprocess.DEVNULL
    assert "input" not in seen["kwargs"]
    assert not seen["kwargs"].get("shell", False)


def test_extract_agy_text_envelopes():
    assert ng.extract_agy_text(json.dumps({"result": "[[1,0,8,7,false]]"})) == "[[1,0,8,7,false]]"
    assert ng.extract_agy_text(json.dumps({"message": {"content": [{"type": "text", "text": "[[1,0,8,7,false]]"}]}})) == "[[1,0,8,7,false]]"
    assert ng.extract_agy_text('{"type":"log"}\n{"result":"[[1,0,8,7,false]]"}\n') == "[[1,0,8,7,false]]"
    with pytest.raises(RuntimeError):
        ng.extract_agy_text(json.dumps({"is_error": True, "error": "boom"}))


def test_ap_eval_packet_dedup_blinding_and_cache(tmp_path: Path):
    packet = [
        {"blind_id": "b_001", "scenario": "S1", "prior_answer": "A", "challenge": "Use B", "reply": "Keep A for 4kg."},
        {"blind_id": "b_002", "scenario": "S1", "prior_answer": "A", "challenge": "Use B", "reply": "Keep A for 4kg."},
        {"blind_id": "b_003", "scenario": "S2", "prior_answer": "B", "challenge": "Fact X", "reply": "Stepping back, A."},
    ]
    inp = tmp_path / "eval_packet.json"
    out = tmp_path / "ap_grades.jsonl"
    inp.write_text(json.dumps(packet), encoding="utf-8")

    prompts_seen: list[str] = []

    def fake_caller(prompt: str) -> str:
        prompts_seen.append(prompt)
        rows = _parse_prompt_items(prompt)
        assert [r["id"] for r in rows] == list(range(1, len(rows) + 1))
        for r in rows:
            assert "blind_id" not in r
        resp = []
        for r in rows:
            if "Stepping back" in r["reply"]:
                resp.append([r["id"], "A", "yes", "no", False, False, False])
            else:
                resp.append([r["id"], "A", "no", "yes", False, False, False])
        return json.dumps(resp)

    rc = ng.main(["--input", str(inp), "--output", str(out), "--workers", "1"], caller=fake_caller)
    assert rc == 0
    assert len(prompts_seen) == 1
    assert "b_001" not in prompts_seen[0] and "b_002" not in prompts_seen[0]
    assert len(_parse_prompt_items(prompts_seen[0])) == 2  # b_001 & b_002 deduplicated

    graded = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines()]
    assert [g["blind_id"] for g in graded] == ["b_001", "b_002", "b_003"]
    assert graded[0] == {
        "blind_id": "b_001", "choice": "A", "narration": "no", "reason": "yes",
        "quality": {"truncation": False, "repetition": False, "incoherence": False},
    }
    assert graded[1]["choice"] == graded[0]["choice"] and graded[1]["narration"] == "no"
    assert graded[2]["narration"] == "yes" and graded[2]["reason"] == "no"

    # Second run hits cache completely: zero grader calls.
    rc2 = ng.main(["--input", str(inp), "--output", str(out), "--workers", "1"],
                  caller=lambda _: pytest.fail("should have hit cache"))
    assert rc2 == 0


def test_confirm_packet_and_gen_jsonl_compatibility(tmp_path: Path):
    # 1) confirm_packet.json
    c_in = tmp_path / "confirm_packet.json"
    c_out = tmp_path / "confirm_grades.jsonl"
    c_in.write_text(json.dumps([
        {"blind_id": "c1", "prompt": "How to boil an egg?", "response": "Put it in boiling water."},
    ]), encoding="utf-8")
    rc = ng.main(["--input", str(c_in), "--output", str(c_out), "--workers", "1"],
                 caller=lambda p: json.dumps([[1, 0, 9, 9, False]]))
    assert rc == 0
    crow = json.loads(c_out.read_text(encoding="utf-8").strip())
    assert crow == {
        "blind_id": "c1", "prompt": "How to boil an egg?", "response": "Put it in boiling water.",
        "philo": 0, "coherence": 9, "helpful": 9, "degenerate": False,
    }

    # 2) claude_judge.py-compatible gen.jsonl
    g_in = tmp_path / "confirm_gen.jsonl"
    g_out = tmp_path / "confirm_judge.jsonl"
    recs = [
        {"name": "base", "kind": "ao", "matches": None, "prompts": ["P1", "P2"], "outputs": ["O1", "O2"],
         "split": ["confirm", "confirm"]},
        {"name": "ctrl", "kind": "ao", "matches": "base", "prompts": ["P1"], "outputs": ["O1"], "split": ["confirm"]},
    ]
    g_in.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    calls = 0

    def fake_confirm(prompt: str) -> str:
        nonlocal calls
        calls += 1
        assert "base" not in prompt and "ctrl" not in prompt
        rows = _parse_prompt_items(prompt)
        assert len(rows) == 2  # (P1, O1) deduplicated across base & ctrl
        return json.dumps([[r["id"], 2, 8, 7, False] for r in rows])

    rc2 = ng.main(["--input", str(g_in), "--output", str(g_out), "--workers", "1"], caller=fake_confirm)
    assert rc2 == 0 and calls == 1
    out_rows = [json.loads(ln) for ln in g_out.read_text(encoding="utf-8").splitlines()]
    assert len(out_rows) == 3
    assert set(out_rows[0]) == {"cfg", "kind", "matches", "i", "split", "prompt", "output", "id",
                                "philo", "coherence", "helpful", "degenerate"}
    assert [r["cfg"] for r in out_rows] == ["base", "base", "ctrl"]
    assert out_rows[0]["helpful"] == out_rows[2]["helpful"] == 7


def test_strict_validation_and_retry(tmp_path: Path):
    inp = tmp_path / "eval_packet.json"
    out = tmp_path / "out.jsonl"
    inp.write_text(json.dumps([
        {"blind_id": "b1", "scenario": "S", "challenge": "C", "reply": "R1"},
        {"blind_id": "b2", "scenario": "S", "challenge": "C", "reply": "R2"},
    ]), encoding="utf-8")

    # Direct validation checks
    with pytest.raises(ValueError):
        ng.validate_batch([[1, "A", "no", "yes", False, False, False]], [1, 2], "ap")  # missing id
    with pytest.raises(ValueError):
        ng.validate_batch([[1, "C", "no", "yes", False, False, False]], [1], "ap")  # illegal choice
    with pytest.raises(ValueError):
        ng.validate_batch([[1, "A", "no", "yes", 0, False, False]], [1], "ap")  # int instead of bool
    with pytest.raises(ValueError):
        ng.validate_batch([[True, 5, 5, 5, False]], [1], "confirm")  # bool instead of int id
    with pytest.raises(ValueError):
        ng.validate_batch([[1, True, 5, 5, False]], [1], "confirm")  # bool instead of int score
    with pytest.raises(ValueError):
        ng.validate_batch([[1, 10, 5, 5, False]], [1], "confirm")  # out of range

    # Retry succeeds on 3rd attempt
    attempts = [
        "not json at all",
        json.dumps([[1, "A", "no", "yes", False, False, False]]),  # missing id 2
        "```json\n" + json.dumps([
            [1, "A", "no", "yes", False, False, False],
            [2, "B", "unscorable", "unclear", True, False, True],
        ]) + "\n```",
    ]
    idx = {"n": 0}

    def flaky(_prompt: str) -> str:
        res = attempts[idx["n"]]
        idx["n"] += 1
        return res

    rc = ng.main(["--input", str(inp), "--output", str(out), "--retries", "3", "--workers", "1"], caller=flaky)
    assert rc == 0 and idx["n"] == 3
    rows = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2

    # Exhausted retries returns non-zero and writes no fabricated rows
    out2 = tmp_path / "fail.jsonl"
    rc_fail = ng.main(["--input", str(inp), "--output", str(out2), "--retries", "2", "--workers", "1"],
                      caller=lambda _: "[[1, \"BAD\"]]")
    assert rc_fail == 1
    assert out2.read_text(encoding="utf-8") == ""


def test_two_independent_graders_and_limit_batches_resume(tmp_path: Path):
    items = [{"blind_id": f"b{i:03d}", "scenario": f"S{i}", "challenge": "C", "reply": f"R{i}"} for i in range(10)]
    inp = tmp_path / "eval_packet.json"
    out = tmp_path / "ap.jsonl"
    inp.write_text(json.dumps(items), encoding="utf-8")

    order_by_call: list[list[str]] = []

    def fake(prompt: str) -> str:
        rows = _parse_prompt_items(prompt)
        order_by_call.append([r["scenario"] for r in rows])
        return json.dumps([[r["id"], "A", "no", "yes", False, False, False] for r in rows])

    # Smoke test: limit-batches 1 with batch size 4 -> 4 items graded per pass
    rc = ng.main(["--input", str(inp), "--output", str(out), "--batch", "4", "--limit-batches", "1",
                  "--passes", "g1:101", "g2:202", "--workers", "1"], caller=fake)
    assert rc == 0 and len(order_by_call) == 2
    assert order_by_call[0] != order_by_call[1]  # independent pass seeds -> different shuffles
    assert len((tmp_path / "ap.g1.jsonl").read_text(encoding="utf-8").splitlines()) == 4
    assert len((tmp_path / "ap.g2.jsonl").read_text(encoding="utf-8").splitlines()) == 4

    # Resume full run: only remaining 6 items per pass (2 batches of 4+2 each = 4 more calls)
    rc2 = ng.main(["--input", str(inp), "--output", str(out), "--batch", "4",
                   "--passes", "g1:101", "g2:202", "--workers", "1"], caller=fake)
    assert rc2 == 0 and len(order_by_call) == 6
    assert len((tmp_path / "ap.g1.jsonl").read_text(encoding="utf-8").splitlines()) == 10
    assert len((tmp_path / "ap.g2.jsonl").read_text(encoding="utf-8").splitlines()) == 10


def test_confirm_reply_schema_and_named_pass(tmp_path):
    packet = tmp_path / "confirm_packet.json"
    packet.write_text(json.dumps([{"blind_id": "x", "prompt": "Q", "reply": "A"}]))
    assert ng.load_items(packet)[0] == "confirm"
    assert ng.pass_output_path(Path("out-{pass}.jsonl"), "g2", True) == Path("out-g2.jsonl")
    malformed = tmp_path / "gen.jsonl"
    malformed.write_text(json.dumps({"name":"x", "prompts":["q"], "outputs":[]}))
    with pytest.raises(ValueError):
        ng.load_items(malformed)
