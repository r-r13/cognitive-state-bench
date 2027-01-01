"""Tests for the metrics, against small logs with answers worked out by hand."""

import json
import math

import pytest

from src.envs.tasks import TASKS_DIR, load_tasks
from src.metrics.core import (
    action_probability,
    calibration_points,
    expected_calibration_error,
    h50,
    load_results,
    paired_success,
    reliability_bins,
    state_match_before_errors,
    state_match_by_step,
    summarize,
    wilson_interval,
    written_confidence,
)
from src.metrics.report import main, p_value, report
from src.models.mock import MockModel
from src.runner.conditions import CONDITIONS, Settings
from src.runner.log import append_record
from src.runner.run import run


def turn(step=1, attempt=1, outcome="accepted", match=True, revealed=False, confidence=0.9, p=0.5):
    return {
        "step": step,
        "attempt": attempt,
        "outcome": outcome,
        "state_match": match,
        "state_revealed": revealed,
        "confidence": confidence,
        "action_logprob": None if p is None else math.log(p),
    }


def record(turns, task_id="t1", condition="cot", success=False, k=2, **extra):
    return {
        "task_id": task_id,
        "env": "blocksworld",
        "k": k,
        "condition": condition,
        "model": "m",
        "success": success,
        "output_tokens": 100,
        "prompt_tokens": 1000,
        "seconds": 2.0,
        "settings": {"seed": 0},
        "trajectories": [{"success": success, "turns": turns}],
        **extra,
    }


def test_rates_use_first_attempts_and_count_malformed_replies():
    turns = [
        turn(1, 1, "illegal", match=False),
        turn(1, 2, "accepted"),  # a retry, which must not count
        turn(2, 1, "malformed", match=False, confidence=None, p=None),
        turn(3, 1, "accepted"),
        turn(4, 1, "accepted", match=False),
    ]
    summary = summarize([record(turns, condition="verifier_binary")])
    assert summary["legal"] == 2 / 4
    assert summary["malformed"] == 1 / 4
    assert summary["state_match"] == 1 / 4


def test_steps_after_a_reveal_are_kept_apart():
    turns = [
        turn(1, 1, "illegal", match=False),
        turn(1, 2, revealed=True),
        turn(2, 1, revealed=True),
        turn(3, 1, revealed=True, match=False),
    ]
    records = [record(turns, condition="verifier_explanatory")]
    summary = summarize(records)
    assert summary["state_match"] == 0
    assert summary["state_match_revealed"] == 1 / 2
    assert summary["legal"] == 2 / 3
    assert state_match_by_step(records) == {1: 0}
    assert len(calibration_points(records, written_confidence)) == 1


def test_success_and_cost_are_per_task():
    records = [
        record([turn()], "a", success=True, output_tokens=100, seconds=1.0),
        record([turn()], "b", success=False, output_tokens=300, seconds=4.0),
    ]
    summary = summarize(records)
    assert (summary["tasks"], summary["success"]) == (2, 0.5)
    assert (summary["output_tokens"], summary["seconds"]) == (200, 2.5)


def test_every_best_of_n_trajectory_counts():
    both = [{"success": False, "turns": [turn(match=False)]}, {"success": True, "turns": [turn()]}]
    summary = summarize([record([], condition="best_of_n", success=True, trajectories=both)])
    assert summary["state_match"] == 0.5


def test_bfs_has_success_but_no_reply_metrics():
    bfs = record([{"step": 1, "action": "pick_up(A)"}], condition="bfs", success=True)
    summary = summarize([bfs])
    assert summary["success"] == 1
    assert summary["legal"] is summary["state_match"] is None


def test_state_match_by_step():
    records = [
        record([turn(1), turn(2, match=False)], "a"),
        record([turn(1), turn(2)], "b"),
    ]
    assert state_match_by_step(records) == {1: 1.0, 2: 0.5}


def test_state_match_on_legal_moves_only():
    turns = [
        turn(1),
        turn(2, match=False),
        turn(3, outcome="illegal", match=False),
        turn(4, outcome="malformed", match=False),
        turn(5, revealed=True),
    ]
    summary = summarize([record(turns)])
    assert summary["state_match"] == 1 / 4
    assert summary["state_match_legal"] == 1 / 2


def test_state_match_before_errors_stops_at_the_first_failed_attempt():
    records = [
        record([turn(1), turn(2, match=False), turn(3)], "a"),
        record([turn(1), turn(2, outcome="illegal", match=False), turn(3)], "b"),
        # A retry does not bring a trajectory back.
        record([turn(1, outcome="malformed", match=False), turn(1, 2), turn(2)], "c"),
        record([{"step": 1, "action": "up"}], "d", condition="bfs"),
    ]
    assert state_match_before_errors(records) == {1: (2, 2), 2: (0, 1), 3: (1, 1)}


def test_wilson_interval_matches_published_values():
    # Newcombe (1998), Table I, method 3.
    assert wilson_interval(81, 263) == pytest.approx((0.2553, 0.3662), abs=5e-5)
    assert wilson_interval(15, 148) == pytest.approx((0.0624, 0.1605), abs=5e-5)
    assert wilson_interval(0, 20) == pytest.approx((0.0, 0.1611), abs=5e-5)
    assert wilson_interval(0, 0) is None


@pytest.mark.parametrize(
    "success, expected",
    [
        ({2: 0.9, 4: 0.6, 6: 0.4, 8: 0.1}, 6),
        ({2: 0.9, 4: 0.5}, None),  # exactly half is not below half
        ({8: 0.0, 2: 0.3}, 2),
        ({2: 0.9, 4: 0.4, 6: 0.6}, 4),
        ({}, None),
    ],
)
def test_h50(success, expected):
    assert h50(success) == expected


def test_calibration_error():
    # 0.8-0.9: confidence 0.8, accuracy 0.5. Last bin: confidence 1, accuracy 0.
    points = [(0.8, True), (0.8, False), (1.0, False), (1.0, False)]
    assert expected_calibration_error(points) == pytest.approx((2 * 0.3 + 2 * 1.0) / 4)
    assert expected_calibration_error([(1.0, True), (0.0, False)]) == 0
    assert expected_calibration_error([]) is None
    bins = reliability_bins([(0.0, False), (0.95, True), (1.0, True)])
    assert [(b["low"], b["high"], b["count"]) for b in bins] == [(0.0, 0.1, 1), (0.9, 1.0, 2)]


def test_calibration_needs_a_legal_move_and_a_correct_state():
    turns = [
        turn(1),
        turn(2, match=False),
        turn(3, outcome="illegal"),
        turn(4, outcome="malformed", match=False, confidence=None, p=None),
    ]
    records = [record(turns)]
    correct = [True, False, False]
    assert calibration_points(records, written_confidence) == [(0.9, c) for c in correct]
    points = calibration_points(records, action_probability)
    assert [c for _, c in points] == correct
    assert [p for p, _ in points] == pytest.approx([0.5] * 3)


def test_paired_success():
    records = [record([turn()], str(i), "cot", success=i < 1) for i in range(8)]
    records += [record([turn()], str(i), "verifier_binary", success=i > 1) for i in range(8)]
    records.append(record([turn()], "only cot ran this", "cot", success=True))
    pair = paired_success(records, "cot", "verifier_binary")
    # 1 against 6. Two-sided binomial: 2 * (1 + 7) / 2**7.
    assert pair == {"tasks": 8, "only_first": 1, "only_second": 6, "p_value": 0.125}
    assert paired_success(records, "cot", "direct")["p_value"] is None


def test_tiny_p_values_are_not_shown_as_zero():
    assert [p_value(p) for p in (0.0004, 0.0312, None)] == ["<0.001", "0.031", "-"]


def write(path, *records):
    for item in records:
        append_record(path, item)
    return path


def test_loading_leaves_a_half_written_log_unchanged(tmp_path):
    path = write(tmp_path / "log.jsonl", record([turn()]))
    with path.open("ab") as file:
        file.write(b'{"task_id": "t2", "cond')
    before = path.read_bytes()
    assert len(load_results([path])) == 1
    assert path.read_bytes() == before


def test_loading_refuses_to_mix_runs(tmp_path):
    first = write(tmp_path / "a.jsonl", record([turn()]))
    again = write(tmp_path / "b.jsonl", record([turn()]))
    other = write(tmp_path / "c.jsonl", record([turn()], "t2", settings={"seed": 1}))
    with pytest.raises(ValueError, match="twice"):
        load_results([first, again])
    with pytest.raises(ValueError, match="different settings"):
        load_results([first, other])


def test_logs_of_two_models_may_share_bfs_results(tmp_path):
    bfs = record([], condition="bfs", success=True, model="none")
    first = write(tmp_path / "a.jsonl", bfs, record([turn()], model="qwen"))
    second = write(tmp_path / "b.jsonl", bfs, record([turn()], model="llama"))
    records = load_results([first, second])
    assert [r["model"] for r in records] == ["none", "qwen", "llama"]
    text = report(records)
    assert "# qwen" in text and "# llama" in text


def test_report_on_a_real_mock_run(tmp_path, capsys):
    tasks = [
        task
        for env in ("blocksworld", "gridworld")
        for task in load_tasks(TASKS_DIR / f"{env}.jsonl")
        if task["k"] in (2, 4)
    ][::20]
    path = tmp_path / "log.jsonl"
    run(tasks, CONDITIONS, MockModel(), path, Settings(), batch_size=4)
    capsys.readouterr()
    main([str(path)])
    text = capsys.readouterr().out
    assert "## blocksworld" in text and "## gridworld" in text
    assert all(f"| {condition} |" in text for condition in CONDITIONS)
    # Recount one cell straight from the file.
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    group = [r for r in lines if (r["env"], r["k"], r["condition"]) == ("gridworld", 4, "cot")]
    turns = [t for r in group for t in r["trajectories"][0]["turns"]]
    legal = sum(t["outcome"] == "accepted" for t in turns) / len(turns)
    [row] = [
        line for line in text.split("## gridworld")[1].splitlines() if line.startswith("| 4 | cot")
    ]
    assert row.split(" | ")[4] == f"{100 * legal:.0f}%"
