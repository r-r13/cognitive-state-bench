"""Tests for the runner: every condition, the prompts, logging and crash recovery."""

import json
import subprocess
import sys
from collections import Counter
from dataclasses import replace

import pytest

from src.envs.tasks import TASKS_DIR, load_tasks, world_from_task
from src.models.base import Generation
from src.models.mock import MockModel
from src.runner import run as runner
from src.runner.prompts import REASONING_REMINDER
from src.runner.conditions import (
    CONDITIONS,
    Settings,
    action_logprob,
    best_of_n_sizes,
    parse_output,
    play,
    play_bfs,
)
from src.runner.log import append_record, recover_log

BLOCKS = load_tasks(TASKS_DIR / "blocksworld.jsonl")
GRIDS = load_tasks(TASKS_DIR / "gridworld.jsonl")
COT_CONDITIONS = ("cot", "verifier_binary", "verifier_explanatory", "best_of_n")

# B on A, C on the table. Goal: B on C, in 2 steps.
TASK = {
    "task_id": "tiny",
    "env": "blocksworld",
    "k": 2,
    "start": {"on": {"A": "table", "B": "A", "C": "table"}},
    "goal": {"on": {"A": "table", "B": "C", "C": "table"}},
}
START = TASK["start"]
HOLDING = {"on": {"A": "table", "B": "hand", "C": "table"}}
GOAL = TASK["goal"]


def reply(action, state, step=1, confidence=0.9):
    turn = {"step": step, "action": action, "state": state, "confidence": confidence}
    return json.dumps(turn)


GOOD_1 = reply("unstack(B, A)", HOLDING)
GOOD_2 = reply("stack(B, C)", GOAL, step=2)
ILLEGAL = reply("pick_up(A)", {"on": {"A": "hand", "B": "table", "C": "table"}})


def play_script(condition, replies, task=TASK):
    """Play one trajectory with fixed replies. Return its log and the requests made."""
    game = play(task, condition, "scripted", Settings())
    requests = [next(game)]
    for text in replies:
        try:
            requests.append(game.send(Generation(text, prompt_tokens=10, output_tokens=5)))
        except StopIteration as finished:
            assert text is replies[-1], "the game ended before the script did"
            assert len(replies) == len(requests)
            return finished.value, requests
    raise AssertionError("the script ended before the game did")


def outcomes(log):
    return [(t["step"], t["attempt"], t["outcome"]) for t in log["turns"]]


# --------------------------------------------------------------------------- parsing


@pytest.mark.parametrize(
    "text",
    [
        GOOD_1,
        f"I hold B next, so {{B}} moves.\n{GOOD_1}",
        f"```json\n{GOOD_1}\n```",
        f"First idea: {ILLEGAL}\nBetter: {GOOD_1}",
    ],
)
def test_parse_output_reads_the_last_json_object(text):
    assert parse_output(text) == json.loads(GOOD_1)


@pytest.mark.parametrize("confidence", [0, 1, 0.0, 1.0, 0.35])
def test_parse_output_accepts_confidence_from_0_to_1(confidence):
    assert parse_output(reply("up", {}, confidence=confidence))["confidence"] == confidence


@pytest.mark.parametrize(
    "text",
    [
        "",
        "unstack(B, A)",
        "[1, 2]",
        "{" * 5000,
        GOOD_1[:-1],
        f"{ILLEGAL}\nBetter: {GOOD_1[:-1]}",
        '{"action": "up", "state": {}, "confidence": 0.5}',
        '{"step": "1", "action": "up", "state": {}, "confidence": 0.5}',
        '{"step": true, "action": "up", "state": {}, "confidence": 0.5}',
        '{"step": 1, "action": ["up"], "state": {}, "confidence": 0.5}',
        '{"step": 1, "action": "up", "state": "same", "confidence": 0.5}',
        '{"step": 1, "action": "up", "state": {}}',
        '{"step": 1, "action": "up", "state": {}, "confidence": "high"}',
        '{"step": 1, "action": "up", "state": {}, "confidence": true}',
        '{"step": 1, "action": "up", "state": {}, "confidence": 90}',
        '{"step": 1, "action": "up", "state": {}, "confidence": NaN}',
    ],
)
def test_parse_output_rejects_broken_format(text):
    with pytest.raises(ValueError, match="^Malformed output"):
        parse_output(text)


# --------------------------------------------------------------------------- log-probabilities


def with_logprobs(*tokens):
    """A reply made of these tokens. Token i has log-probability -(2 ** i)."""
    logprobs = tuple(-float(2**i) for i in range(len(tokens)))
    return Generation("".join(tokens), 1, len(tokens), tokens, logprobs)


def test_action_logprob_adds_up_only_the_action_tokens():
    tokens = ('{"', "action", '": ', '"un', "stack", "(B", ", A", ')", ', '"state": {}}', "")
    assert action_logprob(with_logprobs(*tokens)) == (-(8 + 16 + 32 + 64 + 128), 5)


def test_action_logprob_uses_the_last_action():
    draft = ('{"action": "', "up", '"} ')
    final = ('{"action": "', "down", '"}')
    assert action_logprob(with_logprobs(*draft, *final)) == (-16, 1)


def test_action_logprob_ignores_split_characters_before_the_action():
    # Tokens that hold half a character each decode to a replacement character.
    tokens = ("\ufffd", "\ufffd", ' {"action": "', "up", '"}')
    generation = with_logprobs(*tokens)
    text = '\u00e9 {"action": "up"}'
    assert action_logprob(replace(generation, text=text)) == (-8, 1)


def test_action_logprob_is_none_when_it_cannot_be_measured():
    assert action_logprob(Generation('{"action": "up"}', 1, 1)) is None
    assert action_logprob(with_logprobs("no", " action")) is None
    split_after = with_logprobs('{"action": "', "up", '"} ', "\ufffd", "\ufffd")
    text = '{"action": "up"} \u00e9'
    assert action_logprob(replace(split_after, text=text)) is None


# --------------------------------------------------------------------------- prompts


@pytest.mark.parametrize("task", [BLOCKS[0], GRIDS[0]], ids=["blocksworld", "gridworld"])
def test_prompts_differ_only_in_reasoning(task):
    first = {c: next(play(task, c, "m", Settings())) for c in ("direct", *COT_CONDITIONS)}
    assert len({str(first[c]) for c in COT_CONDITIONS}) == 1
    direct, cot = (first[c].messages[0]["content"] for c in ("direct", "cot"))
    assert "Think step by step" in cot and "Think step by step" not in direct
    assert "no other text" in direct and "no other text" not in cot
    for prompt in (direct, cot):
        assert json.dumps(task["optimal_plan"]) not in prompt
        assert "optimal" not in prompt
        assert "without_obstacles" not in prompt


def test_every_condition_explains_how_to_write_a_held_block():
    for condition in ("direct", *COT_CONDITIONS):
        prompt = next(play(BLOCKS[0], condition, "m", Settings())).messages[0]["content"]
        assert 'If you hold X, write "X": "hand" inside "on". Do not add any other field' in prompt


def test_every_request_uses_temperature_07():
    for condition in ("direct", *COT_CONDITIONS):
        _, requests = play_script(condition, [GOOD_1, GOOD_2])
        assert {request.temperature for request in requests} == {0.7}


# --------------------------------------------------------------------------- conditions


@pytest.mark.parametrize("condition", ["direct", *COT_CONDITIONS])
def test_perfect_play_succeeds(condition):
    log, requests = play_script(condition, [GOOD_1, GOOD_2])
    assert log["success"] is True
    assert outcomes(log) == [(1, 1, "accepted"), (2, 1, "accepted")]
    assert [t["true_state"] for t in log["turns"]] == [HOLDING, GOAL]
    assert all(t["state_match"] and not t["state_revealed"] for t in log["turns"])
    assert requests[1].messages[1:] == (
        {"role": "assistant", "content": GOOD_1},
        {
            "role": "user",
            "content": "Give step 2 of 2."
            + ("" if condition == "direct" else f" {REASONING_REMINDER}"),
        },
    )


@pytest.mark.parametrize("condition", ["direct", "cot", "best_of_n"])
@pytest.mark.parametrize(
    "bad, outcome",
    [(ILLEGAL, "illegal"), ("no idea", "malformed"), (reply("fly(B)", START), "malformed")],
)
def test_without_a_verifier_play_continues_silently(condition, bad, outcome):
    log, requests = play_script(condition, [bad, GOOD_1])
    assert log["success"] is False
    assert outcomes(log) == [(1, 1, outcome), (2, 1, "accepted")]
    # The failed move changed nothing, and the next legal one still applied.
    assert [t["true_state"] for t in log["turns"]] == [START, HOLDING]
    # The model is not told that anything went wrong.
    reminder = "" if condition == "direct" else f" {REASONING_REMINDER}"
    assert requests[1].messages[-1]["content"] == f"Give step 2 of 2.{reminder}"


def test_illegal_move_is_scored_against_the_unchanged_state():
    log, _ = play_script("cot", [ILLEGAL, reply("pick_up(A)", START, step=2)])
    assert [t["state_match"] for t in log["turns"]] == [False, True]


def test_legal_move_with_a_wrong_state_is_accepted_but_does_not_match():
    log, _ = play_script("cot", [reply("unstack(B, A)", START), GOOD_2])
    assert log["success"] is True
    assert [t["state_match"] for t in log["turns"]] == [False, True]


def test_binary_verifier_says_only_that_the_move_was_invalid():
    log, requests = play_script("verifier_binary", [ILLEGAL, "no idea", GOOD_1, GOOD_2])
    assert log["success"] is True
    assert outcomes(log) == [
        (1, 1, "illegal"),
        (1, 2, "malformed"),
        (1, 3, "accepted"),
        (2, 1, "accepted"),
    ]
    feedback = [request.messages[-1]["content"] for request in requests[1:]]
    assert feedback == [f"Invalid move. Give step 1 of 2 again. {REASONING_REMINDER}"] * 2 + [
        f"Give step 2 of 2. {REASONING_REMINDER}"
    ]
    assert not any(t["state_revealed"] for t in log["turns"])


def test_explanatory_verifier_gives_the_rule_and_the_true_state():
    log, requests = play_script("verifier_explanatory", [ILLEGAL, "no idea", GOOD_1, GOOD_2])
    assert log["success"] is True
    assert requests[1].messages[-1]["content"] == (
        "Invalid move. A must be clear, but B is on it. "
        f"The current state is {json.dumps(START)}. Give step 1 of 2 again. {REASONING_REMINDER}"
    )
    assert "Malformed output" in requests[2].messages[-1]["content"]
    assert [t["state_revealed"] for t in log["turns"]] == [False, True, True, True]


@pytest.mark.parametrize("condition", ["verifier_binary", "verifier_explanatory"])
def test_verifier_stops_after_four_failed_attempts(condition):
    log, _ = play_script(condition, [ILLEGAL] * 4)
    assert log["success"] is False
    assert outcomes(log) == [(1, attempt, "illegal") for attempt in (1, 2, 3, 4)]


def test_verifier_allows_four_attempts_on_every_step():
    script = [ILLEGAL] * 3 + [GOOD_1] + [ILLEGAL] * 3 + [GOOD_2]
    log, _ = play_script("verifier_binary", script)
    assert log["success"] is True


def test_rejected_gridworld_move_does_not_advance_the_clock():
    task, illegal = next(
        (task, action)
        for task in GRIDS
        for action in ("up", "down", "left", "right")
        if not world_from_task(task).verify(world_from_task(task).initial_state(), action)[0]
    )
    world = world_from_task(task)
    start = world.initial_state()
    script = [reply(illegal, start)]
    state = start
    for step, action in enumerate(task["optimal_plan"], start=1):
        state = world.apply_action(state, action)
        script.append(reply(action, state, step))
    log, _ = play_script("verifier_binary", script, task)
    assert log["turns"][0]["true_state"] == start
    assert log["success"] is True


def test_seeds_are_shared_across_conditions_but_not_across_requests():
    seeds = {
        c: [r.seed for r in play_script(c, [ILLEGAL, GOOD_1, GOOD_2])[1]]
        for c in ("verifier_binary", "verifier_explanatory")
    }
    assert seeds["verifier_binary"] == seeds["verifier_explanatory"]
    assert len(set(seeds["verifier_binary"])) == 3
    cot = next(play(TASK, "cot", "scripted", Settings())).seed
    assert cot == seeds["verifier_binary"][0]
    others = [
        next(play(TASK, "cot", "other", Settings())).seed,
        next(play(TASK, "cot", "scripted", Settings(seed=1))).seed,
        next(play({**TASK, "task_id": "x"}, "cot", "scripted", Settings())).seed,
        next(play(TASK, "best_of_n", "scripted", Settings(), trajectory=1)).seed,
    ]
    assert len({cot, *others}) == 5


def test_bfs_solves_every_task_in_k_steps():
    for task in BLOCKS + GRIDS:
        [log] = play_bfs(task)
        assert log["success"] and len(log["turns"]) == task["k"]


# --------------------------------------------------------------------------- best of n


def sizes_for(cot, verifier, count=50, seed=0):
    """Assign N to `count` tasks whose cot and verifier runs cost these tokens each."""
    tasks = [{"task_id": f"t{i}", "env": "gridworld", "k": 4} for i in range(count)]
    records = [
        {"task_id": t["task_id"], "condition": condition, "model": "m", "output_tokens": tokens}
        for t in tasks
        for condition, tokens in (("cot", cot), ("verifier_binary", verifier))
    ]
    return best_of_n_sizes(records, tasks, "m", Settings(seed=seed))


@pytest.mark.parametrize(
    "verifier, expected",
    [
        (100, {1: 50}),
        (110, {1: 45, 2: 5}),
        (150, {1: 25, 2: 25}),
        (200, {2: 50}),
        (330, {3: 35, 4: 15}),
        (50, {1: 50}),
    ],
)
def test_best_of_n_mixes_two_sizes_to_match_the_verifier_budget(verifier, expected):
    sizes = sizes_for(100, verifier)
    assert Counter(sizes.values()) == expected
    if verifier >= 100:
        assert sum(sizes.values()) * 100 == 50 * verifier


def test_best_of_n_extra_trajectories_depend_only_on_the_seed():
    chosen = {task_id for task_id, n in sizes_for(100, 130).items() if n == 2}
    assert chosen == {task_id for task_id, n in sizes_for(200, 260).items() if n == 2}
    assert chosen != {task_id for task_id, n in sizes_for(100, 130, seed=1).items() if n == 2}
    assert chosen != {f"t{i}" for i in range(15)}


def test_best_of_n_sizes_each_group_separately():
    tasks = [{"task_id": f"k{k}", "env": "gridworld", "k": k} for k in (2, 4)]
    cost = {("k2", "cot"): 10, ("k2", "verifier_binary"): 10}
    cost |= {("k4", "cot"): 10, ("k4", "verifier_binary"): 30}
    records = [
        {"task_id": i, "condition": c, "model": "m", "output_tokens": n}
        for (i, c), n in cost.items()
    ]
    assert best_of_n_sizes(records, tasks, "m", Settings()) == {"k2": 1, "k4": 3}


def test_best_of_n_needs_the_other_results_first(tmp_path):
    with pytest.raises(ValueError, match="needs cot results"):
        runner.run([TASK], ["best_of_n"], MockModel(), tmp_path / "log.jsonl", Settings())


class ScriptedModel:
    """Fails its first game, then plays perfectly."""

    name = "scripted"
    info = {}

    def __init__(self, replies):
        self.replies = list(replies)

    def generate(self, requests):
        return [Generation(self.replies.pop(0), 10, 5) for _ in requests]


def test_best_of_n_succeeds_if_any_trajectory_does(tmp_path):
    path = tmp_path / "log.jsonl"
    cot = [ILLEGAL, ILLEGAL]
    verifier = [ILLEGAL, ILLEGAL, GOOD_1, GOOD_2]  # twice the cost of cot, so N = 2
    best_of_n = [ILLEGAL, ILLEGAL, GOOD_1, GOOD_2]
    model = ScriptedModel(cot + verifier + best_of_n)
    runner.run([TASK], ["best_of_n", "verifier_binary", "cot"], model, path, Settings())
    records = recover_log(path)
    assert [(r["condition"], r["n"], r["success"]) for r in records] == [
        ("cot", 1, False),
        ("verifier_binary", 1, True),
        ("best_of_n", 2, True),
    ]
    assert [t["success"] for t in records[2]["trajectories"]] == [False, True]
    assert records[2]["output_tokens"] == 20
    assert model.replies == []


# --------------------------------------------------------------------------- logging


def test_recover_log_drops_only_a_half_written_last_line(tmp_path):
    path = tmp_path / "log.jsonl"
    assert recover_log(path) == []
    append_record(path, {"a": 1})
    append_record(path, {"a": 2})
    whole = path.read_bytes()
    path.write_bytes(whole + b'{"a": 3')
    assert recover_log(path) == [{"a": 1}, {"a": 2}]
    assert path.read_bytes() == whole
    append_record(path, {"a": 3})
    assert recover_log(path) == [{"a": 1}, {"a": 2}, {"a": 3}]


def test_recover_log_reports_damage_elsewhere(tmp_path):
    path = tmp_path / "log.jsonl"
    path.write_bytes(b'{"a": 1}\n{"a": \n{"a": 3}\n')
    with pytest.raises(ValueError, match="line 2"):
        recover_log(path)
    assert path.read_bytes().endswith(b'{"a": 3}\n')


def small_sample():
    return [task for tasks in (BLOCKS, GRIDS) for task in tasks if task["task_id"][-3:] < "003"]


def without_time(records):
    """Drop timings and order, which depend on the machine and the batch size."""
    records = [{**record, "seconds": None} for record in records]
    return sorted(records, key=lambda r: (r["condition"], r["task_id"]))


def test_full_mock_run_resumes_and_does_not_depend_on_batching(tmp_path):
    tasks = small_sample()
    whole = tmp_path / "whole.jsonl"
    runner.run(tasks, CONDITIONS, MockModel(), whole, Settings())
    records = recover_log(whole)
    assert len(records) == len(tasks) * len(CONDITIONS)
    assert len({(r["task_id"], r["condition"], r["model"]) for r in records}) == len(records)
    assert all(r["success"] for r in records if r["condition"] == "bfs")
    seen = {t["outcome"] for r in records if r["condition"] != "bfs" for t in r["trajectories"][0]["turns"]}
    assert seen == {"accepted", "illegal", "malformed"}
    for record in records:
        for turn in record["trajectories"][0]["turns"]:
            if turn.get("action") and record["condition"] != "bfs":
                assert turn["action_logprob"] < 0 and turn["action_tokens"] > 0

    # Running again adds nothing.
    before = whole.read_bytes()
    runner.run(tasks, CONDITIONS, MockModel(), whole, Settings())
    assert whole.read_bytes() == before

    # A crash in the middle of a line, then a restart with another batch size.
    crashed = tmp_path / "crashed.jsonl"
    crashed.write_bytes(before[: len(before) * 2 // 3])
    runner.run(tasks, CONDITIONS, MockModel(), crashed, Settings(), batch_size=7)
    assert without_time(recover_log(crashed)) == without_time(records)


def test_results_are_saved_after_every_task(tmp_path):
    path = tmp_path / "log.jsonl"
    model = ScriptedModel([GOOD_1, GOOD_2, GOOD_1])  # runs out during the second task
    with pytest.raises(IndexError):
        runner.run([TASK, {**TASK, "task_id": "b"}], ["cot"], model, path, Settings())
    assert [r["task_id"] for r in recover_log(path)] == ["tiny"]


def test_a_log_cannot_mix_settings_or_n(tmp_path):
    path = tmp_path / "log.jsonl"
    runner.run([TASK], ["cot", "verifier_binary", "best_of_n"], MockModel(), path, Settings())
    with pytest.raises(ValueError, match="different settings"):
        runner.run([TASK], ["cot"], MockModel(), path, Settings(seed=1))

    records = recover_log(path)
    records[-1]["n"] += 1
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    with pytest.raises(ValueError, match="was run with"):
        runner.run([TASK], ["best_of_n"], MockModel(), path, Settings())


# --------------------------------------------------------------------------- command line


def test_command_line_runs_the_selected_tasks(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)
    runner.main(
        "--model mock --run-name mock_x --conditions cot bfs --horizons 2 6 --limit 2".split()
    )
    records = recover_log(tmp_path / "mock_x.jsonl")
    assert len(records) == 2 * 2 * 2 * 2  # conditions, environments, horizons, tasks
    assert {r["k"] for r in records} == {2, 6}
    assert "8 new, 0 already done" in capsys.readouterr().out


@pytest.mark.parametrize(
    "name, model, is_valid",
    [
        ("mock_a", "mock", True),
        ("official", "qwen", True),
        ("official", "mock", False),
        ("mock_a", "qwen", False),
        ("../mock_a", "mock", False),
    ],
)
def test_run_names_keep_mock_and_official_logs_apart(name, model, is_valid):
    if is_valid:
        runner.check_run_name(name, model)
    else:
        with pytest.raises(ValueError):
            runner.check_run_name(name, model)


def test_mock_runs_never_import_gpu_packages():
    code = (
        "import sys, src.runner.run as r; r.load_model('mock');"
        "sys.exit(any(m in sys.modules for m in ('torch', 'transformers')))"
    )
    assert subprocess.run([sys.executable, "-c", code], cwd=TASKS_DIR.parents[1]).returncode == 0
