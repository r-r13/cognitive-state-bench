"""The benchmark's metrics, computed from result logs.

A record is one line of a log: one task under one condition, with one or more trajectories.
Rates are None when there is nothing to measure.
"""

import json
import math
from collections.abc import Callable, Iterable
from pathlib import Path

ECE_BINS = 10


def load_results(paths: Iterable[Path]) -> list[dict]:
    """Read logs without changing them, ignoring a half-written last line.

    Results that should not be averaged together are refused: the same task twice, or
    different settings.
    """
    records = []
    seen = set()
    for path in paths:
        for line in path.read_bytes().split(b"\n")[:-1]:
            record = json.loads(line)
            key = (record["task_id"], record["condition"], record["model"])
            if key in seen and record["condition"] != "bfs":
                raise ValueError(f"{path}: {key} appears twice; do not mix separate runs")
            if records and record["settings"] != records[0]["settings"]:
                raise ValueError(f"{path} was made with different settings")
            if key not in seen:
                records.append(record)
            seen.add(key)
    return records


def rate(values: Iterable[bool]) -> float | None:
    values = list(values)
    return sum(values) / len(values) if values else None


def mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return math.fsum(values) / len(values) if values else None


def wilson_interval(successes: int, total: int) -> tuple[float, float] | None:
    """95% confidence interval for a rate. Unlike the simple one, it works near 0% and 100%."""
    if total == 0:
        return None
    z = 1.959964
    p = successes / total
    centre = p + z * z / (2 * total)
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return max(0.0, (centre - margin) / scale), min(1.0, (centre + margin) / scale)


def first_attempts(records: Iterable[dict]) -> list[dict]:
    """The first reply at each step, in every trajectory. bfs has no replies."""
    return [
        turn
        for record in records
        if record["condition"] != "bfs"
        for trajectory in record["trajectories"]
        for turn in trajectory["turns"]
        if turn["attempt"] == 1
    ]


def summarize(records: list[dict]) -> dict:
    """Headline metrics and cost for one group of records."""
    turns = first_attempts(records)
    solved = sum(record["success"] for record in records)
    return {
        "tasks": len(records),
        "success": rate(record["success"] for record in records),
        "success_interval": wilson_interval(solved, len(records)),
        # Malformed replies are failed attempts, so they stay in every denominator.
        "legal": rate(turn["outcome"] == "accepted" for turn in turns),
        "malformed": rate(turn["outcome"] == "malformed" for turn in turns),
        # Once the verifier has shown the true state, the model can copy it.
        "state_match": rate(t["state_match"] for t in turns if not t["state_revealed"]),
        # An illegal move leaves the true state unchanged, so a model that believes its move
        # happened is marked wrong. Legal moves alone show tracking without that effect.
        "state_match_legal": rate(
            t["state_match"]
            for t in turns
            if t["outcome"] == "accepted" and not t["state_revealed"]
        ),
        "state_match_revealed": rate(t["state_match"] for t in turns if t["state_revealed"]),
        "output_tokens": mean(record["output_tokens"] for record in records),
        "prompt_tokens": mean(record["prompt_tokens"] for record in records),
        "seconds": mean(record["seconds"] for record in records),
    }


def state_match_by_step(records: Iterable[dict]) -> dict[int, float]:
    """State-match at each step, leaving out steps after the true state was revealed.

    Use records with a single k. Late steps exist only in long tasks, so mixing horizons
    would mix up the step with the kind of task.
    """
    by_step = {}
    for turn in first_attempts(records):
        if not turn["state_revealed"]:
            by_step.setdefault(turn["step"], []).append(turn["state_match"])
    return {step: rate(matches) for step, matches in sorted(by_step.items())}


def state_match_before_errors(records: Iterable[dict]) -> dict[int, tuple[int, int]]:
    """(matches, turns) at each step, for trajectories with no failed attempt so far.

    Until its first illegal or malformed reply, a model has played every move it believes it
    played, so a wrong state is a tracking error. Fewer trajectories remain at each step, and
    they are the ones that went well. Use records with a single k.
    """
    by_step = {}
    for record in records:
        if record["condition"] == "bfs":
            continue
        for trajectory in record["trajectories"]:
            for turn in trajectory["turns"]:
                if turn["outcome"] != "accepted":
                    break
                matches, total = by_step.get(turn["step"], (0, 0))
                by_step[turn["step"]] = (matches + turn["state_match"], total + 1)
    return dict(sorted(by_step.items()))


def h50(success_by_k: dict[int, float]) -> int | None:
    """The shortest tested horizon with success below 50%, or None if there is none."""
    return min((k for k, success in success_by_k.items() if success < 0.5), default=None)


def written_confidence(turn: dict) -> float | None:
    return turn["confidence"]


def action_probability(turn: dict) -> float | None:
    """The probability the model gave its action's tokens, at temperature 1."""
    logprob = turn["action_logprob"]
    return None if logprob is None else math.exp(logprob)


def is_correct(turn: dict) -> bool:
    """What the prompt asks the model to be confident about: a legal move and a correct state."""
    return turn["outcome"] == "accepted" and turn["state_match"]


def calibration_points(
    records: Iterable[dict], confidence: Callable[[dict], float | None]
) -> list[tuple[float, bool]]:
    """(confidence, correct) for each first attempt made before the true state was revealed.

    Replies without a readable confidence are left out.
    """
    return [
        (confidence(turn), is_correct(turn))
        for turn in first_attempts(records)
        if not turn["state_revealed"] and confidence(turn) is not None
    ]


def reliability_bins(points: Iterable[tuple[float, bool]], bins: int = ECE_BINS) -> list[dict]:
    """Group points into equal-width confidence bins, leaving out empty ones."""
    grouped = {}
    for confidence, correct in points:
        index = min(int(confidence * bins), bins - 1)  # a confidence of 1 joins the last bin
        grouped.setdefault(index, []).append((confidence, correct))
    return [
        {
            "low": index / bins,
            "high": (index + 1) / bins,
            "count": len(group),
            "confidence": mean(confidence for confidence, _ in group),
            "accuracy": rate(correct for _, correct in group),
        }
        for index, group in sorted(grouped.items())
    ]


def expected_calibration_error(
    points: Iterable[tuple[float, bool]], bins: int = ECE_BINS
) -> float | None:
    """The average gap between confidence and accuracy, weighted by bin size."""
    groups = reliability_bins(points, bins)
    total = sum(group["count"] for group in groups)
    if total == 0:
        return None
    gaps = (group["count"] * abs(group["confidence"] - group["accuracy"]) for group in groups)
    return math.fsum(gaps) / total


def paired_success(records: Iterable[dict], first: str, second: str) -> dict:
    """Compare two conditions on the tasks both have finished, for one model.

    The p-value is McNemar's exact test: if the conditions were equally good, the tasks
    solved by only one of them would split evenly.
    """
    success = {(r["condition"], r["task_id"]): r["success"] for r in records}
    shared = [
        (success[first, task_id], success[second, task_id])
        for condition, task_id in success
        if condition == first and (second, task_id) in success
    ]
    only_first = sum(a and not b for a, b in shared)
    only_second = sum(b and not a for a, b in shared)
    differing = only_first + only_second
    tail = sum(math.comb(differing, i) for i in range(min(only_first, only_second) + 1))
    return {
        "tasks": len(shared),
        "only_first": only_first,
        "only_second": only_second,
        "p_value": min(1.0, 2 * tail / 2**differing) if shared else None,
    }
