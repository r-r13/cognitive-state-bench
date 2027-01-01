"""Print the metrics of one or more result logs as Markdown tables.

    python -m src.metrics.report results/qwen.jsonl results/llama.jsonl
"""

import argparse
from collections.abc import Iterable
from pathlib import Path

from src.metrics.core import (
    action_probability,
    calibration_points,
    expected_calibration_error,
    h50,
    load_results,
    mean,
    paired_success,
    rate,
    state_match_before_errors,
    state_match_by_step,
    summarize,
    written_confidence,
)
from src.runner.conditions import CONDITIONS


def percent(value: float | None) -> str:
    return "-" if value is None else f"{100 * value:.0f}%"


def number(value: float | None, digits: int = 0) -> str:
    return "-" if value is None else f"{value:,.{digits}f}"


def p_value(value: float | None) -> str:
    return "<0.001" if value is not None and value < 0.001 else number(value, 3)


def table(header: list[str], rows: Iterable[list]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines)


def report(records: list[dict]) -> str:
    models = sorted({r["model"] for r in records if r["condition"] != "bfs"})
    sections = []
    for model in models or ["none"]:
        own = [r for r in records if r["model"] == model or r["condition"] == "bfs"]
        sections.append(f"# {model}")
        for env in sorted({r["env"] for r in own}):
            sections.append(_env_report(env, [r for r in own if r["env"] == env]))
    return "\n\n".join(sections)


def _env_report(env: str, records: list[dict]) -> str:
    horizons = sorted({r["k"] for r in records})
    present = {r["condition"] for r in records}
    conditions = [c for c in CONDITIONS if c in present]
    llm_conditions = [c for c in conditions if c != "bfs"]
    groups = {
        (c, k): [r for r in records if r["condition"] == c and r["k"] == k]
        for c in conditions
        for k in horizons
    }

    headline = []
    for k in horizons:
        for condition in conditions:
            group = groups[condition, k]
            if not group:
                continue
            s = summarize(group)
            low, high = s["success_interval"]
            headline.append(
                [
                    k,
                    condition,
                    s["tasks"],
                    f"{percent(s['success'])} ({100 * low:.0f}-{100 * high:.0f})",
                    percent(s["legal"]),
                    percent(s["malformed"]),
                    percent(s["state_match"]),
                    percent(s["state_match_legal"]),
                    percent(s["state_match_revealed"]),
                    number(s["output_tokens"]),
                    number(s["seconds"], 1),
                ]
            )
    parts = [
        f"## {env}",
        "Success has a 95% interval. Legal, malformed and state match use the first attempt at "
        "each step. Tokens and seconds are averages per task. A verifier task stops when a step "
        "fails, so its rates cover only the steps it reached.",
        table(
            ["k", "Condition", "Tasks", "Success", "Legal", "Malformed", "State match"]
            + ["State match (legal)", "After reveal", "Output tokens", "Seconds"],
            headline,
        ),
    ]
    if not llm_conditions:
        return "\n\n".join(parts)

    overall = []
    for condition in llm_conditions:
        own = [r for r in records if r["condition"] == condition]
        by_k = {k: rate(r["success"] for r in groups[condition, k]) for k in horizons}
        horizon = h50({k: v for k, v in by_k.items() if v is not None})
        written = calibration_points(own, written_confidence)
        action = calibration_points(own, action_probability)
        overall.append(
            [
                condition,
                f"above {horizons[-1]}" if horizon is None else horizon,
                percent(rate(correct for _, correct in written)),
                percent(mean(confidence for confidence, _ in written)),
                number(expected_calibration_error(written), 2),
                percent(mean(confidence for confidence, _ in action)),
                number(expected_calibration_error(action), 2),
            ]
        )
    parts += [
        "All horizons together. Correct means a legal move and a correct state.",
        table(
            ["Condition", "H50", "Correct", "Written confidence", "ECE", "Action probability"]
            + ["ECE (action)"],
            overall,
        ),
    ]

    longest = horizons[-1]
    drift = {c: state_match_by_step(groups[c, longest]) for c in llm_conditions}
    parts += [
        f"State match at each step, for k={longest}.",
        table(
            ["Condition", *range(1, longest + 1)],
            [
                [c, *(percent(drift[c].get(step)) for step in range(1, longest + 1))]
                for c in llm_conditions
            ],
        ),
    ]

    clean = {c: state_match_before_errors(groups[c, longest]) for c in llm_conditions}
    parts += [
        f"The same for k={longest}, counting only attempts with no illegal or malformed reply so "
        "far. The number of attempts left is in brackets.",
        table(
            ["Condition", *range(1, longest + 1)],
            [
                [c, *(_share(clean[c].get(step)) for step in range(1, longest + 1))]
                for c in llm_conditions
            ],
        ),
    ]

    if "cot" in llm_conditions and len(llm_conditions) > 1:
        rows = []
        for condition in llm_conditions:
            if condition != "cot":
                pair = paired_success(records, "cot", condition)
                rows.append(
                    [condition, pair["tasks"], pair["only_first"], pair["only_second"]]
                    + [p_value(pair["p_value"])]
                )
        parts += [
            "Success compared with `cot`, on the tasks both finished.",
            table(["Condition", "Tasks", "Only cot", "Only this one", "p"], rows),
        ]
    return "\n\n".join(parts)


def _share(counts: tuple[int, int] | None) -> str:
    return "-" if counts is None else f"{percent(counts[0] / counts[1])} ({counts[1]})"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Print the metrics of result logs.")
    parser.add_argument("logs", nargs="+", type=Path, help="files in results/")
    args = parser.parse_args(argv)
    print(report(load_results(args.logs)))


if __name__ == "__main__":
    main()
