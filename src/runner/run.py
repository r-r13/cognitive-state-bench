"""Run conditions over the benchmark tasks and log every result.

    python -m src.runner.run --model mock
    python -m src.runner.run --model qwen --batch-size 8

Results go to results/<run_name>.jsonl. Running the same command again skips finished tasks.
"""

import argparse
import time
from collections.abc import Iterable, Iterator
from pathlib import Path

from src.envs.tasks import TASKS_DIR, load_tasks
from src.models.base import HF_MODELS, Model, load_model
from src.runner.conditions import CONDITIONS, Settings, best_of_n_sizes, play_all, play_bfs
from src.runner.log import append_record, recover_log

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
ENVS = ("blocksworld", "gridworld")
NO_MODEL = "none"


def select_tasks(envs: Iterable[str], horizons: list[int] | None, limit: int | None) -> list[dict]:
    """Load tasks, keeping the first `limit` for each environment and k."""
    tasks = []
    kept = {}
    for env in envs:
        for task in load_tasks(TASKS_DIR / f"{env}.jsonl"):
            group = (env, task["k"])
            if horizons and task["k"] not in horizons:
                continue
            if limit is not None and kept.get(group, 0) >= limit:
                continue
            kept[group] = kept.get(group, 0) + 1
            tasks.append(task)
    return tasks


def run(
    tasks: list[dict],
    conditions: Iterable[str],
    model: Model,
    path: Path,
    settings: Settings,
    batch_size: int = 1,
) -> None:
    """Run every unfinished (task, condition) pair and append it to the log at `path`."""
    records = recover_log(path)
    if any(record["settings"] != settings.to_dict() for record in records):
        raise ValueError(f"{path} was made with different settings; use another run name")
    done = {(r["task_id"], r["condition"], r["model"]) for r in records}

    for condition in sorted(conditions, key=CONDITIONS.index):
        name = NO_MODEL if condition == "bfs" else model.name
        sizes = {}
        if condition == "best_of_n":
            sizes = best_of_n_sizes(records, tasks, name, settings)
            _check_sizes(records, sizes, name)
        pending = [t for t in tasks if (t["task_id"], condition, name) not in done]
        for task, trajectories, seconds in _results(
            pending, condition, model, settings, sizes, batch_size
        ):
            record = {
                "task_id": task["task_id"],
                "env": task["env"],
                "k": task["k"],
                "condition": condition,
                "model": name,
                "success": any(t["success"] for t in trajectories),
                "n": len(trajectories),
                "prompt_tokens": _total(trajectories, "prompt_tokens"),
                "output_tokens": _total(trajectories, "output_tokens"),
                "seconds": round(seconds, 4),
                "settings": settings.to_dict(),
                "model_info": {} if condition == "bfs" else model.info,
                "trajectories": trajectories,
            }
            append_record(path, record)
            records.append(record)
        _print_summary(records, tasks, condition, name, len(pending))


def _results(
    tasks: list[dict],
    condition: str,
    model: Model,
    settings: Settings,
    sizes: dict,
    batch_size: int,
) -> Iterator[tuple[dict, list[dict], float]]:
    """Yield (task, trajectories, seconds) as tasks finish.

    Up to `batch_size` tasks are in play at once, each asking for its next turn. The time of
    a batch is split evenly between its tasks.
    """
    if condition == "bfs":
        for task in tasks:
            started = time.perf_counter()
            trajectories = play_bfs(task)
            yield task, trajectories, time.perf_counter() - started
        return

    waiting = list(reversed(tasks))
    active = []  # [task, generator, next request, seconds so far]
    while waiting or active:
        while waiting and len(active) < batch_size:
            task = waiting.pop()
            n = sizes.get(task["task_id"], 1)
            game = play_all(task, condition, model.name, settings, n)
            active.append([task, game, next(game), 0.0])
        started = time.perf_counter()
        generations = model.generate([request for _, _, request, _ in active])
        share = (time.perf_counter() - started) / len(active)
        still_active = []
        for (task, game, _, seconds), generation in zip(active, generations, strict=True):
            try:
                request = game.send(generation)
            except StopIteration as finished:
                yield task, finished.value, seconds + share
            else:
                still_active.append([task, game, request, seconds + share])
        active = still_active


def _check_sizes(records: list[dict], sizes: dict, model: str) -> None:
    """Stop if earlier best_of_n results used another N, e.g. for a different set of tasks."""
    for record in records:
        if record["condition"] == "best_of_n" and record["model"] == model:
            size = sizes.get(record["task_id"], record["n"])
            if record["n"] != size:
                raise ValueError(
                    f"best_of_n for {record['task_id']} was run with "
                    f"N={record['n']}, but N is now {size}; use the same tasks or another run name"
                )


def _total(trajectories: list[dict], key: str) -> int:
    return sum(turn.get(key, 0) for t in trajectories for turn in t["turns"])


def _print_summary(
    records: list[dict], tasks: list[dict], condition: str, model: str, new: int
) -> None:
    ids = {task["task_id"] for task in tasks}
    results = [
        r["success"]
        for r in records
        if r["condition"] == condition and r["model"] == model and r["task_id"] in ids
    ]
    print(
        f"{condition:<21} {sum(results):>3}/{len(results)} solved "
        f"({new} new, {len(results) - new} already done)",
        flush=True,
    )


def check_run_name(run_name: str, model: str) -> None:
    """Git ignores mock_*.jsonl, so only mock runs may use that prefix, and they must."""
    if Path(run_name).name != run_name:
        raise ValueError("the run name must not contain a path")
    if run_name.startswith("mock_") != (model == "mock"):
        raise ValueError('run names start with "mock_" for the mock model, and only for it')


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the benchmark.")
    parser.add_argument("--model", required=True, choices=["mock", *HF_MODELS])
    parser.add_argument("--run-name", help="results file name (default: the model, or mock_run)")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    parser.add_argument("--envs", nargs="+", choices=ENVS, default=ENVS)
    parser.add_argument("--horizons", nargs="+", type=int, help="values of k (default: all)")
    parser.add_argument("--limit", type=int, help="tasks per environment and k (default: all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    run_name = args.run_name or ("mock_run" if args.model == "mock" else args.model)
    try:
        check_run_name(run_name, args.model)
    except ValueError as error:
        parser.error(str(error))
    path = RESULTS_DIR / f"{run_name}.jsonl"
    run(
        select_tasks(args.envs, args.horizons, args.limit),
        args.conditions,
        load_model(args.model),
        path,
        Settings(seed=args.seed),
        args.batch_size,
    )
    print(f"Results: {path}")


if __name__ == "__main__":
    main()
