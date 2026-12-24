"""Load benchmark tasks and rebuild their worlds."""

import json
from pathlib import Path

from src.envs.blocksworld import BlocksWorld
from src.envs.gridworld import GridWorld

TASKS_DIR = Path(__file__).resolve().parents[2] / "data" / "tasks"


def load_tasks(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def world_from_task(task: dict) -> BlocksWorld | GridWorld:
    if task["env"] == "blocksworld":
        return BlocksWorld(start=task["start"], goal=task["goal"])
    return GridWorld(
        walls=frozenset(tuple(cell) for cell in task["walls"]),
        start=tuple(task["start"]),
        goal=tuple(task["goal"]),
        patrols=tuple(tuple(tuple(cell) for cell in patrol) for patrol in task["patrols"]),
    )
