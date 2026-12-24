"""Generate the benchmark tasks: 50 per environment for each horizon k.

    python -m src.envs.generate_tasks

Writes data/tasks/blocksworld.jsonl and data/tasks/gridworld.jsonl. The same seed always
gives the same files.
"""

import argparse
import json
import random
from collections import deque
from itertools import product
from pathlib import Path

from src.envs import blocksworld
from src.envs.gridworld import MOVES, SIZE, Cell, GridWorld
from src.envs.tasks import TASKS_DIR, load_tasks

HORIZONS = (2, 4, 6, 8, 10)
TASKS_PER_HORIZON = 50
NUM_BLOCKS = 4
DEFAULT_SEED = 0

CELLS = tuple(product(range(SIZE), repeat=2))


def blocksworld_tasks(k: int, count: int, seed: int, num_blocks: int = NUM_BLOCKS) -> list[dict]:
    """Sample distinct (start, goal) pairs, hand empty in both, exactly k steps apart."""
    rng = random.Random(f"{seed}-blocksworld-{num_blocks}-{k}")
    states = _hand_empty_states("ABCDEF"[:num_blocks])
    pairs = list(product(range(len(states)), repeat=2))
    rng.shuffle(pairs)
    tasks = []
    for start, goal in pairs:
        if len(tasks) == count:
            break
        plan = blocksworld.solve_bfs(states[start], states[goal])
        if len(plan) == k:
            tasks.append(
                {
                    "task_id": f"blocksworld_k{k:02d}_{len(tasks):03d}",
                    "env": "blocksworld",
                    "k": k,
                    "num_blocks": num_blocks,
                    "start": states[start],
                    "goal": states[goal],
                    "optimal_plan": plan,
                }
            )
    if len(tasks) < count:
        raise ValueError(f"only {len(tasks)} tasks exist for k={k} with {num_blocks} blocks")
    return tasks


def gridworld_tasks(k: int, count: int, seed: int) -> list[dict]:
    """Sample distinct worlds with a shortest solution of k steps where obstacles matter."""
    rng = random.Random(f"{seed}-gridworld-{k}")
    tasks = []
    seen = set()
    while len(tasks) < count:
        world = _random_world(rng, k)
        if world is None or world in seen:
            continue
        # Cheap checks first: obstacles never shorten a route, so skip goals beyond k steps.
        shortest = _distances_without_obstacles(world).get(world.start)
        if shortest is None or shortest > k or not obstacles_matter(world):
            continue
        plan = world.solve_bfs()
        if plan is None or len(plan) != k:
            continue
        seen.add(world)
        tasks.append(
            {
                "task_id": f"gridworld_k{k:02d}_{len(tasks):03d}",
                "env": "gridworld",
                "k": k,
                "walls": sorted(world.walls),
                "start": world.start,
                "goal": world.goal,
                "patrols": world.patrols,
                "steps_without_obstacles": shortest,
                "optimal_plan": plan,
            }
        )
    return tasks


def obstacles_matter(world: GridWorld) -> bool:
    """Whether some route that is shortest without obstacles collides with one."""
    distance = _distances_without_obstacles(world)
    states = {world.start: world.initial_state()}
    for remaining in range(distance[world.start], 0, -1):
        next_states = {}
        for cell, state in states.items():
            for action, (d_row, d_col) in MOVES.items():
                target = (cell[0] + d_row, cell[1] + d_col)
                if distance.get(target) != remaining - 1:
                    continue
                if not world.verify(state, action)[0]:
                    return True
                next_states[target] = world.apply_action(state, action)
        states = next_states
    return False


def write_tasks(path: Path, tasks: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as file:
        for task in tasks:
            file.write(json.dumps(task) + "\n")


def generate(out_dir: Path, seed: int = DEFAULT_SEED) -> list[Path]:
    """Write both task files and return their paths."""
    paths = []
    for name, make in (("blocksworld", blocksworld_tasks), ("gridworld", gridworld_tasks)):
        tasks = [task for k in HORIZONS for task in make(k, TASKS_PER_HORIZON, seed)]
        paths.append(out_dir / f"{name}.jsonl")
        write_tasks(paths[-1], tasks)
    return paths


def _hand_empty_states(names: str) -> list[dict]:
    states = []
    for supports in product((blocksworld.TABLE, *names), repeat=len(names)):
        state = {"on": dict(zip(names, supports))}
        try:
            blocksworld.validate_state(state)
        except ValueError:
            continue
        states.append(state)
    return states


def _random_world(rng: random.Random, k: int) -> GridWorld | None:
    """Return a random world with the goal at most k moves away, or None if it is invalid."""
    start, goal = rng.sample(CELLS, 2)
    if abs(start[0] - goal[0]) + abs(start[1] - goal[1]) > k:
        return None
    patrols = []
    for _ in range(rng.randint(2, 3)):
        row, col = rng.choice(CELLS)
        d_row, d_col = rng.choice(((0, 1), (1, 0)))
        line = [(row + i * d_row, col + i * d_col) for i in range(rng.randint(2, 4))]
        patrols.append(tuple(line + line[-2:0:-1]))  # there and back
    used = {start, goal}.union(*patrols)
    walls = rng.sample([cell for cell in CELLS if cell not in used], rng.randint(8, 16))
    try:
        return GridWorld(frozenset(walls), start, goal, tuple(patrols))
    except ValueError:  # a patrol leaves the grid, or obstacles overlap
        return None


def _distances_without_obstacles(world: GridWorld) -> dict[Cell, int]:
    """Steps from each cell to the goal when only walls are in the way."""
    distance = {world.goal: 0}
    queue = deque([world.goal])
    while queue:
        cell = queue.popleft()
        for d_row, d_col in MOVES.values():
            neighbour = (cell[0] + d_row, cell[1] + d_col)
            if (
                neighbour not in distance
                and neighbour not in world.walls
                and 0 <= neighbour[0] < SIZE
                and 0 <= neighbour[1] < SIZE
            ):
                distance[neighbour] = distance[cell] + 1
                queue.append(neighbour)
    return distance


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the benchmark tasks.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path, default=TASKS_DIR)
    args = parser.parse_args()
    for path in generate(args.out, args.seed):
        print(f"Wrote {len(load_tasks(path))} tasks to {path}")


if __name__ == "__main__":
    main()
