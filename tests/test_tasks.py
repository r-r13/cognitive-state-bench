"""Tests for the task files in data/tasks and the generator that writes them.

Horizons are checked with the reference models from test_envs, not the BFS that chose them.
"""

import json
from collections import Counter

import pytest
from test_envs import (
    from_reference,
    reference_blocks_edges,
    reference_grid_distance,
    relaxed_distances,
)

from src.envs import blocksworld as bw
from src.envs.generate_tasks import (
    HORIZONS,
    blocksworld_tasks,
    generate,
    obstacles_matter,
)
from src.envs.gridworld import GridWorld
from src.envs.tasks import TASKS_DIR, load_tasks, world_from_task

BLOCKS = load_tasks(TASKS_DIR / "blocksworld.jsonl")
GRIDS = load_tasks(TASKS_DIR / "gridworld.jsonl")


def test_task_files_match_the_generator(tmp_path):
    for path in generate(tmp_path):
        assert path.read_bytes() == (TASKS_DIR / path.name).read_bytes()


@pytest.mark.parametrize("tasks", [BLOCKS, GRIDS], ids=["blocksworld", "gridworld"])
def test_50_distinct_tasks_per_horizon(tasks):
    assert Counter(task["k"] for task in tasks) == {k: 50 for k in HORIZONS}
    assert len({task["task_id"] for task in tasks}) == 250
    puzzles = {json.dumps({**task, "task_id": None}, sort_keys=True) for task in tasks}
    assert len(puzzles) == 250


def test_blocksworld_horizons_are_exact():
    edges = reference_blocks_edges("ABCD")
    by_json = {bw.canonical_json(from_reference(node)): node for node in edges}
    distances = {}
    for task in BLOCKS:
        assert task["num_blocks"] == len(task["start"]["on"]) == 4
        start = by_json[bw.canonical_json(task["start"])]
        goal = by_json[bw.canonical_json(task["goal"])]
        assert not start[1] and not goal[1]  # hand empty
        if goal not in distances:
            distances[goal] = relaxed_distances(edges, {goal})
        assert distances[goal][start] == task["k"]


def test_blocksworld_plans_solve_their_tasks():
    for task in BLOCKS:
        assert len(task["optimal_plan"]) == task["k"]
        state = task["start"]
        for action in task["optimal_plan"]:
            state = bw.apply_action(state, action)
        assert state == task["goal"]


@pytest.mark.parametrize("k", HORIZONS)
def test_gridworld_horizons_are_exact(k):
    for task in GRIDS:
        if task["k"] == k:
            assert reference_grid_distance(world_from_task(task)) == k


def test_gridworld_plans_solve_their_tasks():
    for task in GRIDS:
        assert len(task["optimal_plan"]) == task["k"]
        world = world_from_task(task)
        state = world.initial_state()
        for action in task["optimal_plan"]:
            state = world.apply_action(state, action)
        assert world.is_goal(state)


def test_gridworld_obstacles_matter_in_every_task():
    for task in GRIDS:
        assert obstacles_matter(world_from_task(task))
        assert task["steps_without_obstacles"] <= task["k"]


def test_obstacles_matter_only_when_on_a_shortest_route():
    far = ((7, 6), (7, 7))
    crossing = ((0, 1), (1, 1))  # at (0, 1) on even steps, (1, 1) on odd steps

    def world(start, goal):
        return GridWorld(frozenset(), start, goal, (crossing, far))

    assert not obstacles_matter(world((4, 0), (4, 3)))
    # The obstacle leaves (0, 1) as the agent enters it, and returns as the agent leaves.
    assert not obstacles_matter(world((0, 0), (0, 2)))
    # One step later the obstacle is in the way.
    assert obstacles_matter(world((1, 0), (1, 2)))


def test_generator_rejects_impossible_requests():
    with pytest.raises(ValueError, match="only 0 tasks"):
        blocksworld_tasks(k=10, count=1, seed=0, num_blocks=3)
