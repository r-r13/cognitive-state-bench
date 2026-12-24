"""Tests for both environments.

Optimality is checked against reference models written separately from src/envs: their own
state representation and transition rules, solved by relaxation to a fixed point or by
trying every action sequence.
"""

import copy
import json
import random
from itertools import count, permutations, product

import pytest

from src.envs import blocksworld as bw
from src.envs.gridworld import GridWorld

# --------------------------------------------------------------------------- shared


def relaxed_distances(edges: dict, goals: set) -> dict:
    """Distance from every node to the nearest goal, by Bellman-Ford relaxation."""
    infinity = float("inf")
    distance = {node: 0 if node in goals else infinity for node in edges}
    changed = True
    while changed:
        changed = False
        for node, neighbours in edges.items():
            best = min((distance[n] + 1 for n in neighbours), default=infinity)
            if best < distance[node]:
                distance[node] = best
                changed = True
    return distance


# --------------------------------------------------------------------------- Blocksworld


def blocks(**on: str) -> dict:
    return {"on": on}


FLAT = blocks(A="table", B="table", C="table")
B_ON_A = blocks(A="table", B="A", C="table")
HOLD_B = blocks(A="table", B="hand", C="table")
HOLD_B_C_ON_A = blocks(A="table", B="hand", C="A")


@pytest.mark.parametrize(
    "state, action, expected",
    [
        (FLAT, "pick_up(B)", HOLD_B),
        (HOLD_B, "put_down(B)", FLAT),
        (HOLD_B, "stack(B, A)", B_ON_A),
        (B_ON_A, "unstack(B, A)", HOLD_B),
        (HOLD_B, "  stack( B ,A ) ", B_ON_A),
    ],
)
def test_blocksworld_valid_moves(state, action, expected):
    before = copy.deepcopy(state)
    assert bw.verify(state, action) == (True, "")
    assert bw.apply_action(state, action) == expected
    assert state == before


@pytest.mark.parametrize(
    "state, action, reason",
    [
        (HOLD_B, "pick_up(A)", "hand must be empty"),
        (B_ON_A, "pick_up(B)", "to be on the table"),
        (B_ON_A, "pick_up(A)", "must be clear"),
        (HOLD_B_C_ON_A, "unstack(C, A)", "hand must be empty"),
        (B_ON_A, "unstack(B, C)", "to be on C"),
        (FLAT, "unstack(B, A)", "to be on A"),
        (blocks(A="table", B="A", C="B"), "unstack(B, A)", "must be clear"),
        (FLAT, "put_down(A)", "but it is empty"),
        (HOLD_B, "put_down(A)", "but it is holding B"),
        (FLAT, "stack(A, B)", "but it is empty"),
        (HOLD_B, "stack(A, C)", "but it is holding B"),
        (HOLD_B_C_ON_A, "stack(B, A)", "must be clear"),
        (HOLD_B, "stack(B, B)", "on itself"),
        (FLAT, "pick_up(Z)", "does not exist"),
        (HOLD_B, "stack(B, Z)", "does not exist"),
    ],
)
def test_blocksworld_rule_violations(state, action, reason):
    is_valid, error = bw.verify(state, action)
    assert is_valid is False
    assert reason in error
    assert not error.startswith("Malformed action")
    with pytest.raises(ValueError):
        bw.apply_action(state, action)


@pytest.mark.parametrize(
    "action",
    [
        "", "pick_up", "pick_up()", "pick_up(A", "pick_up(a)", "pick_up(AB)", "pick_up(A, B)",
        "stack(A)", "stack(A, B, C)", "unstack(A B)", "throw(A)", "PICK_UP(A)",
        "pick_up(A); put_down(A)", None, 3, ["pick_up(A)"], {"action": "pick_up(A)"},
    ],
)  # fmt: skip
def test_blocksworld_malformed_actions(action):
    is_valid, error = bw.verify(FLAT, action)
    assert is_valid is False
    assert error.startswith("Malformed action")


@pytest.mark.parametrize(
    "state",
    [
        None,
        {"A": "table"},
        blocks(A="table", B="table"),
        blocks(**{b: "table" for b in "ABCDEFG"}),
        blocks(A="table", B="A", C="A"),
        blocks(A="hand", B="hand", C="table"),
        blocks(A="hand", B="A", C="table"),
        blocks(A="B", B="A", C="table"),
        blocks(A="A", B="table", C="table"),
        blocks(A="Z", B="table", C="table"),
        blocks(A=["table"], B="table", C="table"),
        blocks(a="table", B="table", C="table"),
    ],
)
def test_blocksworld_impossible_states_raise(state):
    with pytest.raises(ValueError):
        bw.verify(state, "pick_up(A)")


def test_blocksworld_canonical_json():
    shuffled = blocks(C="table", B="A", A="table")
    assert bw.canonical_json(shuffled) == bw.canonical_json(B_ON_A)
    assert bw.canonical_json(B_ON_A) == '{"on":{"A":"table","B":"A","C":"table"}}'
    assert json.loads(bw.canonical_json(B_ON_A)) == B_ON_A


# Reference model: a state is (frozenset of towers written bottom to top, held block or "").


def reference_towers(names: str) -> set:
    """Every way to arrange the blocks into towers: order them all, then cut anywhere."""
    if not names:
        return {frozenset()}
    arrangements = set()
    for order in permutations(names):
        for cuts in product([False, True], repeat=len(names) - 1):
            towers = [order[0]]
            for block, cut in zip(order[1:], cuts):
                if cut:
                    towers.append(block)
                else:
                    towers[-1] += block
            arrangements.add(frozenset(towers))
    return arrangements


def reference_blocks_edges(names: str) -> dict:
    states = {(towers, "") for towers in reference_towers(names)}
    for held in names:
        states |= {(towers, held) for towers in reference_towers(names.replace(held, ""))}
    edges = {}
    for towers, held in states:
        neighbours = []
        if held:
            neighbours.append((towers | {held}, ""))
            for tower in towers:
                neighbours.append(((towers - {tower}) | {tower + held}, ""))
        else:
            for tower in towers:
                rest = {tower[:-1]} if len(tower) > 1 else set()
                neighbours.append(((towers - {tower}) | rest, tower[-1]))
        edges[(towers, held)] = neighbours
    return edges


def from_reference(node: tuple) -> dict:
    towers, held = node
    on = {held: "hand"} if held else {}
    for tower in towers:
        for below, block in zip(("table", *tower), tower):
            on[block] = below
    return {"on": on}


def assert_blocks_plan_is_optimal(start: dict, goal: dict, expected: int) -> None:
    plan = bw.solve_bfs(start, goal)
    assert len(plan) == expected
    state = start
    for action in plan:
        state = bw.apply_action(state, action)
    assert state == goal


@pytest.mark.parametrize("names, count", [("ABC", 13), ("ABCD", 73), ("ABCDE", 501)])
def test_reference_enumerates_all_arrangements(names, count):
    # Known numbers of ways to arrange n labelled blocks into towers.
    assert len(reference_towers(names)) == count


@pytest.mark.parametrize("names", ["ABC", "ABCD"])
def test_blocksworld_verifier_agrees_with_reference_everywhere(names):
    actions = [f"{n}({x})" for n in ("pick_up", "put_down") for x in names]
    actions += [f"{n}({x}, {y})" for n in ("stack", "unstack") for x in names for y in names]
    for node, neighbours in reference_blocks_edges(names).items():
        state = from_reference(node)
        reached = [
            bw.canonical_json(bw.apply_action(state, action))
            for action in actions
            if bw.verify(state, action)[0]
        ]
        expected = [bw.canonical_json(from_reference(n)) for n in neighbours]
        assert sorted(reached) == sorted(expected)


def test_blocksworld_bfs_is_optimal_for_every_3_block_pair():
    edges = reference_blocks_edges("ABC")
    longest = 0
    for goal in edges:
        for start, expected in relaxed_distances(edges, {goal}).items():
            assert_blocks_plan_is_optimal(from_reference(start), from_reference(goal), expected)
            if not start[1] and not goal[1]:
                longest = max(longest, expected)
    assert longest == 8  # so k=10 needs at least 4 blocks


@pytest.mark.parametrize("names, goals, starts", [("ABCD", 8, 40), ("ABCDE", 3, 20), ("ABCDEF", 2, 5)])
def test_blocksworld_bfs_is_optimal_on_samples(names, goals, starts):
    rng = random.Random(0)
    edges = reference_blocks_edges(names)
    nodes = sorted(edges, key=lambda node: (sorted(node[0]), node[1]))
    for goal in rng.sample(nodes, goals):
        distance = relaxed_distances(edges, {goal})
        for start in rng.sample(nodes, starts):
            assert_blocks_plan_is_optimal(
                from_reference(start), from_reference(goal), distance[start]
            )


def test_four_blocks_cover_every_horizon():
    edges = reference_blocks_edges("ABCD")
    goal = (frozenset({"ABCD"}), "")
    distances = {d for node, d in relaxed_distances(edges, {goal}).items() if not node[1]}
    assert {2, 4, 6, 8, 10} <= distances


def test_blocksworld_bfs_edge_cases():
    assert bw.solve_bfs(FLAT, FLAT) == []
    with pytest.raises(ValueError):
        bw.solve_bfs(FLAT, blocks(A="table", B="table", D="table"))


# --------------------------------------------------------------------------- Gridworld

FAR_1 = ((7, 0), (7, 1))
FAR_2 = ((7, 6), (7, 7))


def grid(start=(3, 3), goal=(0, 7), walls=(), patrols=(FAR_1, FAR_2)) -> GridWorld:
    return GridWorld(frozenset(walls), start, goal, tuple(patrols))


@pytest.mark.parametrize(
    "action, cell",
    [("up", [2, 3]), ("down", [4, 3]), ("left", [3, 2]), ("right", [3, 4]), ("wait", [3, 3])],
)
def test_gridworld_valid_moves(action, cell):
    world = grid()
    state = world.initial_state()
    assert state == {"agent": [3, 3], "obstacles": [[7, 0], [7, 6]], "t": 0}
    assert world.verify(state, action) == (True, "")
    assert world.apply_action(state, action) == {
        "agent": cell,
        "obstacles": [[7, 1], [7, 7]],
        "t": 1,
    }
    assert state == world.initial_state()


@pytest.mark.parametrize(
    "start, action",
    [((0, 3), "up"), ((7, 3), "down"), ((3, 0), "left"), ((3, 7), "right")],
)
def test_gridworld_cannot_leave_the_grid(start, action):
    assert_illegal(grid(start=start), action, "leaves the grid")


@pytest.mark.parametrize(
    "wall, action", [((2, 3), "up"), ((4, 3), "down"), ((3, 2), "left"), ((3, 4), "right")]
)
def test_gridworld_cannot_enter_walls(wall, action):
    assert_illegal(grid(walls=[wall]), action, "enters a wall")


def test_gridworld_collision_moving_into_the_same_cell():
    # The obstacle goes (3, 5) -> (3, 4) while the agent goes (3, 3) -> (3, 4).
    world = grid(patrols=[((3, 5), (3, 4)), FAR_2])
    assert_illegal(world, "right", "both be at [3, 4]")


def test_gridworld_collision_with_an_obstacle_that_pauses():
    world = grid(patrols=[((3, 4), (3, 4), (3, 5), (3, 5)), FAR_2])
    assert_illegal(world, "right", "both be at [3, 4]")


def test_gridworld_collision_while_waiting():
    world = grid(patrols=[((3, 4), (3, 3)), FAR_2])
    assert_illegal(world, "wait", "both be at [3, 3]")


def test_gridworld_collision_by_swapping_cells():
    world = grid(patrols=[((3, 4), (3, 3)), FAR_2])
    assert_illegal(world, "right", "swap")


def test_gridworld_checks_every_obstacle():
    world = grid(patrols=[FAR_1, FAR_2, ((3, 4), (3, 3))])
    assert_illegal(world, "wait", "both be at [3, 3]")


def test_gridworld_may_follow_an_obstacle_into_the_cell_it_leaves():
    world = grid(patrols=[((3, 4), (3, 5)), FAR_2])
    assert world.verify(world.initial_state(), "right") == (True, "")


def test_gridworld_collisions_depend_on_time():
    # The agent waits at (3, 3); the obstacle reaches it on the third step.
    world = grid(patrols=[((3, 6), (3, 5), (3, 4), (3, 3), (3, 4), (3, 5)), FAR_2])
    state = world.initial_state()
    for _ in range(2):
        state = world.apply_action(state, "wait")
    assert world.verify(state, "wait")[0] is False
    assert world.verify(state, "up") == (True, "")


def assert_illegal(world: GridWorld, action: str, reason: str) -> None:
    state = world.initial_state()
    is_valid, error = world.verify(state, action)
    assert is_valid is False
    assert reason in error
    with pytest.raises(ValueError):
        world.apply_action(state, action)
    # A rejected move leaves the agent, the obstacles and the clock alone.
    assert state == world.initial_state()


@pytest.mark.parametrize("action", ["", "north", "UP", "up()", "up up", None, 1, ["up"], {}])
def test_gridworld_malformed_actions(action):
    world = grid()
    is_valid, error = world.verify(world.initial_state(), action)
    assert is_valid is False
    assert error.startswith("Malformed action")


@pytest.mark.parametrize(
    "change",
    [
        {"agent": [8, 0]},
        {"agent": [5, 5]},
        {"agent": [7, 0]},
        {"agent": "33"},
        {"agent": [3.0, 3]},
        {"t": -1},
        {"t": 1},
        {"t": "0"},
        {"obstacles": [[7, 6], [7, 0]]},
        {"obstacles": None},
        {"extra": 1},
    ],
)
def test_gridworld_impossible_states_raise(change):
    world = grid(walls=[(5, 5)])
    with pytest.raises(ValueError):
        world.verify({**world.initial_state(), **change}, "wait")


@pytest.mark.parametrize(
    "setup",
    [
        {"start": (8, 0)},
        {"goal": (0, -1)},
        {"walls": [(3, 3)]},
        {"walls": [(0, 7)]},
        {"patrols": [FAR_1]},
        {"patrols": [FAR_1, FAR_2, ((0, 0), (0, 1)), ((1, 0), (1, 1))]},
        {"patrols": [FAR_1, ((5, 5),)]},
        {"patrols": [FAR_1, ((5, 5), (5, 7))]},
        {"patrols": [FAR_1, ((5, 5), (5, 6), (5, 7))]},  # wraps round with a jump
        {"patrols": [FAR_1, ((7, 7), (7, 8))]},
        {"patrols": [FAR_1, ((5, 5), (5, 6))], "walls": [(5, 6)]},
        {"patrols": [FAR_1, FAR_1]},
        {"patrols": [FAR_1, ((3, 3), (3, 4))]},
    ],
)
def test_gridworld_rejects_impossible_worlds(setup):
    with pytest.raises(ValueError):
        grid(**setup)


def test_gridworld_canonical_json():
    world = grid()
    state = world.initial_state()
    shuffled = {"t": 0, "obstacles": ((7, 0), (7, 6)), "agent": (3, 3)}
    expected = '{"agent":[3,3],"obstacles":[[7,0],[7,6]],"t":0}'
    assert world.canonical_json(state) == world.canonical_json(shuffled) == expected
    assert json.loads(expected) == state


# Reference model: cells are integers 0-63, and time is a phase within a common period.


def reference_step(world: GridWorld, cell: int, t: int, move: int) -> int | None:
    """Return the next cell, or None if illegal. move is 0, -8, 8, -1 or 1."""
    if (move == -1 and cell % 8 == 0) or (move == 1 and cell % 8 == 7):
        return None
    target = cell + move
    if target not in range(64) or target in {8 * r + c for r, c in world.walls}:
        return None
    for patrol in world.patrols:
        track = [8 * r + c for r, c in patrol]
        old, new = track[t % len(track)], track[(t + 1) % len(track)]
        if new == target or (old, new) == (target, cell):
            return None
    return target


def reference_grid_distance(world: GridWorld) -> float:
    lengths = [len(patrol) for patrol in world.patrols]
    period = next(n for n in count(1) if all(n % length == 0 for length in lengths))
    edges = {}
    for cell, phase in product(range(64), range(period)):
        steps = [reference_step(world, cell, phase, move) for move in (0, -8, 8, -1, 1)]
        edges[cell, phase] = [(s, (phase + 1) % period) for s in steps if s is not None]
    goal = 8 * world.goal[0] + world.goal[1]
    distance = relaxed_distances(edges, {(goal, phase) for phase in range(period)})
    return distance[8 * world.start[0] + world.start[1], 0]


def shortest_by_trying_everything(world: GridWorld, limit: int) -> int | None:
    goal = 8 * world.goal[0] + world.goal[1]
    for length in range(limit + 1):
        for moves in product((0, -8, 8, -1, 1), repeat=length):
            cell = 8 * world.start[0] + world.start[1]
            for t, move in enumerate(moves):
                cell = reference_step(world, cell, t, move)
                if cell is None:
                    break
            if cell == goal:
                return length
    return None


def random_world(rng: random.Random, spread: int = 7) -> GridWorld:
    """A random world; the goal is within `spread` rows and columns of the start."""
    while True:
        cells = list(product(range(8), repeat=2))
        walls = rng.sample(cells, rng.randint(8, 24))
        start = rng.choice(cells)
        goal = rng.choice(
            [c for c in cells if max(abs(c[0] - start[0]), abs(c[1] - start[1])) <= spread]
        )
        patrols = []
        for _ in range(rng.randint(2, 3)):
            row, col = rng.choice(cells)
            d_row, d_col = rng.choice([(0, 1), (1, 0)])
            line = [(row + i * d_row, col + i * d_col) for i in range(rng.randint(2, 4))]
            patrols.append(tuple(line + line[-2:0:-1]))
        try:
            return grid(start, goal, walls, patrols)
        except ValueError:
            continue


def assert_grid_plan_works(world: GridWorld, plan: list[str]) -> None:
    state = world.initial_state()
    for action in plan:
        assert not world.is_goal(state)
        state = world.apply_action(state, action)
    assert world.is_goal(state)


def test_gridworld_bfs_matches_relaxation_on_random_worlds():
    rng = random.Random(0)
    solved = unsolvable = delayed = 0
    for _ in range(60):
        world = random_world(rng)
        expected = reference_grid_distance(world)
        plan = world.solve_bfs()
        if plan is None:
            assert expected == float("inf")
            unsolvable += 1
            continue
        assert len(plan) == expected
        assert_grid_plan_works(world, plan)
        solved += 1
        delayed += "wait" in plan
    # Make sure the sample exercised each kind of world.
    assert solved and unsolvable and delayed


def test_gridworld_bfs_matches_trying_every_sequence():
    rng = random.Random(1)
    limit = 5
    found = 0
    for _ in range(25):
        world = random_world(rng, spread=2)
        plan = world.solve_bfs()
        expected = shortest_by_trying_everything(world, limit)
        if expected is None:
            assert plan is None or len(plan) > limit
        else:
            assert len(plan) == expected
            found += 1
    assert found


def test_gridworld_bfs_waits_for_an_obstacle_to_pass():
    # Row 0 is a corridor. The obstacle crosses it at (0, 2) on every even step.
    walls = [(1, 0), (1, 1), (1, 3), (1, 4), (0, 5)]
    world = grid((0, 0), (0, 4), walls, [((0, 2), (1, 2)), FAR_2])
    plan = world.solve_bfs()
    assert len(plan) == 5  # four moves plus one forced wait
    assert plan.count("wait") == 1
    assert_grid_plan_works(world, plan)


def test_gridworld_bfs_edge_cases():
    boxed_in = grid(start=(0, 0), walls=[(0, 1), (1, 0)])
    assert boxed_in.solve_bfs() is None
    assert grid(start=(0, 7)).solve_bfs() == []

    world = grid()
    first, *rest = world.solve_bfs()
    later = world.apply_action(world.initial_state(), first)
    assert len(world.solve_bfs(later)) == len(rest)
