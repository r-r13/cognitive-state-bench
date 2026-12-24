"""8x8 Gridworld with walls and patrolling obstacles: state, verifier and BFS solver.

Cells are (row, col) with row 0 at the top. The agent and all obstacles move at the
same time, once per accepted action.

    {"agent": [0, 1], "obstacles": [[3, 4], [6, 2]], "t": 1}
"""

import json
from collections import deque
from dataclasses import dataclass
from math import lcm

SIZE = 8
MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1), "wait": (0, 0)}

Cell = tuple[int, int]


@dataclass(frozen=True)
class GridWorld:
    """The fixed part of a task.

    Obstacle i is at patrols[i][t % len(patrols[i])]. A patrol lists one full period, so
    going back and forth over three cells is (a, b, c, b).
    """

    walls: frozenset[Cell]
    start: Cell
    goal: Cell
    patrols: tuple[tuple[Cell, ...], ...]

    def __post_init__(self) -> None:
        for cell in (*self.walls, self.start, self.goal):
            if not _in_grid(cell):
                raise ValueError(f"cell {cell} is outside the grid")
        if self.start in self.walls or self.goal in self.walls:
            raise ValueError("start and goal must not be walls")
        if not 2 <= len(self.patrols) <= 3:
            raise ValueError(f"expected 2-3 obstacles, got {len(self.patrols)}")
        for patrol in self.patrols:
            if len(patrol) < 2:
                raise ValueError("a patrol needs a period of at least 2")
            for i, cell in enumerate(patrol):
                if not _in_grid(cell) or cell in self.walls:
                    raise ValueError(f"patrol cell {cell} is a wall or outside the grid")
                following = patrol[(i + 1) % len(patrol)]
                if abs(cell[0] - following[0]) + abs(cell[1] - following[1]) > 1:
                    raise ValueError(f"patrol jumps from {cell} to {following}")
        for t in range(self.period):
            cells = self.obstacles_at(t)
            if len(set(cells)) != len(cells):
                raise ValueError(f"two obstacles share a cell at t={t}")
        if self.start in self.obstacles_at(0):
            raise ValueError("an obstacle starts on the agent")

    @property
    def period(self) -> int:
        """Number of steps after which all obstacles repeat together."""
        return lcm(*(len(patrol) for patrol in self.patrols))

    def obstacles_at(self, t: int) -> tuple[Cell, ...]:
        return tuple(patrol[t % len(patrol)] for patrol in self.patrols)

    def initial_state(self) -> dict:
        return self._state(self.start, 0)

    def is_goal(self, state: dict) -> bool:
        self.validate_state(state)
        return tuple(state["agent"]) == self.goal

    def validate_state(self, state: dict) -> None:
        """Raise ValueError unless `state` is possible in this world."""
        if not isinstance(state, dict) or set(state) != {"agent", "obstacles", "t"}:
            raise ValueError("state must have exactly the keys agent, obstacles and t")
        agent, t = state["agent"], state["t"]
        if type(t) is not int or t < 0:
            raise ValueError(f"t must be a non-negative integer, got {t!r}")
        if (
            not isinstance(agent, (list, tuple))
            or len(agent) != 2
            or any(type(value) is not int for value in agent)
        ):
            raise ValueError(f"agent must be [row, col], got {agent!r}")
        cell = tuple(agent)
        if not _in_grid(cell) or cell in self.walls:
            raise ValueError(f"agent cell {cell} is a wall or outside the grid")
        expected = self.obstacles_at(t)
        if _to_lists(state["obstacles"]) != _to_lists(expected):
            raise ValueError(f"obstacles do not match their patrols at t={t}")
        if cell in expected:
            raise ValueError("agent and an obstacle share a cell")

    def canonical_json(self, state: dict) -> str:
        """Serialize a valid state so that equal states give equal strings."""
        self.validate_state(state)
        return json.dumps(state, sort_keys=True, separators=(",", ":"))

    def verify(self, state: dict, action: object) -> tuple[bool, str]:
        """Return (is_valid, error_reason) for taking `action` in `state`."""
        self.validate_state(state)
        if not isinstance(action, str) or action.strip() not in MOVES:
            return False, f"Malformed action {action!r}: expected one of {', '.join(MOVES)}."
        reason = self._broken_rule(tuple(state["agent"]), state["t"], action.strip())
        return reason == "", reason

    def apply_action(self, state: dict, action: str) -> dict:
        """Return the state after a legal action. Raise ValueError if it is illegal."""
        is_valid, reason = self.verify(state, action)
        if not is_valid:
            raise ValueError(reason)
        return self._state(_step(tuple(state["agent"]), action.strip()), state["t"] + 1)

    def solve_bfs(self, state: dict | None = None) -> list[str] | None:
        """Return a shortest plan to the goal from `state` (default: the start), or None.

        Obstacles repeat, so searching (cell, t mod period) covers every situation.
        """
        if state is None:
            state = self.initial_state()
        self.validate_state(state)
        period = self.period
        node = (tuple(state["agent"]), state["t"] % period)
        came_from = {node: None}
        queue = deque([node])
        while queue:
            node = queue.popleft()
            cell, phase = node
            if cell == self.goal:
                plan = []
                while came_from[node] is not None:
                    node, action = came_from[node]
                    plan.append(action)
                return plan[::-1]
            for action in MOVES:
                if self._broken_rule(cell, phase, action):
                    continue
                next_node = (_step(cell, action), (phase + 1) % period)
                if next_node not in came_from:
                    came_from[next_node] = (node, action)
                    queue.append(next_node)
        return None

    def _state(self, agent: Cell, t: int) -> dict:
        return {"agent": list(agent), "obstacles": _to_lists(self.obstacles_at(t)), "t": t}

    def _broken_rule(self, cell: Cell, t: int, action: str) -> str:
        """Return the first rule the action breaks, or "" if it is legal."""
        target = _step(cell, action)
        if not _in_grid(target):
            return f"Moving {action} from {list(cell)} leaves the grid."
        if target in self.walls:
            return f"Moving {action} from {list(cell)} enters a wall at {list(target)}."
        for before, after in zip(self.obstacles_at(t), self.obstacles_at(t + 1)):
            if after == target:
                return f"The agent and an obstacle would both be at {list(target)}."
            if before == target and after == cell:
                return f"The agent and an obstacle would swap {list(cell)} and {list(target)}."
        return ""


def _in_grid(cell: Cell) -> bool:
    return 0 <= cell[0] < SIZE and 0 <= cell[1] < SIZE


def _step(cell: Cell, action: str) -> Cell:
    d_row, d_col = MOVES[action]
    return cell[0] + d_row, cell[1] + d_col


def _to_lists(cells: object) -> object:
    """Turn a sequence of cells into lists, leaving anything else to fail comparison."""
    if not isinstance(cells, (list, tuple)):
        return cells
    return [list(cell) if isinstance(cell, tuple) else cell for cell in cells]
