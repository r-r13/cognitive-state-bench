"""Blocksworld with 3-6 blocks: state, strict verifier and exact BFS solver.

A state maps every block to what it is on: another block, "table" or "hand".

    {"on": {"A": "table", "B": "hand", "C": "A"}}
"""

import json
import re
from collections import deque
from dataclasses import dataclass

TABLE = "table"
HAND = "hand"
MIN_BLOCKS = 3
MAX_BLOCKS = 6

_ARITY = {"pick_up": 1, "put_down": 1, "stack": 2, "unstack": 2}
_ACTION_RE = re.compile(r"\s*([a-z_]+)\s*\(\s*([A-Z])\s*(?:,\s*([A-Z])\s*)?\)\s*")


def validate_state(state: dict) -> None:
    """Raise ValueError unless `state` is a physically possible configuration."""
    if not isinstance(state, dict) or set(state) != {"on"} or not isinstance(state["on"], dict):
        raise ValueError('state must be {"on": {block: support}}')
    on = state["on"]
    if not MIN_BLOCKS <= len(on) <= MAX_BLOCKS:
        raise ValueError(f"expected {MIN_BLOCKS}-{MAX_BLOCKS} blocks, got {len(on)}")
    for block, support in on.items():
        if not isinstance(block, str) or not re.fullmatch(r"[A-Z]", block):
            raise ValueError(f"invalid block name {block!r}")
        if not isinstance(support, str) or (support not in (TABLE, HAND) and support not in on):
            raise ValueError(f"{block} is on unknown support {support!r}")

    supports = [s for s in on.values() if s != TABLE]
    if len(supports) != len(set(supports)):
        raise ValueError("two blocks share the same support, or two are in the hand")
    held = _held(on)
    if held is not None and held in supports:
        raise ValueError(f"{held} is in the hand but has a block on it")
    for block in on:
        seen = set()
        while block in on:
            if block in seen:
                raise ValueError("blocks form a cycle")
            seen.add(block)
            block = on[block]


def canonical_json(state: dict) -> str:
    """Serialize a valid state so that equal states give equal strings."""
    validate_state(state)
    return json.dumps(state, sort_keys=True, separators=(",", ":"))


def parse_action(action: object) -> tuple[str, tuple[str, ...]]:
    """Split "stack(A, B)" into ("stack", ("A", "B")), or raise ValueError."""
    match = _ACTION_RE.fullmatch(action) if isinstance(action, str) else None
    if match is None:
        raise ValueError(f"Malformed action {action!r}: expected a form like stack(A, B).")
    name = match[1]
    args = tuple(a for a in match.groups()[1:] if a is not None)
    if name not in _ARITY:
        raise ValueError(f"Malformed action {action!r}: unknown action {name}.")
    if len(args) != _ARITY[name]:
        raise ValueError(
            f"Malformed action {action!r}: {name} takes {_ARITY[name]} block(s), got {len(args)}."
        )
    return name, args


def verify(state: dict, action: object) -> tuple[bool, str]:
    """Return (is_valid, error_reason) for taking `action` in `state`."""
    validate_state(state)
    try:
        name, args = parse_action(action)
    except ValueError as error:
        return False, str(error)
    reason = _broken_rule(state["on"], name, args)
    return reason == "", reason


def apply_action(state: dict, action: str) -> dict:
    """Return the state after a legal action. Raise ValueError if it is illegal."""
    is_valid, reason = verify(state, action)
    if not is_valid:
        raise ValueError(reason)
    name, args = parse_action(action)
    return {"on": _move(state["on"], name, args)}


def solve_bfs(start: dict, goal: dict) -> list[str] | None:
    """Return a shortest plan from `start` to the full state `goal`, or None."""
    validate_state(start)
    validate_state(goal)
    if set(start["on"]) != set(goal["on"]):
        raise ValueError("start and goal must contain the same blocks")

    start_key, goal_key = _key(start["on"]), _key(goal["on"])
    came_from = {start_key: None}
    queue = deque([start_key])
    while queue:
        key = queue.popleft()
        if key == goal_key:
            plan = []
            while came_from[key] is not None:
                key, action = came_from[key]
                plan.append(action)
            return plan[::-1]
        on = dict(key)
        for name, args in _candidate_actions(on):
            if _broken_rule(on, name, args):
                continue
            next_key = _key(_move(on, name, args))
            if next_key not in came_from:
                came_from[next_key] = (key, f"{name}({', '.join(args)})")
                queue.append(next_key)
    return None


@dataclass(frozen=True)
class BlocksWorld:
    """One task, with the same interface as GridWorld."""

    start: dict
    goal: dict

    def initial_state(self) -> dict:
        return {"on": dict(self.start["on"])}

    def is_goal(self, state: dict) -> bool:
        return state == self.goal

    def verify(self, state: dict, action: object) -> tuple[bool, str]:
        return verify(state, action)

    def apply_action(self, state: dict, action: str) -> dict:
        return apply_action(state, action)

    def solve_bfs(self, state: dict | None = None) -> list[str] | None:
        return solve_bfs(self.start if state is None else state, self.goal)


def _key(on: dict) -> tuple:
    return tuple(sorted(on.items()))


def _held(on: dict) -> str | None:
    return next((b for b, support in on.items() if support == HAND), None)


def _above(on: dict, block: str) -> str | None:
    return next((b for b, support in on.items() if support == block), None)


def _where(on: dict, block: str) -> str:
    return "in the hand" if on[block] == HAND else f"on {_support_name(on[block])}"


def _support_name(support: str) -> str:
    return "the table" if support == TABLE else support


def _broken_rule(on: dict, name: str, args: tuple[str, ...]) -> str:
    """Return the first rule the action breaks, or "" if it is legal."""
    for block in args:
        if block not in on:
            return f"Block {block} does not exist."
    x = args[0]
    held = _held(on)

    if name in ("pick_up", "unstack"):
        if held is not None:
            return f"The hand must be empty, but it is holding {held}."
        if name == "pick_up" and on[x] != TABLE:
            return f"pick_up needs {x} to be on the table, but it is {_where(on, x)}."
        if name == "unstack" and on[x] != args[1]:
            return f"unstack needs {x} to be on {args[1]}, but it is {_where(on, x)}."
        above = _above(on, x)
        if above is not None:
            return f"{x} must be clear, but {above} is on it."
        return ""

    if held != x:
        holding = "empty" if held is None else f"holding {held}"
        return f"{name} needs the hand to be holding {x}, but it is {holding}."
    if name == "stack":
        y = args[1]
        if x == y:
            return f"{x} cannot be stacked on itself."
        above = _above(on, y)
        if above is not None:
            return f"{y} must be clear, but {above} is on it."
    return ""


def _move(on: dict, name: str, args: tuple[str, ...]) -> dict:
    if name in ("pick_up", "unstack"):
        support = HAND
    else:
        support = TABLE if name == "put_down" else args[1]
    return {**on, args[0]: support}


def _candidate_actions(on: dict) -> list[tuple[str, tuple[str, ...]]]:
    held = _held(on)
    if held is not None:
        return [("put_down", (held,))] + [("stack", (held, y)) for y in sorted(on)]
    return [
        ("pick_up", (x,)) if on[x] == TABLE else ("unstack", (x, on[x])) for x in sorted(on)
    ]
