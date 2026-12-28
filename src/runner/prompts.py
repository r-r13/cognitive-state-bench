"""Every message the models see.

The first prompt is the same in all chain-of-thought conditions, so they differ only in the
feedback given after a rejected move.
"""

import json

BLOCKSWORLD_RULES = """\
You are solving a Blocksworld puzzle. Each block is on the table, on another block or in your \
hand. Your hand holds at most one block. A block is clear when no block is on it.

Actions:
- pick_up(X): take X from the table. X must be clear and your hand must be empty.
- put_down(X): put X on the table. You must be holding X.
- stack(X, Y): put X on Y. You must be holding X, and Y must be clear.
- unstack(X, Y): take X off Y. X must be on Y and clear, and your hand must be empty.

A state says what each block is on: another block, "table" or "hand". If you hold X, write \
"X": "hand" inside "on". Do not add any other field to the state."""

GRIDWORLD_RULES = """\
You are crossing an 8x8 grid with walls and moving obstacles. A cell is [row, col], and both \
numbers go from 0 to 7. Row 0 is the top row and column 0 is the left column.

Actions: up, down, left, right, wait. Every action takes one time step, including wait. You \
and the obstacles move at the same time.

Each obstacle repeats its cycle of cells forever, one cell per time step. At time 0 it is in \
the first cell of its cycle.

An action is illegal if:
- you leave the grid or enter a wall,
- you and an obstacle are in the same cell after both have moved, even if you waited, or
- you and an obstacle swap cells.

A state gives your cell, the cell of each obstacle in order, and the time t."""

OUTPUT_FORMAT = """\
{"step": <step number>, "action": "<action>", "state": <full state after this action>, \
"confidence": <number from 0 to 1>}

"confidence" is the probability that this action is legal and your state is correct."""

# Repeated on every reasoning turn. In the first pilot, Qwen often skipped the reasoning or
# played several steps in one reply.
REASONING_REMINDER = (
    "Think step by step in words first, then end with one JSON object for this step only."
)


def first_prompt(task: dict, start: dict, reasoning: bool) -> str:
    if task["env"] == "blocksworld":
        parts = [
            BLOCKSWORLD_RULES,
            f"Start state: {json.dumps(start)}\nGoal state: {json.dumps(task['goal'])}",
        ]
    else:
        cycles = [
            f"Obstacle {i} cycle: {json.dumps(patrol)}"
            for i, patrol in enumerate(task["patrols"], start=1)
        ]
        puzzle = [
            f"Walls: {json.dumps(task['walls'])}",
            *cycles,
            f"Goal cell: {json.dumps(task['goal'])}",
            f"Start state: {json.dumps(start)}",
        ]
        parts = [GRIDWORLD_RULES, "\n".join(puzzle)]
    parts.append(f"Reach the goal in exactly {task['k']} steps. Give one action per turn.")
    if reasoning:
        parts.append(
            "In every reply, write your reasoning before the JSON. Never start with the JSON. "
            "End with exactly one JSON object, for the step asked for and no later step:\n"
            f"{OUTPUT_FORMAT}"
        )
    else:
        parts.append(f"Reply with only this JSON and no other text:\n{OUTPUT_FORMAT}")
    parts.append(next_step(1, task["k"], reasoning))
    return "\n\n".join(parts)


def next_step(step: int, k: int, reasoning: bool) -> str:
    request = f"Give step {step} of {k}."
    return f"{request} {REASONING_REMINDER}" if reasoning else request


def binary_feedback(step: int, k: int) -> str:
    return f"Invalid move. Give step {step} of {k} again. {REASONING_REMINDER}"


def explanatory_feedback(step: int, k: int, reason: str, state: dict) -> str:
    return (
        f"Invalid move. {reason} The current state is {json.dumps(state)}. "
        f"Give step {step} of {k} again. {REASONING_REMINDER}"
    )
