"""An offline stand-in for an LLM.

It sees only the chat messages, like a real model. It reads the puzzle from the prompt and
plays well, but sometimes makes a random move, reports a stale state or breaks the format.
It ignores the temperature, and its tokens and log-probabilities are made up.
"""

import json
import math
import random
import re

from src.envs.blocksworld import BlocksWorld
from src.envs.gridworld import MOVES, GridWorld
from src.models.base import Generation, Request

P_MALFORMED = 0.04
P_RANDOM_MOVE = 0.08
P_STALE_STATE = 0.04


class MockModel:
    name = "mock"
    info = {}

    def generate(self, requests: list[Request]) -> list[Generation]:
        return [_reply(request) for request in requests]


def _reply(request: Request) -> Generation:
    rng = random.Random(request.seed)
    text = _write_turn(request.messages, rng)
    tokens = _tokenize(text)
    return Generation(
        text=text,
        prompt_tokens=sum(len(_tokenize(message["content"])) for message in request.messages),
        output_tokens=len(tokens),
        tokens=tokens,
        logprobs=tuple(math.log(rng.uniform(0.5, 1.0)) for _ in tokens),
    )


def _tokenize(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\s*(?:\w+|[^\w\s]+)|\s+", text))


def _write_turn(messages: tuple[dict, ...], rng: random.Random) -> str:
    prompt = messages[0]["content"]
    world = _read_world(prompt)
    belief = _believed_state(world, messages)
    step = int(re.findall(r"[Ss]tep (\d+) of", messages[-1]["content"])[-1])
    reasoning = "I will plan a route to the goal.\n" if "Think step by step" in prompt else ""

    roll = rng.random()
    if roll < P_MALFORMED:
        return reasoning + f'{{"step": {step}, "action": '
    plan = world.solve_bfs(belief)
    if roll < P_MALFORMED + P_RANDOM_MOVE or not plan:
        action = rng.choice(_all_actions(world))
    else:
        action = plan[0]
    state = belief
    if world.verify(belief, action)[0] and rng.random() >= P_STALE_STATE:
        state = world.apply_action(belief, action)
    turn = {
        "step": step,
        "action": action,
        "state": state,
        "confidence": round(rng.uniform(0.6, 1.0), 2),
    }
    return reasoning + json.dumps(turn)


def _read_world(prompt: str) -> BlocksWorld | GridWorld:
    def read(label: str) -> list:
        found = re.findall(rf"^{label}: (.*)$", prompt, re.MULTILINE)
        return [json.loads(value) for value in found]

    start = read("Start state")[0]
    if "on" in start:
        return BlocksWorld(start, read("Goal state")[0])
    return GridWorld(
        walls=frozenset(tuple(cell) for cell in read("Walls")[0]),
        start=tuple(start["agent"]),
        goal=tuple(read("Goal cell")[0]),
        patrols=tuple(tuple(tuple(c) for c in cycle) for cycle in read(r"Obstacle \d cycle")),
    )


def _believed_state(world: BlocksWorld | GridWorld, messages: tuple[dict, ...]) -> dict:
    """Follow the states reported so far, dropping rejected turns."""
    belief = world.initial_state()
    for reply, response in zip(messages[1::2], messages[2::2]):
        told = re.search(r"The current state is (\{.*\})\.", response["content"])
        if told:
            belief = json.loads(told[1])
        elif not response["content"].startswith("Invalid move"):
            try:
                belief = json.loads(reply["content"].splitlines()[-1])["state"]
            except ValueError:
                pass
    return belief


def _all_actions(world: BlocksWorld | GridWorld) -> list[str]:
    if isinstance(world, GridWorld):
        return list(MOVES)
    blocks = sorted(world.goal["on"])
    single = [f"{name}({x})" for name in ("pick_up", "put_down") for x in blocks]
    double = [
        f"{name}({x}, {y})" for name in ("stack", "unstack") for x in blocks for y in blocks if x != y
    ]
    return single + double
