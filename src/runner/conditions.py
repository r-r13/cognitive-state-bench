"""Play tasks one move at a time under each condition.

Trajectories are generators: they yield a Request and are sent back a Generation. This lets
the caller batch many tasks together.
"""

import hashlib
import json
import re
from collections.abc import Generator
from dataclasses import asdict, dataclass, field

from src.envs.tasks import world_from_task
from src.models.base import Generation, Request
from src.runner import prompts

# best_of_n comes after the two conditions that set its N.
CONDITIONS = ("bfs", "direct", "cot", "verifier_binary", "verifier_explanatory", "best_of_n")
VERIFIER_CONDITIONS = ("verifier_binary", "verifier_explanatory")
MAX_ATTEMPTS = 4  # the first try plus 3 retries

_ACTION_FIELD = re.compile(r'"action"\s*:\s*"((?:[^"\\]|\\.)*)"')


@dataclass(frozen=True)
class Settings:
    """Everything that must stay the same within one results file."""

    seed: int = 0
    temperature: float = 0.7
    max_new_tokens: dict = field(default_factory=lambda: {"direct": 256, "reasoning": 1024})

    def to_dict(self) -> dict:
        return asdict(self)


def request_seed(
    settings: Settings, model: str, task_id: str, trajectory: int, step: int, attempt: int
) -> int:
    """Seed for one request.

    The condition is left out on purpose. cot, both verifiers and the first best_of_n
    trajectory then get the same random draws until a move is rejected, so comparing them
    is less noisy.
    """
    return _hash(settings.seed, model, task_id, trajectory, step, attempt)


def parse_output(text: str) -> dict:
    """Return the last JSON object in `text`, or raise ValueError if it breaks the format."""
    decoder = json.JSONDecoder()
    turn = None
    position = text.find("{")
    while position != -1:
        try:
            turn, end = decoder.raw_decode(text, position)
        except (ValueError, RecursionError):
            turn, end = None, position + 1
        position = text.find("{", end)
    if turn is None:
        raise ValueError("Malformed output: the reply does not end with a valid JSON object.")
    if type(turn.get("step")) is not int:
        raise ValueError('Malformed output: "step" must be an integer.')
    if not isinstance(turn.get("action"), str):
        raise ValueError('Malformed output: "action" must be a string.')
    if not isinstance(turn.get("state"), dict):
        raise ValueError('Malformed output: "state" must be an object.')
    confidence = turn.get("confidence")
    if type(confidence) not in (int, float) or not 0 <= confidence <= 1:
        raise ValueError('Malformed output: "confidence" must be a number from 0 to 1.')
    return turn


def play(
    task: dict, condition: str, model: str, settings: Settings, trajectory: int = 0
) -> Generator[Request, Generation, dict]:
    """Play one trajectory and return its log."""
    world = world_from_task(task)
    state = world.initial_state()
    k = task["k"]
    has_verifier = condition in VERIFIER_CONDITIONS
    reasoning = condition != "direct"
    max_new_tokens = settings.max_new_tokens["reasoning" if reasoning else "direct"]
    messages = [_user(prompts.first_prompt(task, state, reasoning))]
    turns = []
    state_revealed = False

    for step in range(1, k + 1):
        for attempt in range(1, MAX_ATTEMPTS + 1 if has_verifier else 2):
            generation = yield Request(
                messages=tuple(messages),
                seed=request_seed(settings, model, task["task_id"], trajectory, step, attempt),
                temperature=settings.temperature,
                max_new_tokens=max_new_tokens,
            )
            turn, state = _judge(world, state, generation)
            turns.append(
                {
                    "step": step,
                    "attempt": attempt,
                    **turn,
                    "state_revealed": state_revealed,
                    "prompt_tokens": generation.prompt_tokens,
                    "output_tokens": generation.output_tokens,
                }
            )
            messages.append({"role": "assistant", "content": generation.text})
            accepted = turn["outcome"] == "accepted"
            if accepted or not has_verifier:
                messages.append(_user(prompts.next_step(step + 1, k, reasoning)))
                break
            if condition == "verifier_binary":
                messages.append(_user(prompts.binary_feedback(step, k)))
            else:
                messages.append(
                    _user(prompts.explanatory_feedback(step, k, turn["reason"], state))
                )
                state_revealed = True
        if has_verifier and not accepted:
            break

    # Without a verifier, one failed turn already leaves too few moves to reach the goal.
    return {"success": world.is_goal(state), "turns": turns}


def play_all(
    task: dict, condition: str, model: str, settings: Settings, n: int = 1
) -> Generator[Request, Generation, list[dict]]:
    """Play n full trajectories. Only best_of_n uses more than one."""
    trajectories = []
    for i in range(n):
        trajectories.append((yield from play(task, condition, model, settings, i)))
    return trajectories


def play_bfs(task: dict) -> list[dict]:
    """Solve the task without a model, checking every move with the verifier."""
    world = world_from_task(task)
    state = world.initial_state()
    turns = []
    for step, action in enumerate(world.solve_bfs(), start=1):
        state = world.apply_action(state, action)
        turns.append({"step": step, "action": action, "true_state": state})
    return [{"success": world.is_goal(state) and len(turns) == task["k"], "turns": turns}]


def best_of_n_sizes(
    records: list[dict], tasks: list[dict], model: str, settings: Settings
) -> dict[str, int]:
    """Return N for each task id, so that average cost matches verifier_binary.

    Within each (env, k), verifier_binary costs as much as some number of cot runs, such as
    1.3. Then 30% of the tasks get 2 trajectories and the rest get 1. The seed picks which,
    regardless of results. N is never below 1, even if the verifier costs less than cot.
    """
    tokens = {
        (r["task_id"], r["condition"]): r["output_tokens"] for r in records if r["model"] == model
    }
    groups = {}
    for task in tasks:
        groups.setdefault((task["env"], task["k"]), []).append(task["task_id"])

    sizes = {}
    for task_ids in groups.values():
        totals = {}
        for condition in ("cot", "verifier_binary"):
            missing = [i for i in task_ids if (i, condition) not in tokens]
            if missing:
                raise ValueError(f"best_of_n needs {condition} results for {missing[0]} first")
            totals[condition] = sum(tokens[i, condition] for i in task_ids)
        ratio = max(1.0, totals["verifier_binary"] / max(1, totals["cot"]))
        base = int(ratio)
        extra = round((ratio - base) * len(task_ids))
        shuffled = sorted(task_ids, key=lambda i: _hash(settings.seed, "best_of_n extra", i))
        for position, task_id in enumerate(shuffled):
            sizes[task_id] = base + (position < extra)
    return sizes


def _hash(*parts: object) -> int:
    """A 32-bit number that is the same on every machine."""
    return int.from_bytes(hashlib.sha256(json.dumps(parts).encode()).digest()[:4])


def action_logprob(generation: Generation) -> tuple[float, int] | None:
    """Return the total log-probability of the action's tokens, and how many there are.

    Return None if the model gave no log-probabilities or the tokens cannot be lined up with
    the text, such as when a character is split between two tokens after the action.
    """
    fields = list(_ACTION_FIELD.finditer(generation.text))
    if not fields:
        return None
    action_start, action_end = fields[-1].span(1)
    total, count = 0.0, 0
    end = len(generation.text)
    for token, logprob in zip(reversed(generation.tokens), reversed(generation.logprobs)):
        if end <= action_start:
            break
        start = end - len(token)
        if start < 0 or generation.text[start:end] != token:
            return None
        if start < action_end and end > action_start:
            total += logprob
            count += 1
        end = start
    return (total, count) if count else None


def _judge(world, state: dict, generation: Generation) -> tuple[dict, dict]:
    """Score one reply. Return its log entry and the true state afterwards."""
    turn = {
        "output": generation.text,
        "action": None,
        "believed_state": None,
        "confidence": None,
        "action_logprob": None,
        "action_tokens": None,
    }
    try:
        parsed = parse_output(generation.text)
    except ValueError as error:
        outcome, reason = "malformed", str(error)
    else:
        turn["action"] = parsed["action"]
        turn["believed_state"] = parsed["state"]
        turn["confidence"] = parsed["confidence"]
        turn["action_logprob"], turn["action_tokens"] = action_logprob(generation) or (None, None)
        is_valid, reason = world.verify(state, parsed["action"])
        if is_valid:
            outcome = "accepted"
            state = world.apply_action(state, parsed["action"])
        else:
            outcome = "malformed" if reason.startswith("Malformed action") else "illegal"
    turn["outcome"] = outcome
    turn["reason"] = reason
    turn["true_state"] = state
    turn["state_match"] = turn["believed_state"] == state
    return turn, state


def _user(content: str) -> dict:
    return {"role": "user", "content": content}
