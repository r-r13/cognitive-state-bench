# cognitive-state-bench

A benchmark of state-tracking drift, hallucination recovery and confidence calibration in
`Qwen/Qwen2.5-7B-Instruct` and `meta-llama/Llama-3.2-3B-Instruct`, over horizons
k = 2, 4, 6, 8, 10.

`docs/guide.md` is the plain-English background. Where it conflicts with this file, this file wins.

## Layout

| Path | Contents |
| :--- | :--- |
| `src/envs/` | Blocksworld and Gridworld: state, verifier, BFS solver |
| `src/models/` | Model backends, including the offline mock |
| `src/runner/` | Turn-by-turn runner, conditions, logging |
| `src/metrics/` | State-match, success, H50, ECE, cost |
| `src/demo/` | Gradio replay demo |
| `data/tasks/` | Generated tasks |
| `results/` | One `.jsonl` log per run |
| `tests/` | pytest suite |
| `docs/worklog.md` | Decisions and session history |

## Constraints

- Local dev is on two Windows machines (Python 3.14, no GPU). Everything must run offline with
  `--model mock`.
- Official runs use Kaggle GPUs with transformers in float16. Keep code compatible with Python 3.11+.
- Use `pathlib.Path` everywhere.
- Keep torch and transformers out of `requirements.txt`; they belong in `requirements-gpu.txt`.
  Code that local runs or tests import must not import them at module level.
- Do not commit or push. The user does that.

Run the tests with `.venv\Scripts\python -m pytest`, and the benchmark offline with
`.venv\Scripts\python -m src.runner.run --model mock` (`--help` lists the filters).
Print a log's metrics with `.venv\Scripts\python -m src.metrics.report results/<run_name>.jsonl`.
`tests/test_hf.py` is skipped unless `requirements-gpu.txt` is installed; it runs on a CPU.

On Kaggle, choose GPU T4 x2, turn internet on, and set `HF_TOKEN` for Llama, which is gated:

```
pip install -r requirements-gpu.txt
python -m src.runner.run --model qwen --batch-size 8
```

## Turn-by-turn protocol

Every LLM condition proposes one move at a time. Each step outputs strict JSON:

```
{"step": int, "action": str, "state": dict, "confidence": float}
```

- `state` is the world **after** the action.
- `confidence` is the probability that the action is legal **and** the state is correct. The prompt
  must say so.
- In CoT conditions, reasoning text comes before the JSON.

## Conditions

1. `direct`: JSON only, no thinking text. Continues after illegal moves up to k, to measure error
   snowballing.
2. `cot`: reasoning + JSON. Continues after illegal moves up to k.
3. `verifier_binary`: CoT + "Invalid move" feedback, up to 3 retries per step.
4. `verifier_explanatory`: CoT + broken rule + true current state, up to 3 retries per step.
5. `best_of_n`: N full CoT trajectories matching `verifier_binary`'s average token budget, validity
   checked post-hoc.
6. `bfs`: pure-Python optimal solver, the 100% ceiling.

## Design decisions

Reasons are in `docs/worklog.md`.

**Horizon and moves**
- Horizon k means the shortest BFS solution is exactly k steps.
- `direct` and `cot` get exactly k turns. Verifier conditions get exactly k accepted moves, and stop
  as failed when one step uses all 4 attempts (1 + 3 retries).
- In `direct` and `cot`, an illegal move marks the task failed and changes nothing in the true state.
  Later moves are checked against that state, and legal ones still apply.
- A rejected move does not advance the Gridworld clock, so obstacles stay put too.

**Prompts and sampling**
- Every LLM condition samples at temperature 0.7 with fixed seeds.
- All CoT conditions share the same first prompt, which does not mention a verifier. They differ
  only in the feedback after a rejected move.
- Every CoT turn repeats a reminder to reason in words first and give one JSON object for the current
  step only. In the first pilot, Qwen skipped the reasoning in 54 of 60 Blocksworld `cot` turns.
- Real models use temperature alone. Their published defaults are turned off: Qwen's repetition
  penalty of 1.05 would punish repeating block names and cells, and top-p/top-k differ by model.
- Each request in a batch is sampled with its own seed, so batching does not change the draws. Small
  float16 differences between batch sizes can still change a reply, so keep one batch size per run.
- Prompts are read 512 tokens at a time, because one long conversation can otherwise fill a T4. A batch
  that still does not fit is split in half and retried.
- The date in Llama's chat template is fixed, because the template otherwise inserts today's date.
- Request seeds do not depend on the condition. `cot`, both verifiers and the first `best_of_n`
  trajectory therefore get the same draws until a move is rejected. Compare them as pairs.
- In `direct` and `cot`, the model is never told that a move failed.
- The last JSON object in a reply is the one that counts. Broken JSON, a wrong field type or a
  confidence outside 0-1 is malformed output.

**Tasks**
- Main Blocksworld tasks use 4 blocks at every k. The environment supports 3-6; other sizes are a
  side experiment. Record the block count per task.
- 3 blocks max out at 8 optimal actions, so k=10 needs 4-6 blocks.
- `python -m src.envs.generate_tasks` writes 50 distinct tasks per environment and k to
  `data/tasks/`. The files are committed, and the same seed (default 0) reproduces them exactly.
- Blocksworld tasks start and end with an empty hand, and the goal is a full state.
- In every Gridworld task, at least one route that would be shortest without obstacles hits one.
  `steps_without_obstacles` records that shorter length; k minus it is the delay they cause.
- `optimal_plan` is for the `bfs` condition and analysis. Never put it in a prompt.

**Scoring**
- Task success means the accepted moves reach the goal, and in `direct`/`cot` that no move was
  illegal. Report first-attempt legality separately.
- State-match and legal-move rate are headline metrics alongside success.
- Score state-match on first attempts. In `verifier_explanatory`, separate steps that come after the
  true state was revealed.
- State-match mixes tracking with legality: an illegal move leaves the true state unchanged, so a model
  that believes its move happened is marked wrong. Also report state-match on legal moves only, and by
  step before the first failed attempt. Few attempts reach the later steps, so give the counts.
- Malformed output counts as a failed attempt and is logged separately from illegal moves.
- H50 is the shortest tested k with success below 50%.
- Calibration uses first attempts from before any reveal. Correct means a legal move and a correct
  state. ECE uses 10 equal-width bins, once with the written confidence and once with the action's
  probability. The action's probability covers only the action, not the state.
- A verifier task stops when a step fails, so its legal and state-match rates cover only the steps it
  reached. Do not read them as a fair comparison with `cot`.
- Compare conditions on shared tasks with McNemar's exact test.
- `best_of_n` runs after `cot` and `verifier_binary`. For each model, environment and k, take the
  ratio of `verifier_binary` to `cot` output tokens. A ratio of 1.3 gives 30% of the tasks N=2 and the
  rest N=1, so the average budget matches. The seed picks the tasks, regardless of results. N is
  never below 1, so `best_of_n` costs more than a verifier that is cheaper than `cot`.
- Report the actual `best_of_n` and `verifier_binary` tokens side by side. A valid trajectory is fully
  legal and reaches the goal.

**Logging**
- `action_logprob` is the total log-probability of the action's `action_tokens` tokens at temperature 1.
  In CoT conditions it is conditional on the reasoning before it.
- The model revision is looked up on Hugging Face before loading, and the weights and tokenizer are
  pinned to it. `model_info` records that revision, precision, library versions and GPUs for every
  result.
- Append to `results/<run_name>.jsonl` after every task (flush + fsync).
- On restart, skip completed `(task_id, condition, model)`, and tolerate a half-written last line.
- One log holds one set of settings (seed, temperature, token limits). The runner refuses to mix them.
- Commit official result logs. Mock logs (`results/mock_*.jsonl`) are ignored, and the runner reserves
  the `mock_` prefix for the mock model.

## Environment conventions

- Verifiers return `(is_valid: bool, error_reason: str)`; the reason is `""` for a valid move.
  A malformed action returns `False` with a reason starting `Malformed action`. A malformed state is
  a bug in our code and raises `ValueError`.
- Blocksworld state: `{"on": {"A": "table", "B": "hand", "C": "A"}}`, mapping each block to what it
  is on.
- Gridworld state: `{"agent": [row, col], "obstacles": [[row, col], ...], "t": int}`. Row 0 is the
  top, so `up` lowers the row. Obstacles keep a fixed order.
- Optimality tests must use a method independent of the BFS under test.

## Worklog rules

- At the start of a session, read the latest entries in `docs/worklog.md`.
- When the user says "wrap up", add a dated entry: what changed, decisions and why, alternatives
  rejected, open questions, test status, and the exact next step. Include the user's own reasoning,
  not just the outcome.
