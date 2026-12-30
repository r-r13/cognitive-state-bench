# cognitive-state-bench

How well do small language models keep track of a changing world, and how much does a simple
rule-checker help?

This benchmark gives a model a puzzle and asks for one move at a time. After every move, the model must
also say what the world looks like now and how confident it is. A program knows the true state, so each
answer can be checked exactly. The benchmark measures three things:

- **State tracking:** how quickly the model's picture of the world goes wrong as tasks get longer.
- **Recovery:** whether feedback from a rule-checker (a *verifier*) helps more than extra attempts at a
  similar token cost.
- **Calibration:** whether the model's confidence matches how often it is right.

The models are `Qwen/Qwen2.5-7B-Instruct` and `meta-llama/Llama-3.2-3B-Instruct`.

> **Status (December 2026):** the environments, tasks, runner and metrics are finished and tested. Only
> small Qwen pilots have been run so far. Official runs, Llama runs, figures and the replay demo are
> still to come.

## The tasks

There are 500 tasks: 50 per environment at each horizon k = 2, 4, 6, 8 and 10. Horizon k means that the
shortest solution takes exactly k moves.

| Environment | The puzzle | Actions |
| :--- | :--- | :--- |
| **Blocksworld** | Rearrange 4 lettered blocks into a goal layout | `pick_up`, `put_down`, `stack`, `unstack` |
| **Gridworld** | Cross an 8x8 grid with walls and obstacles that move on a fixed cycle | `up`, `down`, `left`, `right`, `wait` |

At each step the model replies with JSON, where `state` is the world after the move:

```json
{"step": 1, "action": "unstack(A, D)", "state": {"on": {"A": "hand", "B": "table", "C": "B", "D": "table"}}, "confidence": 0.8}
```

## The conditions

| Condition | What the model gets |
| :--- | :--- |
| `direct` | Replies with JSON only, with no reasoning |
| `cot` | Reasons step by step before the JSON |
| `verifier_binary` | `cot`, plus "Invalid move" after an illegal move and up to 3 retries per step |
| `verifier_explanatory` | `cot`, plus the broken rule and the true state, and up to 3 retries per step |
| `best_of_n` | Several full `cot` attempts, with a token budget matched to `verifier_binary` where possible |
| `bfs` | No model: a search algorithm that always finds a shortest solution |

`direct` and `cot` are never told that a move was illegal. They play on, which shows whether early
mistakes snowball.

## Quick start

You need Python 3.11 or newer. A mock model stands in for the real ones, so no GPU is needed.

```
git clone https://github.com/r-r13/cognitive-state-bench.git
cd cognitive-state-bench
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` on Windows, or `source .venv/bin/activate` on
Linux and macOS. Then install the requirements and run the tests:

```
pip install -r requirements.txt
python -m pytest
```

Run a small benchmark with the mock model and print its metrics:

```
python -m src.runner.run --model mock --limit 2
python -m src.metrics.report results/mock_run.jsonl
```

The mock's scores are made up and say nothing about real models.

## Running the real models

The real models run on GPUs in float16. The project uses free Kaggle notebooks with **GPU T4 x2** and
internet turned on:

```
pip install -r requirements-gpu.txt
python -m src.runner.run --model qwen --batch-size 8
```

Use `--model llama` for Llama. It needs approved access on Hugging Face and an `HF_TOKEN` environment
variable.

- Results are saved to `results/<run name>.jsonl` after every task. Running the same command again
  skips the finished ones.
- `--conditions`, `--envs`, `--horizons` and `--limit` run part of the benchmark. `--help` lists every
  option.
- The random seed is fixed, and each log records the model revision, library versions and GPUs.

## Metrics

`python -m src.metrics.report <logs>` prints these for each model and environment:

- **Success:** the task reached its goal, with a 95% interval. In `direct` and `cot`, every move must
  also be legal.
- **Legal moves and state match:** how often the first attempt at a step was legal, and how often the
  reported state was exactly right.
- **H50:** the shortest horizon where success drops below 50%.
- **Calibration error (ECE):** the gap between confidence and accuracy, using both the confidence the
  model writes and the probability it gave its action.
- **Cost:** output tokens and time per task.

## Pilot results

These come from a small Qwen pilot with 2 tasks per environment and horizon. They were used to test the
setup and are too few to support conclusions.

| Condition | Blocksworld solved | Gridworld solved |
| :--- | :--- | :--- |
| `direct` | 0 of 10 | 0 of 10 |
| `cot` | 1 of 10 | 0 of 10 |
| `verifier_binary` | 1 of 10 | 1 of 10 |

Qwen gave a confidence of 1 on almost every move, even though most of its moves or states were wrong. Across the 60 runs in this pilot, Qwen gave a confidence of 1 on 334 of 346 moves, including retries. Only 22 of those 334 were fully correct, meaning the move was legal and the reported state was right. The log is `results/pilot_qwen2.jsonl`.

## Project layout

| Path | Contents |
| :--- | :--- |
| `src/envs/` | The two environments, their rule-checkers, solvers and task generator |
| `src/models/` | The mock model and the Hugging Face backend |
| `src/runner/` | Prompts, conditions, logging and the main command |
| `src/metrics/` | Metrics and the report command |
| `data/tasks/` | The 500 generated tasks |
| `results/` | Logs from real model runs |
| `tests/` | The test suite |
| [`docs/guide.md`](docs/guide.md) | The original project plan in plain English |
| [`docs/worklog.md`](docs/worklog.md) | Design decisions, reasons and history |
