# Worklog

Newest entry first. The rules for entries are in `CLAUDE.md`.

## 2026-12-28 (second entry): Pilots finished, memory fix confirmed

### What changed

- The user reran the crashed task on Kaggle. `results/pilot_qwen2.jsonl` now has all 60 results, and the
  first 59 are unchanged.
- The user ran a memory test, `results/pilot_qwen3.jsonl`: 8 Gridworld tasks at k=10 in
  `verifier_explanatory`.
- Added the metrics code, described in the entry below. No other code changed.

### Results

- **Memory:** the fix works on T4 x2. Two conversations of up to 8,654 tokens ran together, longer than
  the roughly 7,800 tokens estimated for the single one that crashed. Eight that long at once did not
  come up.
- **`verifier_explanatory`** works with the real model: no malformed replies, and the revision is logged.
- **Second pilot, complete:** `direct` 0/20, `cot` 1/20, `verifier_binary` 2/20.
- **Third pilot:** 0 of 8 solved. 49% of first attempts were legal. State-match was 25% at step 1 and 0% at
  every later step before a reveal. After a reveal it was only 3%, so Qwen did not simply copy the true
  state and carry on correctly.

### Main concern: Qwen is close to the floor

If success and state-match are near zero from the first step, there is little room to show tracking
getting worse with k, which is the main question. The pilots have 2 to 8 tasks per group, so this is a
warning and not a finding.

### Recommendation, not yet decided by the user

| Recommendation | Why | Alternative |
| :--- | :--- | :--- |
| Start the official Qwen run with k=2 and 4 only, in all conditions | Very roughly 4 to 5 GPU hours. These are the easiest tasks, so they show whether the conditions differ at all. The other horizons can be added to the same log, so nothing is wasted | The full run at once, very roughly 25 to 35 GPU hours |

If k=2 and 4 are also near zero, rethink the design before using more GPU time. Easier tasks, such as
k=1 or 3 blocks, are one option.

### Test status

- 232 passed on Python 3.14.11, with `tests/test_hf.py` skipped because torch is not installed.
- 21 passed in `tests/test_hf.py` on Python 3.11.9 with torch (CPU), run before the metrics were added.
  `src/models/` has not changed since.
- **Not tested:** `best_of_n` with a real model, and Llama.

### Open questions

- **Floor:** are k=2 and 4 easy enough to separate the conditions?
- **Confidence:** Qwen's written confidence and its action probabilities are both near 100% in the CoT
  conditions. Is there another useful signal?
- **Verifier-adjusted confidence** in the guide's third figure is still undefined.
- **Token budget figure:** still needs a decision on extra runs at fixed N, such as 1, 2, 4 and 8.
- **Kaggle files:** not yet confirmed that a background run ("Save & Run All") keeps its log.
- **Llama access:** still needs approval on Hugging Face and an `HF_TOKEN` on Kaggle.

### Next step

The user commits and pushes, then runs this on Kaggle (GPU T4 x2, internet on) from a fresh clone:

```
pip install -r requirements-gpu.txt
python -m src.runner.run --model qwen --horizons 2 4 --batch-size 8
```

Put `results/qwen.jsonl` in `results/` and check it with
`.venv\Scripts\python -m src.metrics.report results/qwen.jsonl` before running k=6, 8 and 10.

## 2026-12-28: Second pilot and GPU memory fix

### What changed

- The user ran the second Qwen pilot on Kaggle (`results/pilot_qwen2.jsonl`). It saved 59 of 60 results,
  then ran out of GPU memory. Only `gridworld_k10_000` in `verifier_binary` is missing.
- `src/models/hf.py` now reads prompts 512 tokens at a time, and splits a batch in half and retries if
  it does not fit in GPU memory.
- Corrected yesterday's entry: no Gridworld `cot` turn skipped its reasoning in the first pilot. The
  first count (17 of 60) missed JSON spread over several lines.

### Second pilot results

| | First pilot | Second pilot |
| :--- | :--- | :--- |
| Blocksworld `cot` turns without reasoning | 54 of 60 | 0 of 60 |
| Blocksworld turns with an extra `"hand"` field | 26 of 168 | 0 of 162 |
| `cot` and `verifier_binary` replies at the 1,024-token limit | 3 of 229 | 0 of 211 |
| Malformed turns | 6 of 349 | 11 of 331 |
| Confidence of exactly 1 | 345 of 349 | 320 of 331 |
| Solved: `direct`, `cot`, `verifier_binary` | 1/20, 0/20, 2/20 | 0/20, 1/20, 2/19 |

- The prompt fixes worked. Qwen now follows the protocol, so its low scores reflect the task.
- 10 of the 11 malformed turns put `confidence` inside `state`. 8 of them are one task, where the model
  kept copying its own first mistake. This stays malformed, because the protocol asks for strict JSON.
- The model revision is now logged.

### The crash

Only one conversation was still running, so batch size was not the cause. The failed 3.19 GiB request
matches an attention table for about 7,800 tokens, which grows with the square of the length. A
7,360-token conversation needs 2.83 GiB by the same sum, and that one fitted in the first pilot. This is
inferred from the sizes, not measured on the GPU.

### Decisions

The user left the approach to Claude ("Do what you think is best to move forward").

| Decision | Why | Rejected alternative |
| :--- | :--- | :--- |
| Read prompts in chunks of 512 tokens | Removes the squared growth and gives the same replies in tests | A smaller batch size, which cannot help a single conversation; shortening the history, which changes the experiment |
| Also split a batch that does not fit | Several long conversations can still fill the GPU together. Each request keeps its own seed | A fixed smaller batch size, which slows every run |

### Test status

- 212 passed on Python 3.14.11, with `tests/test_hf.py` skipped because torch is not installed.
- 21 passed in `tests/test_hf.py` on Python 3.11.9 with torch 2.16.0 (CPU) and transformers 5.27.1.
- Chunked and unchunked replies also matched in float16 with the memory-hungry attention method forced.
- **Not tested:** the memory fix on a real GPU, `verifier_explanatory` and `best_of_n` with a real model,
  and Llama.

### Open questions

- **Memory:** does the fix hold on a T4, including 8 long conversations at once?
- **Speed:** scaling this pilot up gives very roughly 26 GPU hours for all five LLM conditions with Qwen.
- **Confidence:** still almost always 1, so calibration will probably rely on log-probabilities.
- **Token budget figure:** still needs a decision on extra runs at fixed N, such as 1, 2, 4 and 8.
- **Llama access:** still needs approval on Hugging Face and an `HF_TOKEN` on Kaggle.

### Next step

The user commits and pushes, then runs both commands in a new Kaggle session, from a fresh clone. The
first finishes the missing task. The second tests 8 long conversations at once:

```
python -m src.runner.run --model qwen --run-name pilot_qwen2 --limit 2 --batch-size 8 --conditions direct cot verifier_binary
python -m src.runner.run --model qwen --run-name pilot_qwen3 --limit 8 --batch-size 8 --envs gridworld --horizons 10 --conditions verifier_explanatory
```

If both finish, the official Qwen run can start.

### Later the same day: metrics

Built while Kaggle ran, at the user's suggestion. `src/metrics/core.py` computes the metrics and
`src/metrics/report.py` prints them as tables:

```
.venv\Scripts\python -m src.metrics.report results/pilot_qwen2.jsonl
```

Claude made these choices while building:

| Decision | Why | Rejected alternative |
| :--- | :--- | :--- |
| H50 is the shortest tested k with success below 50% | Follows the guide's definition | Interpolating between horizons |
| Both ECE figures use the same event, a legal move and a correct state | They can be compared, and it is what the prompt asks for | Scoring the action's probability on legality alone |
| Compare conditions with McNemar's exact test | They share seeds and tasks, so results come in pairs | Comparing two separate success rates |
| Show 95% Wilson intervals for success | They work near 0%, where Qwen is | The simple interval, which has zero width at 0% |
| Refuse logs that repeat a task or differ in settings | Mixed runs would be invisible in the averages | Trusting the user to keep runs apart |

- 232 passed on Python 3.14.11 with the new `tests/test_metrics.py`. Those 20 also passed on 3.11.9.
- **Warning for the report:** a verifier task stops when a step fails, so its legal and state-match
  rates cover only the steps it reached. Later steps come from the tasks that went well.
- **Open:** the guide plans a reliability diagram of "raw vs. verifier-adjusted confidence", but
  verifier-adjusted confidence is not defined yet. The figures are not started either.

## 2026-12-27: First Kaggle pilot and prompt fixes

### What changed

- Set up the second PC. Git there now uses the Windows certificate store
  (`git config --global http.sslBackend schannel`), because its own certificate list failed for GitHub.
- The user ran the first Qwen pilot on Kaggle: 20 tasks in `direct`, `cot` and `verifier_binary`. The
  log is `results/pilot_qwen.jsonl`. It is evidence for the changes below, not an official result.
- **Prompts:** every CoT turn now asks for reasoning first and one JSON object for the current step
  only. The Blocksworld rules say how to write a held block.
- **Revision:** `src/models/hf.py` looks up the model revision before loading and pins to it.

### Pilot results (old prompts)

| Condition | Blocksworld solved | Gridworld solved | Seconds |
| :--- | :--- | :--- | :--- |
| `direct` | 1/10 | 0/10 | 157 |
| `cot` | 0/10 | 0/10 | 1,223 |
| `verifier_binary` | 1/10 | 1/10 | 1,004 |

- **Skipped reasoning:** 54 of 60 Blocksworld `cot` turns had no reasoning before the JSON, so
  Blocksworld `cot` was mostly `direct` under another name. No Gridworld turn skipped it (corrected on
  2026-12-28).
- **Playing ahead:** some replies contained later steps, and the last JSON object is the one scored.
- **Extra field:** 26 of 168 Blocksworld turns added a separate `"hand"` field to the state, which can
  never match.
- **Confidence:** exactly 1 in 345 of 349 turns, so verbalized calibration may tell us little.
- **Retries:** 15 of 58 retries repeated the move that had just been rejected.
- **Revision:** logged as `null`. The pilot's exact model revision is therefore not recorded.
- The notebook reported that its kernel died, but all 60 results were saved. The cause is unknown.

### Decisions

The user approved the prompt and revision fixes ("Fix them"), and left the `"hand"` line to Claude
("Do whatever you think is best"). The reasons are Claude's.

| Decision | Why | Rejected alternative |
| :--- | :--- | :--- |
| Repeat the reasoning reminder on every CoT turn, including retries | Without reasoning, `cot` does not test CoT. The aim is to follow the protocol, not to raise scores | Keeping the prompts; reminding only in the first prompt |
| Same reminder in all CoT conditions, none in `direct` | They still differ only in the feedback after a rejected move | A reminder per condition |
| Explain `"hand"` in the shared Blocksworld rules | A format mix-up is not a state-tracking error. All conditions, including `direct`, get the line | Accepting the extra field when scoring, which means guessing what the model meant |
| Look up the revision, then load exactly that one | transformers 5.27.1 did not report it on Kaggle | Reading it from the loaded model |
| Run a second small pilot under a new name | The runner does not detect changed prompts, so reusing a log would mix old and new ones | Starting the official runs |

### Test status

- 212 passed on Python 3.14.11, with `tests/test_hf.py` skipped because torch is not installed.
- 16 passed in `tests/test_hf.py` on Python 3.11.9 with torch 2.16.0 (CPU) and transformers 5.27.1, in
  a temporary environment. The other tests also passed on 3.11, which had only been checked for syntax.
- A small mock run finished in all six conditions.
- The revision lookup and the new prompt were checked with the real Qwen tokenizer.
- **Not tested:** the new prompts and the pinned loading of real weights on a GPU, and Llama.

### Open questions

- **New prompts:** does Qwen now reason on every turn and stop at the current step?
- **Batch size:** 8 worked on T4 x2 in the pilot. Longer conversations in the full run could still run
  out of memory.
- **Speed:** scaling the pilot up gives very roughly 32 GPU hours for all five LLM conditions with Qwen,
  against about 30 free hours a week. More reasoning will add to that.
- **Reply limits:** 256 is plenty for `direct` (longest reply 65). 3 of 229 reasoning replies hit
  1,024, which may rise with the new prompts.
- **Malformed output:** 6 of 349 turns. Check again with the new prompts.
- **Confidence:** if it stays at 1, should calibration rely on log-probabilities?
- **Token budget figure:** still needs a decision on extra runs at fixed N, such as 1, 2, 4 and 8.
- **Kaggle files:** the log survived the kernel message, but not yet shown to survive the end of a
  session. Download it before stopping.
- **Llama access:** still needs approval on Hugging Face and an `HF_TOKEN` on Kaggle.

### Next step

The user commits and pushes, then runs the second pilot in a new Kaggle session (GPU T4 x2, internet
on), from a fresh clone:

```
pip install -r requirements-gpu.txt
python -m src.runner.run --model qwen --run-name pilot_qwen2 --limit 2 --batch-size 8 --conditions direct cot verifier_binary
```

Download `results/pilot_qwen2.jsonl` before stopping the session. Compare it with the first pilot on
skipped reasoning, replies at the token limit, extra state fields and GPU time. Do not start official
runs before that. `src/metrics/` is still not started.

## 2026-12-24 (second entry): Tasks, runner and model backend

### What changed

- **Tasks:** `src/envs/generate_tasks.py` writes the 500 tasks in `data/tasks/`, 50 per environment for
  each k. `src/envs/tasks.py` loads them.
- **Runner:** `src/runner/` plays all six conditions, logs after every task and resumes after a crash.
- **Models:** `src/models/mock.py` runs offline. `src/models/hf.py` runs Qwen and Llama through
  transformers, with batching and log-probabilities.
- **Tests:** added `tests/test_tasks.py`, `tests/test_runner.py` and `tests/test_hf.py`.

### Decisions the user made

The user picked both from options Claude offered. The reasons are the ones given with the options.

| Decision | Why | Rejected alternatives |
| :--- | :--- | :--- |
| Temperature 0.7 with fixed seeds in every LLM condition | `best_of_n` then differs from `cot` only in the number of attempts, and verifier retries are less likely to repeat the same move. The cost is noisier single runs | Temperature 0 except in `best_of_n`; deciding after a pilot |
| `best_of_n` mixes two N values within each group | The average budget matches the verifier's. Rounding N up gave `best_of_n` about 1.8 times the verifier's tokens in the mock run | Rounding up; rounding to nearest, which often gives N=1, the same as `cot` |

### Decisions Claude made while building

These were reported to the user, but not discussed one by one.

| Decision | Why | Rejected alternative |
| :--- | :--- | :--- |
| Every Gridworld task has a route that would be shortest without obstacles but hits one | Otherwise many tasks could be solved while ignoring the obstacles | Accepting any world with the right k |
| All CoT conditions share one first prompt that never mentions a verifier | Any difference then comes from the feedback alone | A separate prompt per condition |
| Request seeds do not depend on the condition | `cot`, both verifiers and the first `best_of_n` trajectory get the same draws until a move is rejected, so comparisons are less noisy. They must be analysed as pairs | Independent seeds per condition |
| Any format error is malformed output, including a confidence outside 0-1 | The protocol asks for strict JSON | Repairing or guessing values |
| A log refuses results made with other settings or another N | Mixed results would be invisible in the averages | Trusting the user to keep runs apart |
| Turn off the models' published sampling defaults | Qwen's repetition penalty of 1.05 would punish repeating block names and cells. Top-p and top-k would differ by model | Using each model's defaults |
| Fix the date in Llama's prompt | Its chat template inserts today's date, so prompts would change daily | Leaving the template alone |
| Each request in a batch has its own random numbers | transformers shares one random stream per batch, so a reply would depend on its neighbours | The built-in sampling |
| Log action log-probabilities at temperature 1 | This is the model's own confidence, before the sampling temperature changes it | Logging them at 0.7 |
| Stop if any weights are not on a GPU | A model that does not fit is partly moved to the CPU, which is extremely slow. A first check based on the device map did not work, because the map can be empty | Checking the device map |

### Things to mention in the report

- The 50 Blocksworld tasks at k=2 are only 11 different puzzles with the letters swapped. It is 22 at
  k=4, and 33, 33 and 29 at k=6, 8 and 10. 4 blocks do not allow many more at k=2.
- Obstacles force a longer solution in 18, 13, 20, 18 and 22 of the 50 Gridworld tasks at k=2 to 10.
- `best_of_n` will score close to `cot` whenever the verifier adds few tokens. If the verifier costs
  less than `cot`, N stays at 1 and `best_of_n` costs more, so report both token counts.
- Mock scores say nothing about the real models. The mock's error rates are made up.

### Test status

- 211 passed in the project's `.venv` on Python 3.14.2. `tests/test_hf.py` is skipped there, because
  torch is not installed.
- 15 passed in `tests/test_hf.py` on Python 3.13 with torch 2.16.0 (CPU) and transformers 5.27.1, in a
  temporary environment outside the project. They use tiny random models.
- Deliberate bugs in scratch copies were caught: four in the runner and four in the backend.
- A full mock run finished all 500 tasks in all six conditions. In the first full run with mixed N,
  `best_of_n` cost within 1.3% of `verifier_binary` in every group.
- **Not tested:** the real models and tokenizers, any GPU, and splitting a model across two GPUs.
  Python 3.11 was only checked for syntax.

### Open questions

- **Batch size:** does 8 fit on T4 x2 with Qwen, including long verifier conversations?
- **Speed:** how many GPU hours does the full run need, against about 30 free hours a week?
- **Reply limits:** 256 tokens for `direct` and 1,024 for the rest are guesses. Changing them later
  means a new log.
- **Malformed output:** how often do the real models break the format?
- **Token budget figure:** the guide plans accuracy against token budget, but `best_of_n` gives one
  budget per group. A curve needs extra runs at fixed N, such as 1, 2, 4 and 8.
- **Kaggle files:** still unconfirmed that logs survive the end of a session.
- **Llama access:** still needs approval on Hugging Face and an `HF_TOKEN` on Kaggle.

Settled since the last entry: temperature.

### Next step

The user commits and pushes, then runs this pilot on Kaggle (GPU T4 x2, internet on) from the repo
folder:

```
pip install -r requirements-gpu.txt
python -m src.runner.run --model qwen --run-name pilot_qwen --limit 2 --batch-size 8 --conditions direct cot verifier_binary
```

Use `results/pilot_qwen.jsonl` to answer the first four open questions before any official run.
`src/metrics/` is not started and can be built on the mock log in the meantime.

## 2026-12-24: Setup, environments and tests

### What changed

- Added the project files (`CLAUDE.md`, Git config, requirements, `pytest.ini`), the folders and a
  local `.venv`.
- Added `src/envs/blocksworld.py`, `src/envs/gridworld.py` and `tests/test_envs.py`.
- Corrected the example state in `docs/guide.md`. It had B and C both on A, which is impossible.
  After `unstack(B, A)`, C is now on the table.

### Decisions from the project brief

| Decision | Why |
| :--- | :--- |
| Every LLM condition runs one move at a time | If direct/cot had to guess the whole plan while the verifier went step by step, the comparison would not isolate the verifier's effect |
| direct/cot continue after an illegal move | Shows whether one early mistake makes later state beliefs drift (error snowballing) |
| best_of_n matches `verifier_binary`'s token budget | Compares checking at the end with checking at every step, at equal cost |
| Keep a BFS condition | It is the 100% ceiling. The puzzles are test tracks for state tracking, not problems that need a better solver |
| Horizon k is the shortest BFS solution, and the model gets exactly k accepted moves | Gives k one exact, checkable meaning |
| k=10 needs 4-6 blocks, and block count is recorded per task | 3 blocks max out at 8 optimal actions (now covered by a test) |
| Save after every task and resume by `(task_id, condition, model)` | Kaggle sessions can disconnect |
| Commit official logs, ignore mock ones | Official logs feed the results and the replay demo; mock logs are disposable |

### Decisions from the spec review

Claude proposed these after reviewing the brief, and the user accepted them all as defaults.

| Decision | Why | Rejected alternative |
| :--- | :--- | :--- |
| "Frozen" means an illegal move changes nothing, but later legal moves still apply | Matches the guide's flowchart, and later turns can still be scored | Locking the state for the rest of the task |
| direct/cot get k turns; verifier conditions get k accepted moves and fail after 4 attempts on one step | direct/cot continue past illegal moves, so they cannot always reach k accepted moves | One rule for all conditions |
| A rejected move does not advance the Gridworld clock | Time is part of the state, so freezing the state freezes time | Obstacles keep moving during retries |
| `state` is the world after the action | Matches the guide's example | State before the action |
| Main Blocksworld tasks use 4 blocks at every k | If block count grew with k, the two effects could not be separated. 4 blocks reach 12 optimal actions, so they cover k=10 | Mixing 3-6 blocks, now a side experiment |
| State-match and legal-move rate are headline metrics alongside success | One legal detour makes the goal unreachable in k moves, so success also measures planning and may be near zero even at k=2 | Success as the only headline |
| Verifier success counts accepted moves only; first-attempt legality is separate | The guide's "every single move legal" would fail tasks the verifier rescued | The guide's definition |
| Score state-match on first attempts, and separate steps after a reveal | `verifier_explanatory` shows the model the true state, which it can copy | Scoring all attempts together |
| Confidence is the probability that the action is legal and the state is correct | ECE needs a defined event | Leaving it undefined |
| `best_of_n` runs after `verifier_binary`, with N per model, environment and k | N depends on the measured token budget | One global N |
| A valid best_of_n trajectory is legal and reaches the goal | Legality alone is not success | Legality only |
| Malformed output is a failed attempt, logged separately | A formatting failure is not a state-tracking failure | Counting it as an illegal move |

### Implementation choices

- Gridworld states include the agent, obstacle positions and time `t`. The model must track the
  obstacles too, and `t` sets their next move.
- The Gridworld solver searches (cell, t mod period). Patrols repeat, so this covers every case.
- Impossible states raise `ValueError`; bad actions return `False`. The first is a bug in our code,
  the second is model behaviour to measure.
- Patrols may pause but not jump, enter walls or share a cell with each other.
- Solver tests compare against separately written reference models, solved by relaxation. Small
  Gridworld cases are also checked by trying every action sequence.

### Test status

- 119 passed on Python 3.14.2, and 119 passed on 3.13.
- Python 3.11 was only checked for syntax, because it is not installed here.
- Four deliberate bugs in scratch copies (no swap check, both BFS queues turned into stacks, no
  obstacle timing in the solver) each made at least 3 tests fail.

### Open questions

- **Temperature:** `best_of_n` needs sampling. Which temperature should each condition use?
- **Kaggle GPU:** reports say the P100 no longer works with Kaggle's PyTorch and may have been
  retired. Plan for T4 x2, but confirm on Kaggle.
- **Memory:** Qwen-7B weights take about 14.2 GiB in float16, which barely fits one T4. Splitting
  across two T4s needs testing.
- **GPU time:** a rough estimate is 40+ hours for Qwen alone without batching, against about 30 free
  hours a week. Run a small timing pilot before the full runs.
- **Kaggle files:** confirm that logs survive the end of a session. Resume depends on it.
- **Llama access:** the model is gated, so request Hugging Face access early.

### Next step

Write the task generator: 50 tasks per environment for each k in 2, 4, 6, 8, 10, saved in
`data/tasks/`, with the BFS length checked to be exactly k and the block count recorded. Not started.
