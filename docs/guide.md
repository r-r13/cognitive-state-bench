# `cognitive-state-bench`: Simple Project Guide & Updated Plan

> [!NOTE]
> **What is this document?**
> This is a plain-English blueprint for **cognitive-state-bench**. It explains what we are building, why professors care about it, how every experiment works, and all the new design decisions we made together.

---

## 1. The Big Idea (In Plain English)

When you ask a small AI model (like a 3B or 7B open-weight model) to solve a multi-step problem, it has to **remember what the world looks like after every move**.

* **The Problem:** As a task gets longer ($2, 4, 6, 8, 10$ steps), small models quietly lose track of what changed. Worse, their explanations still **sound super confident** even when their mental picture of the world is completely wrong.
* **The Fix We Are Testing:** What if we put a tiny, cheap **rule-checker (verifier)** next to the AI? Every time the AI tries to make a move, the rule-checker checks if that move is actually legal before letting it happen.
* **The Two Core Questions:**
  1. How fast does the AI's mental picture of the world fall apart as tasks get longer (horizon $k = 2 \rightarrow 10$)?
  2. How much does a simple rule-checker recover—and is it actually better than just letting the AI try multiple times at the **same compute cost**?

---

## 2. How the Two Test Worlds Work

We use two simple "puzzle worlds" as controlled test tracks. Using simple worlds lets us know the **exact true state** at every single step without guessing.

> [!IMPORTANT]
> **Why not just use a classical solver?**
> A professor might ask: *"If you already have a rule-checker for Blocksworld, why not just use a normal search algorithm (BFS)?"*
> **Our answer:** We aren't trying to invent a better Blocksworld solver! Blocksworld and Gridworld are **lab test tracks** that stand in for real-world AI agents (like coding or API agents), where an AI must track changing state and a compiler or API rejects invalid calls. We still include a **BFS Solver** in our results as the 100% ceiling baseline.

### World 1: Blocksworld (Precondition & Memory Test)
* **Setup:** 3 to 6 lettered blocks on a table (e.g., `A`, `B`, `C`).
* **Actions:** `pick_up`, `put_down`, `stack`, `unstack`.
* **What it tests:** Can the AI remember simple rules (e.g., *"you can't pick up block A if block B is sitting on top of it"*) after 6–10 moves?

### World 2: Moving-Obstacle Grid (Spatial & Timing Test)
* **Setup:** An 8×8 grid with a start, a goal, and 2–3 obstacles that patrol back and forth on a fixed, clearly explained schedule.
* **Actions:** `up`, `down`, `left`, `right`, `wait`.
* **What it tests:** Can the AI track *where it is* AND *where moving obstacles are* at the same time?

```mermaid
flowchart LR
    A["500 Total Tasks"] --> B["Blocksworld: 250 tasks"]
    A --> C["Grid Navigation: 250 tasks"]
    B --> D["50 tasks each for k = 2, 4, 6, 8, 10"]
    C --> E["50 tasks each for k = 2, 4, 6, 8, 10"]
```

---

## 3. How Every Test Run Works (Updated Design)

In our chat, we locked in a crucial rule: **all AI conditions run step-by-step (turn-by-turn)**, one move at a time.

Why? If `Direct` and `CoT` had to guess all 10 steps at once while `Verifier` got to go one step at a time, the comparison wouldn't be fair. Going step-by-step for every condition isolates the **exact effect of the rule-checker**.

At every step, the AI outputs a small JSON object:
```json
{
  "step": 3,
  "action": "unstack(B, A)",
  "state": {"on": {"A": "table", "B": "hand", "C": "table"}},
  "confidence": 0.8
}
```
This tells us **what move the AI wants to make**, **what it thinks the world looks like now**, and **how confident it feels**.

### What Happens in Each Condition

```mermaid
flowchart TD
    Start["AI proposes Step t: action + believed state"] --> Check{"Is a Verifier active?"}
    Check -- "No (Direct / CoT)" --> IllegalNo{"Is move legal?"}
    IllegalNo -- "Yes" --> UpdateTrue["Update true world state"]
    IllegalNo -- "No" --> Snowball["Mark task failed, keep true state frozen, continue to step t+1"]
    UpdateTrue --> Next["Move to step t+1"]
    Snowball --> Next

    Check -- "Yes (Binary / Explanatory)" --> IllegalYes{"Is move legal?"}
    IllegalYes -- "Yes" --> UpdateTrue
    IllegalYes -- "No" --> Retry{"Retries left?"}
    Retry -- "Yes" --> Feedback["Send feedback: 'Invalid move' OR 'Rule broken + true state'"]
    Feedback --> Start
    Retry -- "No" --> Fail["Stop / mark failed"]
```

> [!TIP]
> **Why continue after an illegal move in Direct / CoT?**
> When there is no verifier, letting the AI keep going until step $k$ lets us watch **errors snowball**. We can measure whether one early mistake causes the AI's mental state to drift completely off the rails on later steps.

### All 6 Conditions Side-by-Side

| Condition | How it works | Why we test it |
| :--- | :--- | :--- |
| **1. Direct** | Answers with JSON immediately (no thinking text). | Shows the bare-minimum floor. |
| **2. Zero-shot CoT** | Thinks step-by-step first, then outputs JSON. | Standard baseline without a verifier. |
| **3. Verifier (Binary)** | CoT + `"invalid move"` if a rule breaks (up to 3 retries). | **Main method:** minimal, realistic feedback. |
| **4. Verifier (Explanatory)** | CoT + *which rule broke* + *the true current state*. | **Upper-bound ablation:** tests if rich feedback helps or just hands over the answer. |
| **5. Best-of-N (Post-hoc)** | Samples $N$ full CoT runs at the **same total token budget** as the verifier, then checks at the end if any plan is valid. | Tests **checking at the end** vs. **checking at every step** at equal cost. |
| **6. Symbolic Solver (BFS)** | Pure Python breadth-first search (no AI). | 100% ceiling baseline. |

---

## 4. What We Measure (Metrics in Plain English)

1. **Exact State-Match Accuracy:** On what percentage of steps does the AI's believed `"state"` match the real ground-truth state 100%?
2. **Task Success:** Did the AI reach the goal with *every single move* legal?
3. **Failure Horizon ($H_{50}$):** The task length $k$ where task success drops below 50%.
4. **Calibration (ECE & Reliability Diagrams):**
   * **What is ECE?** Expected Calibration Error. If an AI says it is **80% confident** on 100 moves, it should be right about **80 times**. If it's only right 40 times, it is *overconfident* (high ECE).
   * We measure confidence two ways:
     1. **Verbalized confidence:** The number the AI writes in `"confidence": 0.8`.
     2. **Token log-probabilities:** How mathematically sure the AI's internal math actually was when typing the `"action"` tokens.
5. **Cost:** Total generated tokens and wall-clock time per task.

---

## 5. Models, Compute & Demo Plan (Updated)

### Models
* **`Qwen2.5-7B-Instruct`** (7B parameters)
* **`Llama-3.2-3B-Instruct`** (3B parameters)
* *Bonus question we can answer:* Does tiny **Llama-3B + Verifier** beat **Qwen-7B without a Verifier**, and at what token cost?

### Compute Plan (Free Kaggle GPU First)
* **Local PC (AMD RX 6600):** Used only for writing code, running unit tests, and testing with a fake/mock model (0 GPU needed).
* **Official Runs (Kaggle Free GPU):** Kaggle gives 30 hours/week of free NVIDIA T4/P100 GPUs.
* **Crash-Proof Saving:** Our runner saves results to `.jsonl` after **every single task**. If Kaggle disconnects, we just re-run and it resumes automatically from where it stopped.
* **Backup Plan:** If Kaggle is too slow or hits limits, we can pivot to renting a cloud GPU (RunPod/Lambda) for ~2–3 hours (under \$5 total).

### Interactive Demo (For Summer Programs & Professors)
Instead of a live GPU server that costs money or goes to sleep when someone opens it, we will build a **Gradio Replay & State-Visualizer Demo** powered by your saved `results/` logs:
* Visitors can pick a task, toggle **No Verifier / Binary Verifier / Explanatory Verifier**, and step through the timeline.
* It displays the **True World State** vs. the **AI's Believed State** side-by-side, highlighting the exact step where the AI hallucinated.

---

## 6. Project Workflow & Deliverables

```mermaid
flowchart LR
    P1["Phase 1: Worlds, Tests & 500 Tasks"] --> P2["Phase 2: Runner, Verifier & Kaggle Runs"]
    P2 --> P3["Phase 3: ECE, Failure Taxonomy & 3 Figures"]
    P3 --> P4["Phase 4: 2-Page Report, Demo & Prof Emails"]
```

### Final Deliverables
1. **Public GitHub Repo (`cognitive-state-bench`)** with clean `src/`, `data/`, `results/`, `tests/`, and one-command reproduction in the `README.md`.
2. **3 Publication-Ready Figures:**
   * Accuracy vs. Horizon $k$
   * Accuracy vs. Token Budget (Verifier vs. Best-of-N)
   * Reliability Diagram (Raw vs. Verifier-Adjusted Confidence)
3. **Hand-Labeled Failure Taxonomy:** 30 real failures categorized (e.g., *forgot precondition*, *phantom move*, *lost track of block*).
4. **2-Page PDF Report** + **Interactive Replay Demo**.
