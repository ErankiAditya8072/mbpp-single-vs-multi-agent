# Single Agent vs. Agent Team for Code Generation on MBPP

MSc project, RPTU Kaiserslautern-Landau (supervision: Prof. Kloft, Denys Senkin).

## Research question

Does splitting code generation between a planning agent and a coding agent improve functional correctness over a single agent, when all agents are small open models running on modest hardware?

## Setup

- **Benchmark:** MBPP (sanitized), test split. 20 tasks: five pilot tasks (309, 77, 460, 395, 168) plus 15 drawn with a fixed seed (`random.Random(42)`) before any result was seen.
- **Runs:** each task is run with 3 seeds (0, 1, 2), giving 60 task-runs per setup.
- **Model:** `Qwen/Qwen2.5-Coder-1.5B-Instruct` for every role, except the planner in setup D.
- **Decoding:** temperature 0.2, top-p 0.95, at most 512 new tokens per model call, identical across setups.
- **Evaluation:** a task-run passes if the generated code passes all three MBPP asserts, executed in a separate process with a 10 s timeout. Only the first assert is shown in the prompt.
- **Hardware:** Google Colab, NVIDIA T4.

| Setup | Description |
| --- | --- |
| **A** | Direct: one call, task to code. |
| **B** | Single agent, plan then code in the same conversation. |
| **C** | Agent team: a planner agent writes a plan, a separate coder agent writes the code from it. |
| **D** | As C, but the planner is `Qwen/Qwen2.5-Coder-7B-Instruct` (4-bit). The coder stays 1.5B. |

## Results

Pass rate over 60 task-runs per setup (20 tasks × 3 seeds); standard deviation across the three seeds.

| Setup | Pass rate | Std (seeds) | Tokens / task | Generation time / task |
| --- | --- | --- | --- | --- |
| A | 75.0 % | 5.0 | 184 | 2.15 s |
| B | 73.3 % | 5.77 | 622 | 6.70 s |
| C | 71.7 % | 2.89 | 589 | 7.12 s |
| D | 85.0 % | 0.0 | 576 | 11.49 s |

Paired differences in percentage points, with 95 % paired bootstrap confidence intervals (tasks resampled, 10,000 draws):

| Comparison | Difference | 95 % CI |
| --- | --- | --- |
| C − A | −3.3 | [−10.0, +3.3] |
| C − B | −1.7 | [−5.0, 0.0] |
| B − A | −1.7 | [−6.7, +3.3] |
| D − C | +13.3 | [+1.7, +28.3] |
| D − A | +10.0 | [−1.7, +25.0] |

**Summary.** With the same 1.5B model in every role, neither planning (B) nor a planner–coder team (C) outperformed direct generation (A); all intervals include zero. Replacing only the planner with a 7B model (D) raised the pass rate over C, and D − C is the only interval that excludes zero. D − A is positive but not significant at this sample size. These results come from 20 tasks and should be read as indicative, not conclusive.

An earlier run (prompt version v1) is kept as a documented failure mode: plans renamed the target function and planner calls hit the token limit. Prompt version v2, used for all results above, states the exact function name in every prompt and limits the plan to six steps without code.

## Reproducing the experiment

1. Open `mbpp_agents.ipynb` in Google Colab.
2. Select *Runtime → Change runtime type → T4 GPU*.
3. Run the cells from top to bottom. Cell 0 mounts Google Drive; results are written to `/content/drive/MyDrive/mbpp_runs`.

| Cells | Purpose |
| --- | --- |
| 0–5 | Install, configuration, MBPP task selection, test runner, prompts, model loading |
| 5b | Load the 7B planner (setup D only) |
| 6–8 | Logging, resumable run loop, pilot (5 tasks × 3 setups × 1 seed) |
| 9 | Main run: A, B, C × 20 tasks × 3 seeds |
| 9b | Setup D on the same tasks and seeds |
| 10–11 | Analysis: sanity checks, pass rates, variance, cost, paired bootstrap |
| 12–13 | Inspection of individual runs and diagnostics |

Runs are resumable: task-runs already present in `results.jsonl` are skipped, so an interrupted Colab session can continue where it stopped.

## Repository contents

- `mbpp_agents.ipynb`: the complete experiment and analysis.
