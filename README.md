# Single Agent vs. Agent Team for Code Generation

An empirical comparison of single-agent and multi-agent (planner → coder) LLM pipelines for Python code generation on the MBPP benchmark, using small open-source models on a single T4 GPU.

## Motivation

Multi-agent pipelines, where one model plans and another writes the code, are often assumed to outperform a single model. This project tests that assumption under controlled conditions: same tasks, same decoding settings, same test harness, with only the pipeline structure (and, in one setup, the planner model) changing.

## Approach

Four pipelines are evaluated:

| Setup | Pipeline | Models |
| --- | --- | --- |
| **A** | Direct generation: task → code | Qwen2.5-Coder-1.5B-Instruct |
| **B** | Single agent: plan, then code, in one conversation | Qwen2.5-Coder-1.5B-Instruct |
| **C** | Agent team: planner agent → separate coder agent | 1.5B planner, 1.5B coder |
| **D** | Agent team with a stronger planner | Qwen2.5-Coder-7B-Instruct (4-bit) planner, 1.5B coder |

**Evaluation design**

- **Benchmark:** MBPP (sanitized), 20 test tasks selected with a fixed random seed before any results were seen.
- **Repetitions:** 3 seeds per task, 60 task-runs per setup.
- **Decoding:** temperature 0.2, top-p 0.95, max. 512 new tokens per call, identical across setups.
- **Scoring:** a run passes only if the generated code passes all three MBPP asserts, executed in an isolated subprocess with a 10 s timeout.
- **Statistics:** pass rate, variance across seeds, token and time cost, and paired bootstrap 95 % confidence intervals (10,000 resamples over tasks).
- **Logging:** every model call and every task-run is logged to JSONL, which makes runs resumable and every result traceable to its prompt, plan and code.

## Results

| Setup | Pass rate | Std across seeds | Tokens / task | Generation time / task |
| --- | --- | --- | --- | --- |
| A: direct | 75.0 % | 5.0 | 184 | 2.15 s |
| B: plan + code | 73.3 % | 5.77 | 622 | 6.70 s |
| C: planner → coder | 71.7 % | 2.89 | 589 | 7.12 s |
| D: 7B planner → coder | **85.0 %** | 0.0 | 576 | 11.49 s |

| Comparison | Difference (pp) | 95 % CI |
| --- | --- | --- |
| C − A | −3.3 | [−10.0, +3.3] |
| C − B | −1.7 | [−5.0, 0.0] |
| B − A | −1.7 | [−6.7, +3.3] |
| D − C | **+13.3** | **[+1.7, +28.3]** |
| D − A | +10.0 | [−1.7, +25.0] |

## Key findings

1. **Adding agents alone does not help.** With the same 1.5B model in every role, planning (B) and a planner–coder team (C) did not beat direct generation (A), while costing over 3× the tokens and time.
2. **Plan quality decides the outcome.** Upgrading only the planner to 7B (D) improved on C by 13.3 points, the only difference whose confidence interval excludes zero.
3. **The coder follows the plan faithfully, including its mistakes.** Inspecting failed runs showed that C's errors came from flawed plans (e.g. an inverted profit/loss condition, a double-negated digit sum), which the coder implemented as written. D's 7B plans were correct on these tasks. The one task where D failed on every seed while C passed on one seed traced back to a 7B plan that produced an infinite loop.
4. **Planners often ignore the "no code" instruction.** 34 of 180 plans in setups B, C and D contained code.

With 20 tasks, these results are indicative rather than conclusive; D − A in particular is positive but not statistically significant.

## Tech stack

Python · Hugging Face Transformers · bitsandbytes (4-bit quantization) · Hugging Face Datasets · pandas · NumPy · Google Colab (NVIDIA T4)

## How to run

1. Open `mbpp_agents.ipynb` in Google Colab.
2. Select *Runtime → Change runtime type → T4 GPU*.
3. Run all cells from top to bottom. Results are written to Google Drive (`/content/drive/MyDrive/mbpp_runs`), and interrupted runs resume automatically.

| Notebook section | Purpose |
| --- | --- |
| Cells 0–5, 5b | Setup, configuration, task selection, test runner, prompts, model loading (5b: 7B planner) |
| Cells 6–9b | Logging, run loop, pilot, main experiment (A–C), setup D |
| Cells 10–13 | Analysis, statistics, run inspection and diagnostics |
