# Single Agent vs. Agent Team for Code Generation

This project compares single-agent and planner/coder pipelines for Python code generation on MBPP. All models are small open-source code models (Qwen2.5-Coder and DeepSeek-Coder) running on a single NVIDIA T4 GPU.

## Motivation

Splitting code generation into a planning step and a coding step, handled by separate agents, is often expected to improve results. I wanted to test this under controlled conditions. Every setup uses the same tasks, decoding parameters and test harness, so the only thing that changes is the pipeline structure, and in setup D the planner model.

## Setups

| Setup | Pipeline | Models |
| --- | --- | --- |
| A | Direct generation | Qwen2.5-Coder-1.5B-Instruct |
| B | One agent writes a plan, then the code, in the same conversation | Qwen2.5-Coder-1.5B-Instruct |
| C | A planner agent writes a plan, a separate coder agent writes the code | 1.5B planner, 1.5B coder |
| D | Same as C with a larger planner | Qwen2.5-Coder-7B-Instruct (4-bit) planner, 1.5B coder |

## Evaluation

I used 20 tasks from the MBPP sanitized test split, selected with a fixed random seed before any results were seen. Each task was run with 3 seeds, which gives 60 runs per setup. Decoding is identical for every model call: temperature 0.2, top-p 0.95 and at most 512 new tokens. A run counts as passed if the generated function passes all three MBPP asserts. The asserts run in a separate process with a 10 second timeout, and only the first assert is shown to the model.

I report pass rate, standard deviation across seeds, tokens and generation time per task. Differences between setups come with paired bootstrap 95% confidence intervals (10,000 resamples over tasks). Every model call and every run is logged to JSONL, so each result can be traced back to its prompt, plan and code, and an interrupted run can resume.

## Results (Qwen2.5-Coder)

| Setup | Pass rate | Std across seeds | Tokens per task | Generation time per task |
| --- | --- | --- | --- | --- |
| A | 75.0% | 5.0 | 184 | 2.15 s |
| B | 73.3% | 5.77 | 622 | 6.70 s |
| C | 71.7% | 2.89 | 589 | 7.12 s |
| D | 85.0% | 0.0 | 576 | 11.49 s |

| Comparison | Difference (pp) | 95% CI |
| --- | --- | --- |
| C - A | -3.3 | [-10.0, +3.3] |
| C - B | -1.7 | [-5.0, 0.0] |
| B - A | -1.7 | [-6.7, +3.3] |
| D - C | +13.3 | [+1.7, +28.3] |
| D - A | +10.0 | [-1.7, +25.0] |

With the same 1.5B model in every role, neither planning (B) nor the planner/coder split (C) did better than direct generation (A), and both cost more than three times the tokens and time. Replacing only the planner with the 7B model (D) raised the pass rate by 13.3 points over C. This is the only comparison whose confidence interval excludes zero. D is also ahead of A, but that difference is not significant with 20 tasks.

Reading the failed runs showed that the coder generally implements the plan as written, including its errors. In C, the failures on the tasks that separate C from D came from wrong plans, for example a plan that returned profit instead of loss, and a digit-sum plan that negated twice. The 7B planner produced correct plans for these tasks. The one task D failed on every seed was caused by a 7B plan whose loop never terminated. Planners also did not always follow the instruction to avoid writing code: 34 of 180 plans contained code.

## Replication with DeepSeek-Coder

I repeated setups A, B and C with DeepSeek-Coder-1.3B-Instruct in every role, with everything else unchanged (`mbpp_deepseek.ipynb`).

| Setup | Pass rate | Comparison | Difference (pp) | 95% CI |
| --- | --- | --- | --- | --- |
| A | 60.0% | C - A | +5.0 | [-16.7, +26.7] |
| B | 63.3% | C - B | +1.7 | [-5.0, +10.0] |
| C | 65.0% | B - A | +3.3 | [-18.3, +26.7] |

The direction is reversed compared with Qwen, but again no difference is significant. Across both families, a planner built from the same small model gave no significant gain, while a stronger planner did. With 20 tasks, these results are indicative rather than conclusive.

## Run logs

All logs behind the results are in the `runs/` folder, one subfolder per main run.

| Folder | Folder name in the notebooks (Drive) | Content |
| --- | --- | --- |
| `runs/qwen_v2_main` | `main_v2` | Main Qwen run with the final prompts (v2), setups A to D, 20 tasks, 3 seeds. Source of the Qwen tables and plot above. |
| `runs/deepseek_v2_main` | `main_deepseek` | DeepSeek run with the same prompts, setups A to C, same tasks and seeds. |
| `runs/qwen_v1_first_run` | `main` | First Qwen run with the first prompt version (v1), kept because it shows the renamed-function failure. Not used for the results. |

Each folder contains:

- `results.jsonl` has one line per run: `run_id` (for example `C-77-seed1`), setup, task id, seed, whether it passed, the last line of the error, the extracted code, number of calls, total tokens, generation time and test time.
- `calls.jsonl` has one line per model call: the full prompt messages, the model's reply, input and output tokens, generation time and the decoding settings.
- `run_info*.json` records the GPU, library versions and settings of each session.
- `summary.png` is the plot from the analysis cell.

### Open the main run files

1. On GitHub, open `runs/qwen_v2_main/` and click `results.jsonl`. GitHub shows it as text, one run per line. Use the search box at the top of the file to find a run, for example `C-77-seed1`.
2. To see why that run passed or failed, open `calls.jsonl` in the same folder and search for the same `run_id`. The `role` field says whether the line is the planner or the coder, and `output` is what the model wrote.

### Open them in Jupyter

1. Download or clone the repository, so that the `runs` folder sits next to the notebooks.
2. Install the packages once with `pip install notebook pandas`, then start Jupyter in the repository folder with `jupyter notebook`.
3. Click New > Python 3 and run this in a cell. The last line prints the Qwen pass rates (A 75.0, B 73.3, C 71.7, D 85.0):

```python
import pandas as pd
pd.set_option("display.max_colwidth", 200)
results = pd.read_json("runs/qwen_v2_main/results.jsonl", lines=True)
calls = pd.read_json("runs/qwen_v2_main/calls.jsonl", lines=True)
results.groupby("setup")["passed"].mean() * 100
```

4. To read one run, for example the plan and code of `C-77-seed1`:

```python
for _, c in calls[calls["run_id"] == "C-77-seed1"].iterrows():
    print("---", c["role"], "---")
    print(c["output"])
```

To regenerate the tables and the plot, open `mbpp_agents.ipynb` in Colab and run the configuration, task loading and analysis cells (they only need pandas, not the model). The analysis cell reads `RUNS_DIR/main_v2`, so put the logs in a folder and rename `qwen_v2_main` to `main_v2` there, or change the folder name in the analysis cell. For `mbpp_deepseek.ipynb` the folder is `main_deepseek` (`deepseek_v2_main` here).

## How to run

1. Open `mbpp_agents.ipynb` (Qwen, setups A to D) or `mbpp_deepseek.ipynb` (DeepSeek, setups A to C) in Google Colab.
2. Select Runtime > Change runtime type > T4 GPU.
3. Run all cells from top to bottom. Results are written to Google Drive under `/content/drive/MyDrive/mbpp_runs`, and an interrupted run continues where it stopped.

| Cells | Content |
| --- | --- |
| 0 to 5 | Setup, configuration, task selection, test runner, prompts, model loading |
| 5b | 7B planner for setup D (Qwen notebook only) |
| 6 to 9b | Logging, run loop, pilot run, main experiment, setup D |
| 10 to 13 | Analysis, statistics, inspection of individual runs, diagnostics |

Built with Python, Hugging Face Transformers and Datasets, bitsandbytes, pandas and NumPy.
