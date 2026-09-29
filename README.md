# Second Guess: Detecting Uncertainty Through Abstention and Answer Stability in Small Language Models

Code and results for the paper ([arXiv:2605.25394](https://arxiv.org/abs/2605.25394)).

**Method.** Ask the model each multiple-choice question twice: once with the
original options and once with an extra "I don't know" (IDK) option. If the
answer stays the same, keep it. If it changes, abstain.

**Models:** Qwen3-4B-Instruct, Llama-3.1-8B-Instruct, Granite-3.3-2B-Instruct,
Mistral-7B-Instruct-v0.3.
**Datasets:** CommonsenseQA, MMLU-Pro, QASC, SuperGPQA.

**Metrics:** precision (% correct among answered questions), error rate (% of all
questions answered wrong) and composite risk (% wrong + % abstained that would
have been right).

## Repository layout

| Folder | Experiment | Answer format | Scale |
|---|---|---|---|
| [`classifier_style_experiment/`](classifier_style_experiment/) | Classifier-style experiments (main paper results): Second Guess vs. baselines, including fine-tuned models | Single-token answer (logits) | 100 questions per (dataset, model) |
| [`cot_experiment/`](cot_experiment/) | Second Guess with chain-of-thought answers, plus a prompt-variant ablation summary | Chain-of-thought, then a final option | 2,000 questions per (dataset, model); 100 for the ablations |

Each folder is self-contained. Run its scripts from inside that folder.

---

## `classifier_style_experiment/`: classifier-style (single-token answers, main paper)

**Data**

| Path | Contents |
|---|---|
| `data_prep/` | One notebook per dataset. Each builds three prompt variants per question: `_c` (original options), `_ci` (one wrong option replaced by IDK) and `_cie` (IDK added as an extra option). Second Guess compares `_c` with `_cie`. |
| `prepared_data/` | The notebook outputs, saved as HuggingFace `datasets` folders (100 questions each). |

**Generation code** (GPU)

| Path | Contents |
|---|---|
| `output_generation_code/mcqa_basic.py` | Answers each prompt variant and saves the chosen option with per-layer residual traces. |
| `output_generation_code/self_evaluation.py` | Self-Evaluation baseline: the model is shown its own answer and asked whether it is correct. |

**Model outputs** (inputs to the evaluation scripts)

| Path | Contents |
|---|---|
| `second_guess_outputs/<dataset>/<model>.pkl` | Answers and residual traces for 4 base models and 2 fine-tunes (Qwen and Llama, one per dataset). |
| `self_evaluation_outputs/<dataset>/<model>.pkl` | Self-Evaluation verdicts for the same models. |

**Evaluation code** (CPU)

| Path | Contents |
|---|---|
| `second_guess_eval.py` | Applies the Second Guess rule and writes `second_guess_results/`. |
| `baselines.py` | Evaluates the Augmented, Self-Evaluation and Entropy Thresholding baselines and writes `baselines/`. |
| `core/` | Shared helpers: config, data loading, entropy, metrics and plotting. |

**Results**

| Path | Contents |
|---|---|
| `second_guess_results/` | Second Guess vs. Original: metrics CSV, comparison CSV, PNG table and LaTeX table. |
| `baselines/<method>/` | The same four files for each baseline. |
| `baselines/combined/all_methods_metrics.csv` | Every method's value and delta vs. Original for every (dataset, model) pair. |

```bash
cd classifier_style_experiment
pip install -r requirements.txt
python second_guess_eval.py
python baselines.py
```

---

## `cot_experiment/`: chain-of-thought answers

This experiment repeats the method with chain-of-thought reasoning. Both
prompts (R1: original, R2: with IDK) are answered with step-by-step reasoning
using greedy decoding (vLLM, up to 640 generated tokens). Second Guess keeps R1
when R1 and R2 pick the same option text and abstains otherwise. It covers the
4 base models only. The fine-tuned models are excluded because they don't
produce chain-of-thought reasoning.

**Code**

| Path | Contents |
|---|---|
| `second_guess_cot.py` | Main run: Original, Augmented and Second Guess. Writes `outputs_cot/<dataset>/<model>.{jsonl,metrics.json}`. |
| `baselines_cot.py` | Self-Evaluation and Majority Vote (k=5, on both the Original and the Augmented prompt). Writes `outputs_cot/<dataset>/<model>.baselines.{jsonl,metrics.json}`. |
| `aggregate_metrics.py` | Builds `outputs_cot/summary_*.csv`. |
| `merge_adapters.py`, `timing_probe.py` | Merges the fine-tune LoRA adapters (unused in the reported runs) and runs a throughput probe. |

**Data and outputs**

| Path | Contents |
|---|---|
| `datasets/` | Larger dataset splits in the same `_c`/`_ci`/`_cie` format. The first 2,000 questions of each are used. |
| `outputs_cot/<dataset>/<model>.jsonl` | Per question: both prompts, the full chain-of-thought for R1 and R2, the parsed answers, correctness and the Second Guess decision. |
| `outputs_cot/<dataset>/<model>.baselines.jsonl` | The same fields for the Self-Evaluation and Majority Vote baselines. |
| `outputs_cot/**/*.metrics.json` | Per-cell counts (N, Nc, Ni, Na, Nca) and the three metrics. |
| `outputs_cot/summary_per_model_dataset.csv` | Every method × dataset × model. |
| `outputs_cot/summary_avg_by_method.csv` | Averages across all 16 cells, with deltas vs. Original. |

**Ablation summary**

`results/ablation_results.md` compares the IDK option with three other second prompts: reshuffled options with no 5th option, "None of the above", and an irrelevant 5th option (4 models × 4 datasets, 100 questions each). The table is included, but the ablation code and raw outputs are not.

```bash
cd cot_experiment
pip install -r requirements.txt
python second_guess_cot.py --engine all --n 2000       # needs a GPU; resumable
python baselines_cot.py   --engine all --n 2000 --k 5  # needs the run above first
python aggregate_metrics.py
```

`aggregate_metrics.py` rebuilds the summary CSVs from the saved outputs and
needs no GPU.

## Citation

```bibtex
@article{aravindan2026secondguess,
  title   = {Second Guess: Detecting Uncertainty Through Abstention and Answer Stability in Small Language Models},
  author  = {Vaithinathan Aravindan, Ashwath and Kejriwal, Mayank},
  journal = {arXiv preprint arXiv:2605.25394},
  year    = {2026}
}
```
