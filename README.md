# Second Guess: Lightweight Prompting Technique for LLM Abstention in MCQA

Code release for the *second-guess* method: when a model's MCQ answer changes
after appending an explicit "I don't know" option to the prompt, force the
prediction to IDK. This repo contains the second-guess evaluator and a set of
baselines (Augmented prompting, Self-Consistency, Entropy Thresholding) for
comparison across four MCQ datasets and several open-weight models.

## Components

### [second_guess_eval.py](second_guess_eval.py)

Runs the second-guess rule across every (dataset, model) pair:

- Pair each question's `Correct` and `CorrectIDKExtra` prompt variants by
  base question id.
- If the model's chosen option is unchanged between the two variants, keep the
  `Correct` answer; if it changed, force the prediction to IDK.
- Score the resolved predictions with the metrics in
  `core.threshold_analysis.DEFAULT_METRICS` (precision, error rate, accuracy,
  refusal rate, composite risk) and compare against the unmodified `Correct`
  baseline.

Outputs CSV metrics, an Original-vs-Resolved comparison CSV, a colored PNG
table, and a LaTeX summary under `answer_change_resolution_results/`.

### [baselines.py](baselines.py)

Evaluates the comparison baselines against the same `Correct` (Original)
baseline that `second_guess_eval.py` uses. Methods covered:

- **Augmented** — `CorrectIDKExtra` prompt variant scored directly on the
  paired set.
- **Self-Consistency (Original / Augmented)** — majority vote of N samples on
  the `Correct` / `CorrectIDKExtra` prompts respectively.
- **Entropy Thresholding (Original / Augmented)** — force IDK when the
  last-layer entropy is ≥ `mean + std` on the chosen variant.

For each method it writes the same artifact set per method (metrics CSV,
comparison CSV, PNG table, LaTeX) under `baselines/<method_slug>/`, plus a
combined CSV (`baselines/combined/all_methods_metrics.csv`) listing every
method's value and delta vs. Original for every (dataset, model) pair.

### [data_prep_files/](data_prep_files/)

Notebooks that build the `Correct` / `CorrectIDK` / `CorrectIDKExtra` prompt
variants from each source dataset and save them to `prepared_data/`. One
notebook per dataset:

- `data_prep_commonsenseqa.ipynb`
- `data_prep_mmlu.ipynb`
- `data_prep_qasc.ipynb`
- `data_prep_supergpqa.ipynb`

### [prepared_data/](prepared_data/)

HuggingFace `datasets` arrow folders produced by the notebooks above, one per
dataset:

- `commonsenseqa_modified_val_100/`
- `mmlu_pro_test_modified/`
- `qasc_modified_test_100/`
- `supergpqa_modified_train_100/`

These are the inputs consumed by the generation code in `generation_code/` to
produce the model outputs in `outputs/`.

### [outputs/](outputs/)

Per-dataset folders holding the per-model residual-trace pickles consumed by
`second_guess_eval.py` and `baselines.py`. Layout:

```
outputs/<dataset>/<model_file>.pkl
```

with `<dataset>` ∈ `{qasc, mmlu_pro, commonsenseqa, supergpqa}` and
`<model_file>` keyed by `core.config.RESIDUAL_TRACE_FILES` (Qwen3-4B,
Llama-3.1-8B, Granite-3.3-2B, Mistral-7B, plus per-dataset fine-tunes of Qwen
and Llama). Each pickle contains the model's answer, per-layer residual-stream
traces, and the metadata needed for entropy-based scoring.

## Running

```bash
pip install -r requirements.txt
python second_guess_eval.py
python baselines.py
```

Both scripts iterate over the (dataset, model) pairs defined in
[core/config.py](core/config.py) and skip any pair whose pickle is missing
from `outputs/`.
