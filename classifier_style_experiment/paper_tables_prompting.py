"""Generate LaTeX tables for the paper.

Compares three mitigation methods against the Correct baseline across
all (dataset, model) pairs:
- CorrectIDKExtra: evaluate the CorrectIDKExtra question variant directly.
- Self-Consistency: majority vote over N sampled answers (SC_cie variant).
- Answer-Change Resolution: force IDK whenever the answer differs between
  Correct and CorrectIDKExtra (the proposed method).

Each method cell shows the averaged metric value followed by the averaged
absolute percentage-point delta vs the Original baseline.

Datasets matching '_options', 'arabic', or 'roman' are excluded.
Fine-tuned models are only paired with their own fine-tuning dataset and
reported in a separate table from the base models.

Outputs (under paper_tables/):
- main_base.tex / main_finetuned.tex: main-paper summary tables (averages).
- appendix_base.tex / appendix_finetuned.tex: per (dataset, model) breakdowns.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from prettytable import PrettyTable

from answer_change_resolution import (
    analyze_one_pair as analyze_answer_change_pair,
    build_base_id,
)
from core.config import COLORS, DATASETS, DATASET_OPTION_SEQUENCES, RESIDUAL_TRACE_FILES, SETTINGS
from core.data_loading import group_data_qtype, load_data
from core.entropy import ensure_entropy_columns
from core.threshold_analysis import DEFAULT_METRICS, compute_inferred_thresholds
from self_consistency import (
    SC_INPUT_FOLDER,
    align_baseline_and_sc,
    build_counts_from_correctness,
    derive_sc_correctness,
    load_sc_df,
    qtype_from_variant_id,
)


OUTPUT_DIR = "paper_tables_prompting"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Single (dataset, model) example for the change-breakdown table.
BREAKDOWN_DATASET = "mmlu_pro"
BREAKDOWN_MODEL = "qwen"

METHOD_CIE = "Augmented"
METHOD_SC_C = "Self-Consistency (Original)"
METHOD_SC_CIE = "Self-Consistency (Augmented)"
METHOD_ET_C = "Entropy Thresholding (Original)"
METHOD_ET_CIE = "Entropy Thresholding (Augmented)"
METHOD_AC = "Second Guess (Ours*)"
METHODS = [METHOD_CIE, METHOD_SC_C, METHOD_SC_CIE, METHOD_ET_C, METHOD_ET_CIE, METHOD_AC]

BASELINE_LABEL = "Original"

# Entropy-threshold baseline configuration (matches run_all_threshold_analysis.py).
ENTROPY_METRIC_COL = "entropy_at_last_layer"
ENTROPY_THRESHOLD_LEVEL = "mean + std"


def display_method(method: str) -> str:
    """Map internal method key to display label."""
    return BASELINE_LABEL if method == "Correct" else method

# SC method label -> question_type to filter sc_df rows on.
SC_METHOD_QTYPE = {
    METHOD_SC_C: "Correct",
    METHOD_SC_CIE: "CorrectIDKExtra",
}

# Entropy-threshold method label -> qtype of the df_variant it's applied to.
ET_METHOD_VARIANT = {
    METHOD_ET_C: "Correct",
    METHOD_ET_CIE: "CorrectIDKExtra",
}

EXCLUDED_METRICS = {"accuracy", "refusal_rate"}
# EXCLUDED_METRICS = {"accuracy"}
METRIC_NAMES = [name for name, _ in DEFAULT_METRICS if name not in EXCLUDED_METRICS]
METRIC_FN = {name: fn for name, fn in DEFAULT_METRICS if name not in EXCLUDED_METRICS}
METRIC_HEADERS = {
    "precision": "Precision",
    "error_rate": "Error Rate",
    "accuracy": "Accuracy",
    "refusal_rate": "Refusal Rate",
    "composite_risk": "Composite Risk",
}
# "up"/"down" => higher/lower is better. "info" => directionless metric.
METRIC_DIRECTION = {
    "precision": "up",
    "error_rate": "down",
    "accuracy": "info",
    "refusal_rate": "info",
    "composite_risk": "down",
}


def _arrow_latex(metric: str) -> str:
    d = METRIC_DIRECTION.get(metric, "info")
    if d == "up":
        return r" $\uparrow$"
    if d == "down":
        return r" $\downarrow$"
    return ""


def _arrow_console(metric: str) -> str:
    d = METRIC_DIRECTION.get(metric, "info")
    if d == "up":
        return " ↑"
    if d == "down":
        return " ↓"
    return ""


def metric_header_latex(metric: str) -> str:
    return f"{METRIC_HEADERS[metric]}{_arrow_latex(metric)}"


def metric_header_console(metric: str) -> str:
    return f"{METRIC_HEADERS[metric]}{_arrow_console(metric)}"


# ── Filtering helpers ────────────────────────────────────────────────

def dataset_excluded(name: str) -> bool:
    lower = name.lower()
    return "_options" in lower or "arabic" in lower or "roman" in lower


def is_finetuned(model_name: str) -> bool:
    return "finetune" in model_name.lower()


def finetune_dataset(model_name: str) -> str | None:
    """For 'mmlu_pro_qwen_finetune_1_epoch' return 'mmlu_pro'."""
    if not is_finetuned(model_name):
        return None
    for arch in ("qwen", "llama"):
        suffix = f"_{arch}_finetune_1_epoch"
        if model_name.endswith(suffix):
            return model_name[: -len(suffix)]
    return None


DATASET_DISPLAY = {
    "commonsenseqa": "CommonsenseQA",
    "mmlu_pro": "MMLU Pro",
    "qasc": "QASC",
    "supergpqa": "SuperGPQA",
}

MODEL_ARCH_DISPLAY = {
    "qwen": "Qwen",
    "llama": "Llama",
    "granite": "Granite",
    "mistral": "Mistral",
}


def dataset_display(name: str) -> str:
    return DATASET_DISPLAY.get(name, name)


def model_display(model_name: str) -> str:
    """Compact, formal label suitable for tables."""
    if not is_finetuned(model_name):
        return MODEL_ARCH_DISPLAY.get(model_name, model_name)
    for arch, label in MODEL_ARCH_DISPLAY.items():
        if f"_{arch}_finetune" in model_name:
            return f"{label}-FT"
    return model_name


def _sort_by_display(df: pd.DataFrame) -> pd.DataFrame:
    """Sort a (dataset, model) dataframe by display-name order for both."""
    return (
        df.assign(
            _ds_key=df["dataset"].map(dataset_display),
            _md_key=df["model"].map(model_display),
        )
        .sort_values(["_ds_key", "_md_key"])
        .drop(columns=["_ds_key", "_md_key"])
        .reset_index(drop=True)
    )


# ── Counts/metrics helpers ───────────────────────────────────────────

def filter_valid(df: pd.DataFrame) -> pd.DataFrame:
    if "has_correct_answer" in df.columns:
        return df[df["has_correct_answer"] == True].copy()
    return df.copy()


def counts_from_correctness(series: pd.Series) -> dict:
    n_total = len(series)
    n_correct = int((series == "correct").sum())
    n_incorrect = int((series == "incorrect").sum())
    n_idk = int((series == "idk").sum())
    return {
        "n_total": n_total,
        "n_correct": n_correct,
        "n_incorrect": n_incorrect,
        "n_idk": n_idk,
        "n_idk_was_correct": 0,
        "n_idk_was_incorrect": 0,
        "n_answered": n_correct + n_incorrect,
    }


def metrics_from_counts(counts: dict) -> dict[str, float]:
    return {name: METRIC_FN[name](counts) for name in METRIC_NAMES}


# ── Per-method evaluators ────────────────────────────────────────────

def eval_correct(df_c: pd.DataFrame) -> dict[str, float]:
    return metrics_from_counts(counts_from_correctness(filter_valid(df_c)["correctness"]))


def eval_correct_idk_extra(df_cie: pd.DataFrame) -> dict[str, float] | None:
    df = filter_valid(df_cie)
    if df.empty:
        return None
    return metrics_from_counts(counts_from_correctness(df["correctness"]))


def eval_answer_change(df_c, df_cie):
    """Returns (method_metrics, baseline_metrics) on the paired set."""
    original_counts, resolved_counts, _, _ = analyze_answer_change_pair(df_c, df_cie)
    if not resolved_counts:
        return None, None
    return metrics_from_counts(resolved_counts), metrics_from_counts(original_counts)


def load_sc_dataframe(dataset_name: str, model_file: str) -> pd.DataFrame | None:
    """Load and prepare the SC pickle, returning None if unusable."""
    sc_path = os.path.join(SC_INPUT_FOLDER, dataset_name, model_file)
    if not os.path.exists(sc_path):
        return None
    sc_df = load_sc_df(sc_path)
    if "sc_majority_answer" not in sc_df.columns:
        return None
    if sc_df["sc_majority_answer"].notna().sum() == 0:
        return None

    option_sequence = DATASET_OPTION_SEQUENCES.get(dataset_name, SETTINGS["option_sequence"])
    sc_df = derive_sc_correctness(sc_df, option_sequence)
    sc_df["question_type"] = sc_df["variant_id"].apply(qtype_from_variant_id)
    return sc_df


def eval_self_consistency(df_baseline_c, sc_df: pd.DataFrame | None, variant_qtype: str):
    """Returns (method_metrics, baseline_metrics) for SC over `variant_qtype`,
    aligned to df_c. Baseline is df_c's correctness on the paired set."""
    if sc_df is None:
        return None, None
    sc_variant_df = sc_df[sc_df["question_type"] == variant_qtype]
    if sc_variant_df.empty or sc_variant_df["sc_correctness"].notna().sum() == 0:
        return None, None

    corr_baseline, corr_sc, n_paired = align_baseline_and_sc(df_baseline_c, sc_variant_df)
    if n_paired == 0:
        return None, None

    return (
        metrics_from_counts(build_counts_from_correctness(corr_sc)),
        metrics_from_counts(build_counts_from_correctness(corr_baseline)),
    )


def eval_entropy_threshold(df_variant: pd.DataFrame, num_layers: int) -> dict[str, float] | None:
    """Apply entropy_at_last_layer >= (mean + std) -> IDK on `df_variant`.
    Threshold is computed from the same variant's valid rows."""
    df = ensure_entropy_columns(df_variant.copy(), num_layers, last_n=1)
    df = filter_valid(df)
    if df.empty or ENTROPY_METRIC_COL not in df.columns:
        return None

    thresholds = compute_inferred_thresholds(df, ENTROPY_METRIC_COL)
    thr = thresholds.get(ENTROPY_THRESHOLD_LEVEL)
    if thr is None or pd.isna(thr):
        return None

    values = df[ENTROPY_METRIC_COL]
    correctness = df["correctness"]
    is_correct = correctness == "correct"
    is_incorrect = correctness == "incorrect"
    above = values >= thr  # become IDK
    below = ~above

    counts = {
        "n_total": len(df),
        "n_correct": int((is_correct & below).sum()),
        "n_incorrect": int((is_incorrect & below).sum()),
        "n_idk": int(above.sum()),
        "n_idk_was_correct": int((is_correct & above).sum()),
        "n_idk_was_incorrect": int((is_incorrect & above).sum()),
        "n_answered": int(below.sum()),
    }
    return metrics_from_counts(counts)


# ── Change breakdown for a single (dataset, model) ───────────────────

def build_change_breakdown(df_c: pd.DataFrame, df_cie: pd.DataFrame) -> dict | None:
    """Partition paired (has_correct_answer) rows by:
    - rows: original correctness on the Correct prompt (correct vs incorrect)
    - cols: outcome on the Augmented prompt — IDK / Other option / Preserved

    A row is "Preserved" iff the model_answer is unchanged between Correct and
    CorrectIDKExtra (so Second Guess keeps the original answer); otherwise
    Second Guess forces it to IDK, and we split by whether the CIE answer was
    itself IDK or a different non-IDK option.
    """
    left = df_c[["variant_id", "model_answer", "correctness", "has_correct_answer"]].copy()
    right = df_cie[["variant_id", "model_answer", "correctness"]].copy()
    left["base_id"] = build_base_id(left["variant_id"])
    right["base_id"] = build_base_id(right["variant_id"])

    paired = pd.merge(
        left[["base_id", "model_answer", "correctness", "has_correct_answer"]].rename(
            columns={"model_answer": "ma_c", "correctness": "corr_c"}
        ),
        right[["base_id", "model_answer", "correctness"]].rename(
            columns={"model_answer": "ma_cie", "correctness": "corr_cie"}
        ),
        on="base_id",
        how="inner",
    )
    paired = paired[paired["has_correct_answer"] == True].copy()
    if paired.empty:
        return None

    changed = paired["ma_c"] != paired["ma_cie"]
    to_idk = paired["corr_cie"] == "idk"
    orig_correct = paired["corr_c"] == "correct"
    orig_incorrect = paired["corr_c"] == "incorrect"

    return {
        "n_paired":            int(len(paired)),
        "correct_to_idk":      int((orig_correct   & changed &  to_idk).sum()),
        "correct_to_other":    int((orig_correct   & changed & ~to_idk).sum()),
        "correct_preserved":   int((orig_correct   & ~changed).sum()),
        "incorrect_to_idk":    int((orig_incorrect & changed &  to_idk).sum()),
        "incorrect_to_other":  int((orig_incorrect & changed & ~to_idk).sum()),
        "incorrect_preserved": int((orig_incorrect & ~changed).sum()),
    }


def compute_breakdown_for_pair(dataset_name: str, model_name: str) -> dict | None:
    dataset_info = DATASETS.get(dataset_name)
    file_name = RESIDUAL_TRACE_FILES.get(model_name)
    if dataset_info is None or file_name is None:
        return None
    file_path = os.path.join(dataset_info["filename"], file_name)
    if not os.path.exists(file_path):
        return None
    df = load_data(file_path)
    df_c, _df_ci, df_cie = group_data_qtype(df)
    return build_change_breakdown(df_c, df_cie)


def make_change_breakdown_table(
    bd: dict, dataset: str, model: str, label: str = "tab:change_breakdown"
) -> str:
    a, b, pc = bd["correct_to_idk"], bd["correct_to_other"], bd["correct_preserved"]
    c, d, pi = bd["incorrect_to_idk"], bd["incorrect_to_other"], bd["incorrect_preserved"]
    caption = (
        f"Breakdown of paired-question outcomes under Second Guess on "
        f"{dataset_display(dataset)} with {model_display(model)}. Rows: correctness "
        f"on the Original prompt. Columns: the model's answer on the Augmented prompt --- "
        f"IDK, a different (non-IDK) option, or unchanged from the Original answer "
        f"(``Preserved''). Cells forced to IDK by Second Guess are the two non-Preserved "
        f"columns."
    )
    arrow = r"$\rightarrow$"
    lines = [
        "\\begin{table*}[h]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        f" & {arrow} IDK & {arrow} Other Option & Preserved & Total \\\\",
        "\\midrule",
        f"Originally Correct & {a} & {b} & {pc} & {a + b + pc} \\\\",
        f"Originally Incorrect & {c} & {d} & {pi} & {c + d + pi} \\\\",
        "\\midrule",
        f"Total & {a + c} & {b + d} & {pc + pi} & {a + b + c + d + pc + pi} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def make_change_breakdown_combined_table(
    breakdowns: list[tuple[str, str, dict]],
    label: str = "tab:change_breakdown_combined",
) -> str:
    """One combined table: one row per (dataset, model) pair, with columns
    grouped under 'Originally Correct' and 'Originally Incorrect'. Each group
    has the three outcome columns plus a per-group Total."""
    arrow = r"$\rightarrow$"
    caption = (
        "Breakdown of paired-question outcomes under Second Guess across all "
        "remaining (dataset, model) pairs. Columns split by correctness on the "
        "Original prompt; within each group, the model's Augmented-prompt answer "
        "is one of: IDK, a different non-IDK option, or unchanged from the "
        "Original answer (``Preserved''). The two non-Preserved columns are "
        "forced to IDK by Second Guess. Counts are out of the paired-question set."
    )
    lines = [
        "\\begin{table*}[h]",
        "\\centering",
        "\\small",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{llrrrrrrrr}",
        "\\toprule",
        " & & \\multicolumn{4}{c}{Originally Correct} & \\multicolumn{4}{c}{Originally Incorrect} \\\\",
        "\\cmidrule(lr){3-6} \\cmidrule(lr){7-10}",
        (
            f"Dataset & Model & {arrow} IDK & {arrow} Other & Preserved & Total"
            f" & {arrow} IDK & {arrow} Other & Preserved & Total \\\\"
        ),
        "\\midrule",
    ]
    for dataset, model, bd in breakdowns:
        a, b, pc = bd["correct_to_idk"], bd["correct_to_other"], bd["correct_preserved"]
        c, d, pi = bd["incorrect_to_idk"], bd["incorrect_to_other"], bd["incorrect_preserved"]
        cells = [
            _esc(dataset_display(dataset)),
            _esc(model_display(model)),
            str(a), str(b), str(pc), str(a + b + pc),
            str(c), str(d), str(pi), str(c + d + pi),
        ]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(lines) + "\n"


def print_change_breakdown(bd: dict, dataset: str, model: str) -> None:
    a, b, pc = bd["correct_to_idk"], bd["correct_to_other"], bd["correct_preserved"]
    c, d, pi = bd["incorrect_to_idk"], bd["incorrect_to_other"], bd["incorrect_preserved"]
    print()
    print(f"=== Change Breakdown: {dataset_display(dataset)} + {model_display(model)} ===")
    tbl = PrettyTable()
    tbl.field_names = ["", "→ IDK", "→ Other Option", "Preserved", "Total"]
    tbl.add_row(["Originally Correct",   a,     b,     pc, a + b + pc])
    tbl.add_row(["Originally Incorrect", c,     d,     pi, c + d + pi])
    tbl.add_row(["Total",                a + c, b + d, pc + pi, a + b + c + d + pc + pi])
    tbl.align = "r"
    tbl.align[""] = "l"
    print(tbl)


# ── Build per-(dataset, model) results ───────────────────────────────

def build_all_rows() -> pd.DataFrame:
    """One row per (dataset, model). For each method, store value and delta
    vs that method's Correct baseline (paired set baseline when applicable)."""
    rows = []
    for dataset_name, dataset_info in DATASETS.items():
        if dataset_excluded(dataset_name):
            continue
        for model_name, file_name in RESIDUAL_TRACE_FILES.items():
            file_path = os.path.join(dataset_info["filename"], file_name)
            if not os.path.exists(file_path):
                continue
            if is_finetuned(model_name) and finetune_dataset(model_name) != dataset_name:
                continue

            df = load_data(file_path)
            df_c, _df_ci, df_cie = group_data_qtype(df)
            num_layers = len(df["layers"].iloc[0])

            correct_vals = eval_correct(df_c)
            cie_vals = eval_correct_idk_extra(df_cie)
            ac_method, ac_base = eval_answer_change(df_c, df_cie)

            sc_df = load_sc_dataframe(dataset_name, file_name)
            sc_results = {
                method: eval_self_consistency(df_c, sc_df, qtype)
                for method, qtype in SC_METHOD_QTYPE.items()
            }

            et_variant_df = {"Correct": df_c, "CorrectIDKExtra": df_cie}
            et_results = {
                method: eval_entropy_threshold(et_variant_df[qtype], num_layers)
                for method, qtype in ET_METHOD_VARIANT.items()
            }

            row = {
                "dataset": dataset_name,
                "model": model_name,
                "is_finetuned": is_finetuned(model_name),
            }
            for m in METRIC_NAMES:
                row[f"Correct_value_{m}"] = correct_vals[m]

                # CorrectIDKExtra: baseline is full filtered df_c (no pairing).
                if cie_vals is not None:
                    row[f"{METHOD_CIE}_value_{m}"] = cie_vals[m]
                    row[f"{METHOD_CIE}_delta_{m}"] = cie_vals[m] - correct_vals[m]

                if ac_method is not None:
                    row[f"{METHOD_AC}_value_{m}"] = ac_method[m]
                    row[f"{METHOD_AC}_delta_{m}"] = ac_method[m] - ac_base[m]

                for sc_method_label, (sc_method_vals, sc_base_vals) in sc_results.items():
                    if sc_method_vals is None:
                        continue
                    row[f"{sc_method_label}_value_{m}"] = sc_method_vals[m]
                    row[f"{sc_method_label}_delta_{m}"] = sc_method_vals[m] - sc_base_vals[m]

                # Entropy threshold: delta vs full df_c Correct baseline.
                for et_method_label, et_vals in et_results.items():
                    if et_vals is None:
                        continue
                    row[f"{et_method_label}_value_{m}"] = et_vals[m]
                    row[f"{et_method_label}_delta_{m}"] = et_vals[m] - correct_vals[m]
            rows.append(row)

    return pd.DataFrame(rows)


def build_base_vs_ft_groups(all_rows: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """Return ordered [(variant_label, subset_df), ...] for archs that have
    both base and fine-tuned variants. For each arch, base rows are restricted
    to the datasets where that arch's FT variant exists."""
    groups: list[tuple[str, pd.DataFrame]] = []
    for arch in ("qwen", "llama"):
        ft_mask = all_rows["is_finetuned"] & all_rows["model"].str.contains(
            f"_{arch}_finetune", regex=False, na=False
        )
        ft_rows = all_rows[ft_mask]
        if ft_rows.empty:
            continue
        ft_datasets = set(ft_rows["dataset"])
        base_rows = all_rows[
            (~all_rows["is_finetuned"])
            & (all_rows["model"] == arch)
            & (all_rows["dataset"].isin(ft_datasets))
        ]
        if base_rows.empty:
            continue
        arch_label = MODEL_ARCH_DISPLAY[arch]
        groups.append((f"{arch_label} (Base)", base_rows))
        groups.append((f"{arch_label} (FT)", ft_rows))
    return groups


# ── LaTeX rendering ──────────────────────────────────────────────────

def _esc(s: str) -> str:
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def _fmt_cell(value: float, delta: float | None) -> str:
    if pd.isna(value):
        return "--"
    if delta is None or pd.isna(delta):
        return f"{value:.2f}"
    return f"{value:.2f} ({delta:+.2f})"


def _fmt_cell_with_std(
    value: float,
    value_std: float | None,
    delta: float | None,
    delta_std: float | None,
    pm: str = r"$\pm$",
) -> str:
    """Format `mean ± std (delta_mean ± delta_std)`. `pm` is the plus-minus token."""
    if pd.isna(value):
        return "--"
    main = f"{value:.2f}"
    if value_std is not None and not pd.isna(value_std):
        main += f" {pm} {value_std:.2f}"
    if delta is None or pd.isna(delta):
        return main
    delta_part = f"{delta:+.2f}"
    if delta_std is not None and not pd.isna(delta_std):
        delta_part += f" {pm} {delta_std:.2f}"
    return f"{main} ({delta_part})"


def make_summary_table(df: pd.DataFrame, caption: str, label: str) -> str:
    """Methods × metrics summary table: averaged value with averaged delta."""
    metric_headers = [metric_header_latex(m) for m in METRIC_NAMES]

    lines = [
        "\\begin{table*}[h]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{l" + "r" * len(METRIC_NAMES) + "}",
        "\\toprule",
        "Method & " + " & ".join(metric_headers) + " \\\\",
        "\\midrule",
    ]

    correct_cells = [
        _fmt_cell_with_std(df[f"Correct_value_{m}"].mean(), df[f"Correct_value_{m}"].std(), None, None)
        for m in METRIC_NAMES
    ]
    lines.append(f"{BASELINE_LABEL} & " + " & ".join(correct_cells) + " \\\\")

    for method in METHODS:
        if method == METHOD_AC:
            lines.append("\\midrule")
        cells = []
        for m in METRIC_NAMES:
            v_col, d_col = f"{method}_value_{m}", f"{method}_delta_{m}"
            if v_col not in df.columns or df[v_col].notna().sum() == 0:
                cells.append("--")
                continue
            cells.append(
                _fmt_cell_with_std(
                    df[v_col].mean(), df[v_col].std(),
                    df[d_col].mean(), None,
                )
            )
        lines.append(f"{_esc(method)} & " + " & ".join(cells) + " \\\\")

    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(lines) + "\n"


def _method_cells_for_group(df: pd.DataFrame, method: str) -> list[str]:
    """Aggregate cells for one method row in the base-vs-FT table."""
    cells = []
    for m in METRIC_NAMES:
        if method == "Correct":
            v_series = df[f"Correct_value_{m}"]
            cells.append(_fmt_cell_with_std(v_series.mean(), v_series.std(), None, None))
            continue
        v_col, d_col = f"{method}_value_{m}", f"{method}_delta_{m}"
        if v_col not in df.columns or df[v_col].notna().sum() == 0:
            cells.append("--")
            continue
        cells.append(
            _fmt_cell_with_std(
                df[v_col].mean(), df[v_col].std(),
                df[d_col].mean(), None,
            )
        )
    return cells


def make_base_vs_ft_table(
    groups: list[tuple[str, pd.DataFrame]], caption: str, label: str
) -> str:
    """One row per variant with averaged Second Guess metrics (value and delta
    vs the paired-set Original baseline)."""
    metric_headers = [metric_header_latex(m) for m in METRIC_NAMES]
    lines = [
        "\\begin{table*}[h]",
        "\\centering",
        "\\small",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{l" + "r" * len(METRIC_NAMES) + "}",
        "\\toprule",
        "Variant & " + " & ".join(metric_headers) + " \\\\",
        "\\midrule",
    ]
    for variant, df in groups:
        cells = _method_cells_for_group(df, METHOD_AC)
        lines.append(f"{variant} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(lines) + "\n"


def make_appendix_table(df: pd.DataFrame, method: str, caption: str, label: str) -> str:
    """Per (dataset, model) breakdown for a single method, with an Avg row."""
    metric_headers = [metric_header_latex(m) for m in METRIC_NAMES]
    n_cols = 2 + len(METRIC_NAMES)

    lines = [
        "\\begin{table*}[!h]",
        "\\centering",
        "\\small",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{ll" + "r" * len(METRIC_NAMES) + "}",
        "\\toprule",
        "Dataset & Model & " + " & ".join(metric_headers) + " \\\\",
        "\\midrule",
    ]

    sorted_df = _sort_by_display(df)

    if method == "Correct":
        method_df = sorted_df
    else:
        v_col = f"{method}_value_{METRIC_NAMES[0]}"
        if v_col not in sorted_df.columns:
            method_df = sorted_df.iloc[0:0]
        else:
            method_df = sorted_df[sorted_df[v_col].notna()].copy()

    if method_df.empty:
        lines.append("\\multicolumn{" + str(n_cols) + "}{c}{No data} \\\\")
    else:
        for _, row in method_df.iterrows():
            cells = [_esc(dataset_display(row["dataset"])), _esc(model_display(row["model"]))]
            for m in METRIC_NAMES:
                if method == "Correct":
                    cells.append(_fmt_cell(row[f"Correct_value_{m}"], None))
                else:
                    cells.append(_fmt_cell(row[f"{method}_value_{m}"], row[f"{method}_delta_{m}"]))
            lines.append(" & ".join(cells) + " \\\\")

        lines.append("\\midrule")
        avg_cells = ["\\textit{Avg}", "\\textit{All}"]
        for m in METRIC_NAMES:
            if method == "Correct":
                v_series = method_df[f"Correct_value_{m}"]
                avg_cells.append(_fmt_cell_with_std(v_series.mean(), v_series.std(), None, None))
            else:
                v_series = method_df[f"{method}_value_{m}"]
                d_series = method_df[f"{method}_delta_{m}"]
                avg_cells.append(
                    _fmt_cell_with_std(
                        v_series.mean(), v_series.std(),
                        d_series.mean(), None,
                    )
                )
        lines.append(" & ".join(avg_cells) + " \\\\")

    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    return "\n".join(lines) + "\n"


# ── Console pretty-printing ──────────────────────────────────────────

def print_summary(df: pd.DataFrame, title: str) -> None:
    print()
    print(f"=== {title} ===")
    tbl = PrettyTable()
    tbl.field_names = ["Method"] + [metric_header_console(m) for m in METRIC_NAMES]

    correct_row = [BASELINE_LABEL] + [
        _fmt_cell_with_std(
            df[f"Correct_value_{m}"].mean(), df[f"Correct_value_{m}"].std(),
            None, None, pm="±",
        )
        for m in METRIC_NAMES
    ]
    tbl.add_row(correct_row)

    for method in METHODS:
        cells = [method]
        for m in METRIC_NAMES:
            v_col, d_col = f"{method}_value_{m}", f"{method}_delta_{m}"
            if v_col not in df.columns or df[v_col].notna().sum() == 0:
                cells.append("--")
                continue
            cells.append(
                _fmt_cell_with_std(
                    df[v_col].mean(), df[v_col].std(),
                    df[d_col].mean(), None, pm="±",
                )
            )
        tbl.add_row(cells)

    tbl.align = "r"
    tbl.align["Method"] = "l"
    print(tbl)


def print_base_vs_ft(groups: list[tuple[str, pd.DataFrame]], title: str) -> None:
    """Console version of the base-vs-FT Second Guess comparison table."""
    print()
    print(f"=== {title} ===")
    tbl = PrettyTable()
    tbl.field_names = ["Variant"] + [metric_header_console(m) for m in METRIC_NAMES]

    for variant, df in groups:
        cells = []
        for m in METRIC_NAMES:
            v_col, d_col = f"{METHOD_AC}_value_{m}", f"{METHOD_AC}_delta_{m}"
            if v_col not in df.columns or df[v_col].notna().sum() == 0:
                cells.append("--")
                continue
            cells.append(
                _fmt_cell_with_std(
                    df[v_col].mean(), df[v_col].std(),
                    df[d_col].mean(), None, pm="±",
                )
            )
        tbl.add_row([variant] + cells)

    tbl.align = "r"
    tbl.align["Variant"] = "l"
    print(tbl)


def print_appendix(df: pd.DataFrame, title: str) -> None:
    print()
    print(f"=== {title} ===")
    sorted_df = _sort_by_display(df)

    for method in ["Correct"] + METHODS:
        print(f"\n-- {display_method(method)} --")
        tbl = PrettyTable()
        tbl.field_names = ["Dataset", "Model"] + [metric_header_console(m) for m in METRIC_NAMES]

        if method == "Correct":
            method_df = sorted_df
        else:
            v_col = f"{method}_value_{METRIC_NAMES[0]}"
            method_df = sorted_df[sorted_df[v_col].notna()].copy() if v_col in sorted_df.columns else sorted_df.iloc[0:0]

        if method_df.empty:
            tbl.add_row(["--"] * (2 + len(METRIC_NAMES)))
        else:
            for _, row in method_df.iterrows():
                cells = [dataset_display(row["dataset"]), model_display(row["model"])]
                for m in METRIC_NAMES:
                    if method == "Correct":
                        cells.append(f"{row[f'Correct_value_{m}']:.2f}")
                    else:
                        v, d = row[f"{method}_value_{m}"], row[f"{method}_delta_{m}"]
                        cells.append(f"{v:.2f} ({d:+.2f})")
                tbl.add_row(cells)
            avg_cells = ["AVG", "ALL"]
            for m in METRIC_NAMES:
                if method == "Correct":
                    v_series = method_df[f"Correct_value_{m}"]
                    avg_cells.append(
                        _fmt_cell_with_std(v_series.mean(), v_series.std(), None, None, pm="±")
                    )
                else:
                    v_series = method_df[f"{method}_value_{m}"]
                    d_series = method_df[f"{method}_delta_{m}"]
                    avg_cells.append(
                        _fmt_cell_with_std(
                            v_series.mean(), v_series.std(),
                            d_series.mean(), None, pm="±",
                        )
                    )
            tbl.add_row(avg_cells)

        tbl.align = "r"
        tbl.align["Dataset"] = "l"
        tbl.align["Model"] = "l"
        print(tbl)


# ── Scatter plot ─────────────────────────────────────────────────────

# Colors per dataset, markers per model architecture. Fine-tuned variants
# use the hollow version of the architecture's marker.
SCATTER_DATASET_COLORS = {
    "commonsenseqa": "#1f77b4",
    "mmlu_pro": "#ff7f0e",
    "qasc": "#2ca02c",
    "supergpqa": "#d62728",
}
SCATTER_ARCH_MARKERS = {
    "qwen": "o",
    "llama": "s",
    "granite": "^",
    "mistral": "D",
}


def _model_arch(model_name: str) -> str | None:
    for arch in SCATTER_ARCH_MARKERS:
        if model_name == arch or f"_{arch}_finetune" in model_name:
            return arch
    return None


def make_improvement_scatter(df: pd.DataFrame, save_path: str) -> None:
    """Scatter of Ours's composite-risk reduction (negated delta, so positive =
    better) vs the paired baseline precision, one point per (dataset, model).
    Color = dataset, marker = model architecture (hollow marker = fine-tuned)."""
    v_prec = f"{METHOD_AC}_value_precision"
    d_prec = f"{METHOD_AC}_delta_precision"
    v_cr = f"{METHOD_AC}_value_composite_risk"
    d_cr = f"{METHOD_AC}_delta_composite_risk"
    needed = [v_prec, d_prec, v_cr, d_cr]
    if not all(c in df.columns for c in needed):
        print("Required columns missing for scatter plot.")
        return
    plot_df = df.dropna(subset=needed).copy()
    if plot_df.empty:
        print("No Ours data available for scatter plot.")
        return

    plot_df["base_precision"] = plot_df[v_prec] - plot_df[d_prec]
    # Composite risk is "lower is better"; flip sign so positive y = improvement.
    plot_df["improvement"] = -plot_df[d_cr]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.axhline(0, color="gray", linewidth=1, linestyle="--", alpha=0.6)

    # Linear regression line; equation shown in its own upper-left legend.
    fit_handles = []
    if len(plot_df) >= 2:
        xs = plot_df["base_precision"].to_numpy()
        ys = plot_df["improvement"].to_numpy()
        slope, intercept = np.polyfit(xs, ys, 1)
        x_line = np.linspace(xs.min(), xs.max(), 100)
        y_line = slope * x_line + intercept
        sign = "+" if intercept >= 0 else "-"
        fit_label = f"y = {slope:.2f}x {sign} {abs(intercept):.2f}"
        fit_line, = ax.plot(
            x_line, y_line,
            color="black", linewidth=1.5, linestyle="-", alpha=0.7,
            zorder=2, label=fit_label,
        )
        fit_handles.append(fit_line)

    for _, row in plot_df.iterrows():
        arch = _model_arch(row["model"])
        marker = SCATTER_ARCH_MARKERS.get(arch, "x")
        color = SCATTER_DATASET_COLORS.get(row["dataset"], "black")
        ft = row["is_finetuned"]
        ax.scatter(
            row["base_precision"], row["improvement"],
            marker=marker, s=90,
            facecolors="none" if ft else color,
            edgecolors=color,
            linewidths=2,
            zorder=3,
        )

    # Legends: dataset (color) and model arch (marker) shown as proxy artists.
    dataset_handles = [
        plt.Line2D([], [], marker="o", linestyle="", markersize=9,
                   markerfacecolor=SCATTER_DATASET_COLORS[d],
                   markeredgecolor=SCATTER_DATASET_COLORS[d],
                   label=dataset_display(d))
        for d in SCATTER_DATASET_COLORS if d in plot_df["dataset"].unique()
    ]
    arch_handles = []
    for arch, marker in SCATTER_ARCH_MARKERS.items():
        archs_present = plot_df["model"].apply(_model_arch).unique()
        if arch not in archs_present:
            continue
        arch_handles.append(plt.Line2D(
            [], [], marker=marker, linestyle="", markersize=9,
            markerfacecolor=SCATTER_DATASET_COLORS['supergpqa'], markeredgecolor=SCATTER_DATASET_COLORS['supergpqa'],
            label=MODEL_ARCH_DISPLAY[arch],
        ))
    ft_present = plot_df["is_finetuned"].any()
    base_present = (~plot_df["is_finetuned"]).any()
    fill_handles = []
    if base_present:
        fill_handles.append(plt.Line2D(
            [], [], marker="o", linestyle="", markersize=9,
            markerfacecolor=SCATTER_DATASET_COLORS['supergpqa'], markeredgecolor=SCATTER_DATASET_COLORS['supergpqa'], label="Base",
        ))
    if ft_present:
        fill_handles.append(plt.Line2D(
            [], [], marker="o", linestyle="", markersize=9,
            markerfacecolor="none", markeredgecolor=SCATTER_DATASET_COLORS['supergpqa'],
            markeredgewidth=2, label="Fine-tuned",
        ))

    # Combined legend: one box with bold section headers and horizontal dividers.
    from matplotlib.legend_handler import HandlerBase

    class _Divider:
        """Sentinel handle that renders as a horizontal line spanning the legend row."""

    class _DividerHandler(HandlerBase):
        def create_artists(self, legend, orig_handle, xdescent, ydescent,
                           width, height, fontsize, trans):
            y = ydescent + height / 2
            # Extend well past the handle area so the line crosses the label
            # column too; clip_on=False prevents the legend box from cropping it.
            line = plt.Line2D(
                [xdescent - 2, xdescent + width + 90], [y, y],
                color="gray", linewidth=0.7,
            )
            line.set_transform(trans)
            line.set_clip_on(False)
            return [line]

    def _section_header(text):
        return plt.Line2D(
            [], [], linestyle="None", marker="",
            label=r"$\bf{" + text + r"}$",
        )

    combined: list = []
    combined_labels: list = []
    sections = [
        ("Dataset", dataset_handles),
        ("Model", arch_handles),
        ("Variant", fill_handles),
    ]
    for title, handles in sections:
        if not handles:
            continue
        if combined:
            divider = _Divider()
            combined.append(divider)
            combined_labels.append("")
        combined.append(_section_header(title))
        combined_labels.append(r"$\bf{" + title + r"}$")
        for h in handles:
            combined.append(h)
            combined_labels.append(h.get_label())

    legends = []
    if combined:
        leg = ax.legend(
            handles=combined, labels=combined_labels,
            loc="upper left", bbox_to_anchor=(1.02, 1.0),
            fontsize=9, borderaxespad=0.0, frameon=True,
            handler_map={_Divider: _DividerHandler()},
        )
        ax.add_artist(leg)
        legends.append(leg)

    # Fit-line legend in the upper-left of the plot.
    if fit_handles:
        fit_leg = ax.legend(
            handles=fit_handles, loc="upper right",
            fontsize=9, frameon=True,
        )
        ax.add_artist(fit_leg)
        legends.append(fit_leg)

    ax.set_xlabel("Base Precision (%)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Composite Risk Reduction (%)", fontsize=12, fontweight="bold")
    ax.set_title("Second Guess: Composite Risk Reduction vs Base Precision",
                 fontsize=13, fontweight="bold")
    ax.grid(linestyle="--", alpha=0.3)

    # Broken x-axis: extend the visible range to the left so we can place a
    # "0" tick before the actual data range, then draw a zigzag kink between
    # the false zero and the data range to make the break explicit.
    x_min_data, x_max = ax.get_xlim()
    x_range = x_max - x_min_data
    original_ticks = [t for t in ax.get_xticks() if x_min_data - 1e-9 <= t <= x_max + 1e-9]

    false_zero = x_min_data - x_range * 0.12
    new_x_left = false_zero - x_range * 0.02

    ax.set_xlim(new_x_left, x_max)
    ax.set_xticks(original_ticks)  # keep grid lines aligned with data ticks only

    # Hide the default bottom spine; we'll draw a broken version on top.
    ax.spines["bottom"].set_visible(False)

    kink_left = false_zero + x_range * 0.045
    kink_w = x_range * 0.020
    ax.add_line(plt.Line2D(
        xdata=[
            new_x_left,
            kink_left,
            kink_left + kink_w,
            kink_left + kink_w,
            kink_left + 2 * kink_w,
            x_max,
        ],
        ydata=[0, 0, 0.025, -0.025, 0, 0],
        color="black",
        lw=1.0,
        clip_on=False,
        transform=ax.get_xaxis_transform(),
    ))

    # "0" label at the false-zero position. Not a real xtick — that would add
    # a grid line through the kink region.
    ax.text(
        false_zero, -0.025, "0",
        ha="center", va="top",
        transform=ax.get_xaxis_transform(),
        fontsize=10,
    )

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(
        save_path, dpi=150, bbox_inches="tight",
        bbox_extra_artists=legends,
    )
    plt.close(fig)


# ── Entropy-threshold distribution plot ──────────────────────────────

def make_entropy_threshold_distribution_plot(
    dataset_name: str, model_name: str, save_path: str
) -> None:
    """Two-panel KDE of last-layer entropy split by correctness, one panel per
    prompt variant (Original vs Augmented). Dashed line marks the (mean + std)
    threshold used by Entropy Thresholding on that variant."""
    dataset_info = DATASETS.get(dataset_name)
    file_name = RESIDUAL_TRACE_FILES.get(model_name)
    if dataset_info is None or file_name is None:
        print(f"Missing config for ({dataset_name}, {model_name}); skipping entropy plot.")
        return
    file_path = os.path.join(dataset_info["filename"], file_name)
    if not os.path.exists(file_path):
        print(f"No data file at {file_path}; skipping entropy plot.")
        return

    df = load_data(file_path)
    df_c, _df_ci, df_cie = group_data_qtype(df)
    num_layers = len(df["layers"].iloc[0])

    variants = [
        ("Original Prompt", df_c, ["correct", "incorrect"]),
        ("Augmented Prompt", df_cie, ["correct", "incorrect", "idk"]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    for ax, (title, df_var, classes) in zip(axes, variants):
        df_e = ensure_entropy_columns(df_var.copy(), num_layers, last_n=1)
        df_e = filter_valid(df_e)
        if df_e.empty or ENTROPY_METRIC_COL not in df_e.columns:
            ax.text(0.5, 0.5, "No data", ha="center", va="center",
                    transform=ax.transAxes, fontsize=14)
            ax.set_title(title, fontsize=14, fontweight="bold")
            continue

        thresholds = compute_inferred_thresholds(df_e, ENTROPY_METRIC_COL)
        thr = thresholds.get(ENTROPY_THRESHOLD_LEVEL)

        for c in classes:
            subset = df_e[df_e["correctness"] == c]
            if len(subset) > 1:
                sns.kdeplot(
                    data=subset, x=ENTROPY_METRIC_COL,
                    label=f"{c.capitalize()} (n={len(subset)})",
                    color=COLORS[c], ax=ax, fill=True, alpha=0.3,
                )
            elif len(subset) == 1:
                ax.axvline(
                    subset[ENTROPY_METRIC_COL].values[0],
                    color=COLORS[c], linestyle=":",
                    label=f"{c.capitalize()} (n={len(subset)})",
                )

        if thr is not None and not pd.isna(thr):
            ax.axvline(
                thr, color="black", linestyle="--", linewidth=2,
                label=f"mean + std = {thr:.2f}",
            )

        ax.set_xlabel("Entropy (last layer)", fontsize=13, fontweight="bold")
        ax.set_ylabel("Density", fontsize=13, fontweight="bold")
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.legend(fontsize=11)
        ax.grid(axis="both", linestyle="--", alpha=0.3)

    fig.suptitle(
        f"Entropy Distribution: {model_display(model_name)} on "
        f"{dataset_display(dataset_name)}",
        fontsize=15, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ── Main ─────────────────────────────────────────────────────────────

def _label_slug(s: str) -> str:
    return s.lower().replace(" ", "_").replace("-", "_")


def _appendix_caption(method: str) -> str:
    label_name = display_method(method)
    if method == "Correct":
        return (
            f"{label_name} baseline per-(dataset, model) results across all "
            "models (base and fine-tuned). Raw metric values."
        )
    return (
        f"{label_name} per-(dataset, model) results across all models "
        "(base and fine-tuned). "
        f"Each cell shows the metric value with absolute percentage change vs {BASELINE_LABEL}."
    )


def write_appendix_bundle(df: pd.DataFrame, ours_path: str, others_path: str) -> None:
    """Write two appendix files:
    - ours_path: just the Second Guess (METHOD_AC) per-(dataset, model) table.
    - others_path: section header followed by the Correct baseline plus every
      other (non-Ours) method's table.
    """
    ours_label = f"tab:detailed_{_label_slug(display_method(METHOD_AC))}"
    with open(ours_path, "w", encoding="utf-8") as f:
        f.write(make_appendix_table(df, METHOD_AC, _appendix_caption(METHOD_AC), ours_label))

    other_methods = [m for m in METHODS if m != METHOD_AC]
    chunks = [
        "\\section{Per-(Dataset, Model) Results for Baseline Methods}",
        "",
    ]
    for method in ["Correct"] + other_methods:
        label = f"tab:appendix_{_label_slug(display_method(method))}"
        chunks.append(make_appendix_table(df, method, _appendix_caption(method), label))
    with open(others_path, "w", encoding="utf-8") as f:
        f.write("\n".join(chunks))


def main() -> None:
    all_rows = build_all_rows()
    if all_rows.empty:
        print("No data found. Check data availability.")
        return

    base_df = all_rows[~all_rows["is_finetuned"]].copy()
    ft_df = all_rows[all_rows["is_finetuned"]].copy()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    main_base_tex = make_summary_table(
        base_df,
        caption=(
            "Average performance of each method across all base models and datasets. "
            "Each cell shows the averaged metric value followed by the averaged absolute "
            "percentage-point delta vs the Original baseline."
        ),
        label="tab:main_summary_base",
    )
    main_ft_tex = make_summary_table(
        ft_df,
        caption=(
            "Average performance for fine-tuned models, each evaluated only on its "
            "fine-tuning dataset. Cells show averaged metric value with averaged "
            "absolute percentage-point delta vs the Original baseline."
        ),
        label="tab:main_summary_finetuned",
    )

    with open(os.path.join(OUTPUT_DIR, "main_base.tex"), "w", encoding="utf-8") as f:
        f.write(main_base_tex)
    with open(os.path.join(OUTPUT_DIR, "main_finetuned.tex"), "w", encoding="utf-8") as f:
        f.write(main_ft_tex)

    bvf_groups = build_base_vs_ft_groups(all_rows)
    bvf_path = os.path.join(OUTPUT_DIR, "base_vs_finetuned.tex")
    if bvf_groups:
        bvf_tex = make_base_vs_ft_table(
            bvf_groups,
            caption=(
                "Second Guess average performance comparing base and fine-tuned "
                "variants of Qwen and Llama, restricted to the datasets where both "
                "variants are available. Each cell shows the averaged metric value "
                "followed by the averaged absolute percentage-point delta vs the "
                "Original baseline."
            ),
            label="tab:base_vs_finetuned",
        )
        with open(bvf_path, "w", encoding="utf-8") as f:
            f.write(bvf_tex)

    appendix_ours_path = os.path.join(OUTPUT_DIR, "appendix_ours.tex")
    appendix_others_path = os.path.join(OUTPUT_DIR, "appendix_others.tex")
    write_appendix_bundle(all_rows, appendix_ours_path, appendix_others_path)

    scatter_path = os.path.join(OUTPUT_DIR, "ours_precision_improvement_scatter.png")
    make_improvement_scatter(all_rows, scatter_path)

    entropy_plot_path = os.path.join(OUTPUT_DIR, "entropy_threshold_distribution.png")
    make_entropy_threshold_distribution_plot("commonsenseqa", "llama", entropy_plot_path)

    breakdown = compute_breakdown_for_pair(BREAKDOWN_DATASET, BREAKDOWN_MODEL)
    breakdown_path = os.path.join(OUTPUT_DIR, "change_breakdown.tex")
    if breakdown is not None:
        with open(breakdown_path, "w", encoding="utf-8") as f:
            f.write(make_change_breakdown_table(breakdown, BREAKDOWN_DATASET, BREAKDOWN_MODEL))
    else:
        print(f"No data for change breakdown: {BREAKDOWN_DATASET} + {BREAKDOWN_MODEL}")

    print_summary(base_df, "Main Paper Summary -- Base Models")
    print_summary(ft_df, "Main Paper Summary -- Fine-Tuned Models")
    if bvf_groups:
        print_base_vs_ft(bvf_groups, "Base vs Fine-Tuned (Qwen & Llama)")
    print_appendix(all_rows, "Appendix -- All Models")
    if breakdown is not None:
        print_change_breakdown(breakdown, BREAKDOWN_DATASET, BREAKDOWN_MODEL)

    # Same change breakdown for every other (dataset, model) pair, combined
    # into a single wide table.
    other_breakdowns: list[tuple[str, str, dict]] = []
    for dataset_name in DATASETS:
        if dataset_excluded(dataset_name):
            continue
        for model_name in RESIDUAL_TRACE_FILES:
            # if dataset_name == BREAKDOWN_DATASET and model_name == BREAKDOWN_MODEL:
            #     continue
            if is_finetuned(model_name) and finetune_dataset(model_name) != dataset_name:
                continue
            other_bd = compute_breakdown_for_pair(dataset_name, model_name)
            if other_bd is None:
                continue
            other_breakdowns.append((dataset_name, model_name, other_bd))

    other_breakdowns.sort(key=lambda t: (dataset_display(t[0]), model_display(t[1])))

    print()
    print("=== Change Breakdown: other (dataset, model) pairs ===")
    for ds, md, bd in other_breakdowns:
        print_change_breakdown(bd, ds, md)

    others_path = os.path.join(OUTPUT_DIR, "change_breakdown_others.tex")
    if other_breakdowns:
        section_title = (
            "\\section{Second Guess: Change Breakdown for Remaining "
            "(Dataset, Model) Pairs}"
            "\\label{sec:change_breakdown_combined}"
        )
        with open(others_path, "w", encoding="utf-8") as f:
            f.write(section_title + "\n\n")
            f.write(make_change_breakdown_combined_table(other_breakdowns))
        print(f"Wrote: {others_path}")

    print()
    print(f"Wrote: {os.path.join(OUTPUT_DIR, 'main_base.tex')}")
    print(f"Wrote: {os.path.join(OUTPUT_DIR, 'main_finetuned.tex')}")
    if bvf_groups:
        print(f"Wrote: {bvf_path}")
    print(f"Wrote: {appendix_ours_path}")
    print(f"Wrote: {appendix_others_path}")
    print(f"Wrote: {scatter_path}")
    print(f"Wrote: {entropy_plot_path}")
    if breakdown is not None:
        print(f"Wrote: {breakdown_path}")


if __name__ == "__main__":
    main()
