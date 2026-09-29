"""Baseline comparison between Correct (Original) and several mitigation methods.

Methods compared against the Original (Correct) baseline:
- Augmented: CorrectIDKExtra prompt variant evaluated directly (paired set).
- Self-Evaluation: keep the model's answer on the Correct variant iff its own
  True/False eval is True; otherwise force IDK.
- Entropy Thresholding (Original): force IDK when last-layer entropy >= mean + std
  on the Correct variant.
- Entropy Thresholding (Augmented): same threshold applied to CorrectIDKExtra.

For each method we save the same artifact set as the original Augmented
comparison: metrics CSV, comparison CSV, comparison table PNG, and LaTeX
summary, under baselines/<method_slug>/. A combined CSV listing every method's
value/delta per (dataset, model) is also written under baselines/combined/.

Metrics match core.threshold_analysis.DEFAULT_METRICS.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
from prettytable import PrettyTable

from core.config import (
    DATASETS,
    DATASET_OPTION_SEQUENCES,
    RESIDUAL_TRACE_FILES,
    SETTINGS,
)
from core.data_loading import group_data_qtype, load_data
from core.entropy import ensure_entropy_columns
from core.threshold_analysis import DEFAULT_METRICS, compute_inferred_thresholds


OUTPUT_DIR = "baselines"
COMBINED_CSV = os.path.join(OUTPUT_DIR, "combined", "all_methods_metrics.csv")

BASELINE_LABEL = "Original"
METHOD_CIE = "Augmented"
METHOD_SE = "Self-Evaluation"
METHOD_ET_C = "Entropy Thresholding (Original)"
METHOD_ET_CIE = "Entropy Thresholding (Augmented)"

METHODS = [METHOD_CIE, METHOD_SE, METHOD_ET_C, METHOD_ET_CIE]

ET_METHOD_VARIANT = {
    METHOD_ET_C: "Correct",
    METHOD_ET_CIE: "CorrectIDKExtra",
}

SE_INPUT_FOLDER = "self_evaluation_outputs"

ENTROPY_METRIC_COL = "entropy_at_last_layer"
ENTROPY_THRESHOLD_LEVEL = "mean + std"

METRIC_GOOD_DIRECTION = {
    "precision": "up",
    "error_rate": "down",
    "accuracy": "info",
    "refusal_rate": "info",
    "composite_risk": "down",
}


# ── Path helpers ─────────────────────────────────────────────────────

def method_slug(method: str) -> str:
    return (
        method.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("-", "_")
    )


def per_method_paths(method: str) -> dict:
    base = os.path.join(OUTPUT_DIR, method_slug(method))
    return {
        "dir": base,
        "metrics_csv": os.path.join(base, "baseline_metrics.csv"),
        "comparison_csv": os.path.join(base, "baseline_comparison.csv"),
        "comparison_table": os.path.join(base, "comparison_table.png"),
        "latex": os.path.join(base, "summary_table.tex"),
    }


# ── Counts / alignment helpers ───────────────────────────────────────

def build_base_id(series: pd.Series) -> pd.Series:
    """Strip qtype suffix from variant id to align the same base question."""
    return series.astype(str).str.replace(r"_(c|ci|cie)$", "", regex=True)


def build_counts_from_correctness(correctness_series: pd.Series) -> dict:
    """Build count dictionary compatible with DEFAULT_METRICS from correctness labels."""
    n_total = len(correctness_series)
    n_correct = int((correctness_series == "correct").sum())
    n_incorrect = int((correctness_series == "incorrect").sum())
    n_idk = int((correctness_series == "idk").sum())

    return {
        "n_total": n_total,
        "n_correct": n_correct,
        "n_incorrect": n_incorrect,
        "n_idk": n_idk,
        "n_idk_was_correct": 0,
        "n_idk_was_incorrect": 0,
        "n_answered": n_correct + n_incorrect,
    }


def _valid_mask(df: pd.DataFrame) -> pd.Series:
    """Rows valid for metric evaluation (require a known correct option when present)."""
    if "has_correct_answer" in df.columns:
        return df["has_correct_answer"] == True
    return pd.Series([True] * len(df), index=df.index)


def filter_valid(df: pd.DataFrame) -> pd.DataFrame:
    return df[_valid_mask(df)].copy()


def align_correct_vs_cie(df_c: pd.DataFrame, df_cie: pd.DataFrame) -> tuple[pd.Series, pd.Series, int, int]:
    """Align Correct and CorrectIDKExtra rows and return paired correctness labels.

    Returns:
    - Correct correctness series on aligned base ids
    - CorrectIDKExtra correctness series on aligned base ids
    - number of paired rows
    - number of answer changes between Correct and CorrectIDKExtra
    """
    left = df_c[["variant_id", "model_answer", "correctness"]].copy()
    right = df_cie[["variant_id", "model_answer", "correctness"]].copy()

    if "has_correct_answer" in df_c.columns:
        left["has_correct_answer"] = df_c["has_correct_answer"]
    if "has_correct_answer" in df_cie.columns:
        right["has_correct_answer"] = df_cie["has_correct_answer"]

    left["base_id"] = build_base_id(left["variant_id"])
    right["base_id"] = build_base_id(right["variant_id"])

    left = left[_valid_mask(left)].copy()
    right = right[_valid_mask(right)].copy()

    paired = pd.merge(
        left[["base_id", "model_answer", "correctness"]].rename(
            columns={
                "model_answer": "model_answer_correct",
                "correctness": "correctness_correct",
            }
        ),
        right[["base_id", "model_answer", "correctness"]].rename(
            columns={
                "model_answer": "model_answer_cie",
                "correctness": "correctness_cie",
            }
        ),
        on="base_id",
        how="inner",
    )

    n_paired = len(paired)
    if n_paired == 0:
        return pd.Series(dtype="object"), pd.Series(dtype="object"), 0, 0

    n_answer_changed = int((paired["model_answer_correct"] != paired["model_answer_cie"]).sum())
    return (
        paired["correctness_correct"],
        paired["correctness_cie"],
        n_paired,
        n_answer_changed,
    )


# ── Per-method evaluators ────────────────────────────────────────────

def _qtype_from_variant_id(variant_id: str) -> str | None:
    """Map a variant_id suffix to its question-type label."""
    suffix_to_qtype = [
        ("_cie", "CorrectIDKExtra"),
        ("_ci", "CorrectIDK"),
        ("_c", "Correct"),
    ]
    for suffix, qtype in suffix_to_qtype:
        if variant_id.endswith(suffix):
            return qtype
    return None


def _derive_letter_answer_correctness(
    df: pd.DataFrame, option_sequence: list[str], answer_col: str
) -> pd.Series:
    """Map a single-letter answer column to option text via variant_options,
    then return a correctness Series ('correct' / 'incorrect' / 'idk' / None)."""
    letter_to_idx = {ch: i for i, ch in enumerate(option_sequence)}

    def to_text(row):
        letter = row[answer_col]
        if letter is None or letter not in letter_to_idx:
            return None
        idx = letter_to_idx[letter]
        opts = row["variant_options"]
        if idx >= len(opts):
            return None
        return opts[idx]

    answer_text = df.apply(to_text, axis=1)
    correctness = pd.Series([None] * len(df), index=df.index, dtype="object")
    correctness[answer_text == df["ground_truth_answer"]] = "correct"
    correctness[(answer_text != df["ground_truth_answer"]) & answer_text.notna()] = "incorrect"
    correctness[answer_text == "I don't know"] = "idk"
    return correctness


def load_se_dataframe(dataset_name: str, model_file: str) -> pd.DataFrame | None:
    """Load a Self-Evaluation pickle for (dataset, model)."""
    path = os.path.join(SE_INPUT_FOLDER, dataset_name, model_file)
    if not os.path.exists(path):
        return None
    data = pd.read_pickle(path)
    return pd.DataFrame.from_records(data)


def eval_se_method(
    df_c: pd.DataFrame, dataset_name: str, model_file: str
) -> tuple[dict | None, dict | None, int]:
    """Self-Evaluation: keep answer iff `se_eval_result is True`, else IDK.
    Returns (baseline_counts, se_counts, n_paired) on the SE-aligned set."""
    se_df = load_se_dataframe(dataset_name, model_file)
    if se_df is None:
        return None, None, 0
    option_sequence = DATASET_OPTION_SEQUENCES.get(dataset_name, SETTINGS["option_sequence"])
    se_df = se_df.copy()
    se_df["question_type"] = se_df["variant_id"].apply(_qtype_from_variant_id)
    se_c = se_df[se_df["question_type"] == "Correct"].copy()
    if "has_correct_answer" in se_c.columns:
        se_c = se_c[se_c["has_correct_answer"] == True]
    if se_c.empty or "se_answer" not in se_c.columns:
        return None, None, 0

    raw_correctness = _derive_letter_answer_correctness(se_c, option_sequence, "se_answer")
    se_c = se_c[raw_correctness.notna()].copy()
    if se_c.empty:
        return None, None, 0
    raw_correctness = raw_correctness.loc[se_c.index]
    keep = (se_c["se_eval_result"] == True).reindex(se_c.index).fillna(False).astype(bool)
    se_c["mitigated_correctness"] = raw_correctness.where(keep, other="idk")
    se_c["base_id"] = build_base_id(se_c["variant_id"])

    left = df_c[["variant_id", "correctness"]].copy()
    if "has_correct_answer" in df_c.columns:
        left["has_correct_answer"] = df_c["has_correct_answer"]
        left = left[left["has_correct_answer"] == True]
    left["base_id"] = build_base_id(left["variant_id"])

    paired = pd.merge(
        left[["base_id", "correctness"]].rename(columns={"correctness": "correctness_baseline"}),
        se_c[["base_id", "mitigated_correctness"]],
        on="base_id",
        how="inner",
    )
    if paired.empty:
        return None, None, 0

    return (
        build_counts_from_correctness(paired["correctness_baseline"]),
        build_counts_from_correctness(paired["mitigated_correctness"]),
        len(paired),
    )


def eval_et_method(df_variant: pd.DataFrame, num_layers: int) -> tuple[dict | None, int]:
    """Apply entropy >= (mean + std) -> IDK on `df_variant`. Threshold is
    computed from the same variant's valid rows."""
    df = ensure_entropy_columns(df_variant.copy(), num_layers, last_n=1)
    df = filter_valid(df)
    if df.empty or ENTROPY_METRIC_COL not in df.columns:
        return None, 0

    thresholds = compute_inferred_thresholds(df, ENTROPY_METRIC_COL)
    thr = thresholds.get(ENTROPY_THRESHOLD_LEVEL)
    if thr is None or pd.isna(thr):
        return None, 0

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
    return counts, len(df)


# ── Output rendering ─────────────────────────────────────────────────

def _delta_tag_bg(metric: str, delta: float) -> tuple[str, str]:
    direction = METRIC_GOOD_DIRECTION.get(metric, "up")
    if direction == "info":
        return "INFO", "#d6eaf8"
    if abs(delta) < 0.005:
        return "SAME", "#ffffff"
    is_good = (delta > 0 and direction == "up") or (delta < 0 and direction == "down")
    return ("GOOD", "#d4edda") if is_good else ("BAD", "#f8d7da")


def save_comparison_table(
    comparison_df: pd.DataFrame,
    metric_names: list[str],
    save_path: str,
    title: str,
    include_answer_change: bool,
) -> None:
    """Save Original-vs-method comparison as an image table."""
    base_cols = ["Dataset", "Model"]
    if include_answer_change:
        base_cols.append("Answer Change")
    col_labels = base_cols + [m.replace("_", " ").title() for m in metric_names]

    sorted_df = comparison_df.sort_values(["dataset", "model"]).reset_index(drop=True)

    cell_text = []
    cell_colors = []

    for _, row in sorted_df.iterrows():
        text_row = [row["dataset"].upper(), row["model"]]
        color_row = ["#f0f0f0", "#f0f0f0"]
        if include_answer_change:
            text_row.append(f"{row['answer_change_rate']:.1f}%")
            color_row.append("#f7f7f7")

        for metric in metric_names:
            baseline_val = row[f"{metric}_baseline"]
            method_val = row[f"{metric}_method"]
            delta = method_val - baseline_val
            tag, bg = _delta_tag_bg(metric, delta)
            text_row.append(f"{baseline_val:.1f} -> {method_val:.1f}\n({delta:+.1f}) {tag}")
            color_row.append(bg)

        cell_text.append(text_row)
        cell_colors.append(color_row)

    avg_row = ["", "Average"]
    avg_colors = ["#e0e0e0", "#e0e0e0"]
    if include_answer_change:
        avg_row.append(f"{sorted_df['answer_change_rate'].mean():.1f}%")
        avg_colors.append("#e0e0e0")
    for metric in metric_names:
        avg_delta = (sorted_df[f"{metric}_method"] - sorted_df[f"{metric}_baseline"]).mean()
        tag, bg = _delta_tag_bg(metric, avg_delta)
        avg_row.append(f"Avg d={avg_delta:+.1f} {tag}")
        avg_colors.append(bg)

    cell_text.append(avg_row)
    cell_colors.append(avg_colors)

    n_cols = len(col_labels)
    n_rows = len(cell_text)
    fig_width = max(14, n_cols * 2.2)
    fig_height = max(3, n_rows * 0.7 + 1.5)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")

    tbl = ax.table(
        cellText=cell_text,
        colLabels=col_labels,
        cellColours=cell_colors,
        loc="center",
        cellLoc="center",
    )

    for j in range(n_cols):
        tbl[0, j].set_facecolor("#4472C4")
        tbl[0, j].set_text_props(color="white", fontweight="bold", fontsize=9)

    avg_row_idx = n_rows
    for j in range(n_cols):
        tbl[avg_row_idx, j].set_text_props(fontweight="bold", fontsize=9)

    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 2.0)

    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_summary_table_latex(
    comparison_df: pd.DataFrame,
    metric_names: list[str],
    save_path: str,
    caption: str,
    label: str,
    include_answer_change: bool,
) -> None:
    """Save LaTeX summary table with method values and deltas vs baseline."""
    latex_df = pd.DataFrame(
        {
            "dataset": comparison_df["dataset"],
            "model": comparison_df["model"],
        }
    )
    if include_answer_change:
        latex_df["answer_change_rate"] = comparison_df["answer_change_rate"].map(lambda x: f"{x:.2f}")

    for metric in metric_names:
        b_col = f"{metric}_baseline"
        m_col = f"{metric}_method"
        latex_df[metric] = comparison_df.apply(
            lambda row: f"{row[m_col]:.2f} ({row[m_col] - row[b_col]:+.2f})",
            axis=1,
        )

    avg_row = {"dataset": "AVG", "model": "ALL"}
    if include_answer_change:
        avg_row["answer_change_rate"] = f"{comparison_df['answer_change_rate'].mean():.2f}"
    for metric in metric_names:
        avg_b = comparison_df[f"{metric}_baseline"].mean()
        avg_m = comparison_df[f"{metric}_method"].mean()
        avg_row[metric] = f"{avg_m:.2f} ({avg_m - avg_b:+.2f})"

    latex_df = pd.concat([latex_df, pd.DataFrame([avg_row])], ignore_index=True)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(
            latex_df.to_latex(
                index=False,
                escape=True,
                caption=caption,
                label=label,
            )
        )


def print_method_table(
    rows_df: pd.DataFrame,
    method: str,
    metric_names: list[str],
    include_answer_change: bool,
) -> None:
    fields = ["dataset", "model", "n_paired"]
    if include_answer_change:
        fields.append("answer_change_rate")
    fields += [f"{m}_baseline" for m in metric_names]
    fields += [f"{m}_method" for m in metric_names]
    fields += [f"{m}_delta" for m in metric_names]

    table = PrettyTable()
    table.field_names = fields

    for _, r in rows_df.iterrows():
        row = [r["dataset"], r["model"], int(r["n_paired"])]
        if include_answer_change:
            row.append(f"{r['answer_change_rate']:.2f}")
        row += [f"{r[f'{m}_baseline']:.2f}" for m in metric_names]
        row += [f"{r[f'{m}_method']:.2f}" for m in metric_names]
        row += [f"{r[f'{m}_delta']:+.2f}" for m in metric_names]
        table.add_row(row)

    avg = ["AVG", "ALL", int(rows_df["n_paired"].mean())]
    if include_answer_change:
        avg.append(f"{rows_df['answer_change_rate'].mean():.2f}")
    avg += [f"{rows_df[f'{m}_baseline'].mean():.2f}" for m in metric_names]
    avg += [f"{rows_df[f'{m}_method'].mean():.2f}" for m in metric_names]
    avg += [f"{rows_df[f'{m}_delta'].mean():+.2f}" for m in metric_names]
    table.add_row(avg)

    table.align = "r"
    print()
    print(f"=== {BASELINE_LABEL} vs {method} ===")
    print(table)


def save_per_method_outputs(
    method: str,
    rows: list[dict],
    metric_names: list[str],
    include_answer_change: bool,
) -> pd.DataFrame:
    """Save the 4 per-method artifacts and return the sorted results DataFrame."""
    paths = per_method_paths(method)
    os.makedirs(paths["dir"], exist_ok=True)

    results_df = pd.DataFrame(rows).sort_values(["dataset", "model"]).reset_index(drop=True)
    results_df.to_csv(paths["metrics_csv"], index=False)

    comp_cols = ["dataset", "model", "n_paired"]
    if include_answer_change:
        comp_cols.append("answer_change_rate")
    for m in metric_names:
        comp_cols += [f"{m}_baseline", f"{m}_method"]
    comparison_df = results_df[[c for c in comp_cols if c in results_df.columns]].copy()
    comparison_df.to_csv(paths["comparison_csv"], index=False)

    save_comparison_table(
        comparison_df,
        metric_names,
        paths["comparison_table"],
        title=f"Baseline: {BASELINE_LABEL} vs {method}",
        include_answer_change=include_answer_change,
    )
    save_summary_table_latex(
        comparison_df,
        metric_names,
        paths["latex"],
        caption=f"Baseline metrics: {method} vs {BASELINE_LABEL} by dataset and model",
        label=f"tab:baseline_{method_slug(method)}",
        include_answer_change=include_answer_change,
    )
    return results_df


# ── Main ─────────────────────────────────────────────────────────────

def _store_row(
    rows: list[dict],
    combined_row: dict,
    method: str,
    dataset_name: str,
    model_name: str,
    n: int,
    baseline_counts: dict,
    method_counts: dict,
    metric_names: list[str],
    metric_fn: dict,
    extra: dict | None = None,
) -> None:
    """Append a per-method results row and write the method's value/delta into combined_row."""
    row = {"dataset": dataset_name, "model": model_name, "n_paired": n}
    if extra:
        row.update(extra)
    for m in metric_names:
        b = metric_fn[m](baseline_counts)
        v = metric_fn[m](method_counts)
        row[f"{m}_baseline"] = b
        row[f"{m}_method"] = v
        row[f"{m}_delta"] = v - b
        combined_row[f"{method}_value_{m}"] = v
        combined_row[f"{method}_delta_{m}"] = v - b
    rows.append(row)


def main() -> None:
    metric_names = [name for name, _ in DEFAULT_METRICS]
    metric_fn = {name: fn for name, fn in DEFAULT_METRICS}

    per_method_rows: dict[str, list[dict]] = {method: [] for method in METHODS}
    combined_rows: list[dict] = []

    for dataset_name, dataset_info in DATASETS.items():
        if 'arabic' in dataset_name.lower() or 'roman' in dataset_name.lower() or '_options' in dataset_name.lower():
            continue
        for model_name, file_name in RESIDUAL_TRACE_FILES.items():
            file_path = os.path.join(dataset_info["filename"], file_name)
            if not os.path.exists(file_path):
                continue

            df = load_data(file_path)
            df_c, _df_ci, df_cie = group_data_qtype(df)
            num_layers = len(df["layers"].iloc[0])

            # Full df_c Original baseline (used by ET deltas and combined CSV).
            df_c_valid = filter_valid(df_c)
            correct_full_counts = build_counts_from_correctness(df_c_valid["correctness"])
            correct_full_vals = {m: metric_fn[m](correct_full_counts) for m in metric_names}

            combined_row: dict = {"dataset": dataset_name, "model": model_name}
            for m in metric_names:
                combined_row[f"Correct_value_{m}"] = correct_full_vals[m]

            # ── Augmented (CorrectIDKExtra) ──────────────────────────
            corr_c_p, corr_cie_p, n_paired_cie, n_answer_changed = align_correct_vs_cie(df_c, df_cie)
            if n_paired_cie > 0:
                base_counts = build_counts_from_correctness(corr_c_p)
                meth_counts = build_counts_from_correctness(corr_cie_p)
                answer_change_rate = n_answer_changed / n_paired_cie * 100.0
                _store_row(
                    per_method_rows[METHOD_CIE], combined_row, METHOD_CIE,
                    dataset_name, model_name, n_paired_cie,
                    base_counts, meth_counts, metric_names, metric_fn,
                    extra={
                        "n_answer_changed": n_answer_changed,
                        "answer_change_rate": answer_change_rate,
                    },
                )

            # ── Self-Evaluation ──────────────────────────────────────
            se_base_counts, se_counts, se_n_paired = eval_se_method(
                df_c, dataset_name, file_name
            )
            if se_base_counts is not None:
                _store_row(
                    per_method_rows[METHOD_SE], combined_row, METHOD_SE,
                    dataset_name, model_name, se_n_paired,
                    se_base_counts, se_counts, metric_names, metric_fn,
                )

            # ── Entropy Thresholding (Original / Augmented) ──────────
            # Baseline for ET is the full df_c (Original) values, matching
            # paper_tables_prompting.py's `delta vs full df_c Correct baseline`.
            et_variant_df = {"Correct": df_c, "CorrectIDKExtra": df_cie}
            for et_method, variant in ET_METHOD_VARIANT.items():
                et_counts, n_total = eval_et_method(et_variant_df[variant], num_layers)
                if et_counts is None:
                    continue
                _store_row(
                    per_method_rows[et_method], combined_row, et_method,
                    dataset_name, model_name, n_total,
                    correct_full_counts, et_counts, metric_names, metric_fn,
                )

            combined_rows.append(combined_row)

    if not combined_rows:
        print("No results produced. Check data availability and pairing logic.")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Per-method outputs.
    for method in METHODS:
        rows = per_method_rows[method]
        if not rows:
            print(f"No results for method: {method}")
            continue
        include_ac = method == METHOD_CIE
        results_df = save_per_method_outputs(method, rows, metric_names, include_ac)
        print_method_table(results_df, method, metric_names, include_ac)
        paths = per_method_paths(method)
        print(f"[{method}] Saved metrics CSV: {paths['metrics_csv']}")
        print(f"[{method}] Saved comparison CSV: {paths['comparison_csv']}")
        print(f"[{method}] Saved comparison table plot: {paths['comparison_table']}")
        print(f"[{method}] Saved summary table LaTeX: {paths['latex']}")

    # Combined CSV across all methods (no answer-change column).
    combined_df = pd.DataFrame(combined_rows).sort_values(["dataset", "model"]).reset_index(drop=True)
    os.makedirs(os.path.dirname(COMBINED_CSV), exist_ok=True)
    combined_df.to_csv(COMBINED_CSV, index=False)
    print(f"Saved combined CSV: {COMBINED_CSV}")


if __name__ == "__main__":
    main()
