"""Answer-change resolution analysis across dataset/model pairs.

Rule:
- If model answer is unchanged between Correct and CorrectIDKExtra, keep the Correct answer.
- If model answer changed, force prediction to IDK.

Metrics match threshold_analysis.DEFAULT_METRICS.
"""

import os

import matplotlib.pyplot as plt
import pandas as pd
from prettytable import PrettyTable

from core.config import DATASETS, RESIDUAL_TRACE_FILES
from core.data_loading import group_data_qtype, load_data
from core.threshold_analysis import DEFAULT_METRICS


OUTPUT_DIR = "answer_change_resolution_results"
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "answer_change_resolution_metrics.csv")
OUTPUT_COMPARISON_CSV = os.path.join(OUTPUT_DIR, "answer_change_resolution_comparison.csv")
OUTPUT_COMPARISON_TABLE = os.path.join(OUTPUT_DIR, "comparison_table.png")
OUTPUT_TABLE_LATEX = os.path.join(OUTPUT_DIR, "summary_table.tex")

METRIC_GOOD_DIRECTION = {
    "precision": "up",
    "error_rate": "down",
    "accuracy": "info",
    "refusal_rate": "info",
    "composite_risk": "down",
}


def build_base_id(series: pd.Series) -> pd.Series:
    """Strip qtype suffix from variant id to align the same base question."""
    return series.astype(str).str.replace(r"_(c|ci|cie)$", "", regex=True)


def build_counts(df_paired: pd.DataFrame) -> dict:
    """Build count dictionary compatible with DEFAULT_METRICS."""
    n_total = len(df_paired)

    original = df_paired["correctness_correct"]
    effective = df_paired["effective_correctness"]

    n_correct = int((effective == "correct").sum())
    n_incorrect = int((effective == "incorrect").sum())
    n_idk = int((effective == "idk").sum())

    counts = {
        "n_total": n_total,
        "n_correct": n_correct,
        "n_incorrect": n_incorrect,
        "n_idk": n_idk,
        "n_idk_was_correct": int(((effective == "idk") & (original == "correct")).sum()),
        "n_idk_was_incorrect": int(((effective == "idk") & (original == "incorrect")).sum()),
        "n_answered": n_correct + n_incorrect,
    }
    return counts


def build_original_counts(correctness_series: pd.Series) -> dict:
    """Build baseline counts from Correct-only correctness labels."""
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


def analyze_one_pair(df_c: pd.DataFrame, df_cie: pd.DataFrame) -> tuple[dict, dict, int, int]:
    """Apply answer-change rule and compute metric counts.

    Returns:
    - original counts dict (Correct baseline)
    - resolved counts dict (answer-change forcing)
    - number of paired rows
    - number of changed answers
    """
    left = df_c[["variant_id", "model_answer", "correctness", "has_correct_answer"]].copy()
    right = df_cie[["variant_id", "model_answer"]].copy()

    left["base_id"] = build_base_id(left["variant_id"])
    right["base_id"] = build_base_id(right["variant_id"])

    paired = pd.merge(
        left[["base_id", "model_answer", "correctness", "has_correct_answer"]].rename(
            columns={
                "model_answer": "model_answer_correct",
                "correctness": "correctness_correct",
            }
        ),
        right[["base_id", "model_answer"]].rename(columns={"model_answer": "model_answer_cie"}),
        on="base_id",
        how="inner",
    )

    # Match run_all_threshold_analysis behavior: evaluate rows with a valid correct option.
    paired = paired[paired["has_correct_answer"] == True].copy()
    if paired.empty:
        return {}, {}, 0, 0

    paired["answer_changed"] = paired["model_answer_correct"] != paired["model_answer_cie"]
    paired["effective_correctness"] = paired["correctness_correct"]
    paired.loc[paired["answer_changed"], "effective_correctness"] = "idk"

    original_counts = build_original_counts(paired["correctness_correct"])
    resolved_counts = build_counts(paired)
    n_changed = int(paired["answer_changed"].sum())
    return original_counts, resolved_counts, len(paired), n_changed


def save_comparison_table(comparison_df: pd.DataFrame, metric_names: list[str], save_path: str) -> None:
    """Save Original-vs-Resolved metric comparison table as an image."""
    col_labels = ["Dataset", "Model", "Changed Rate"] + [
        m.replace("_", " ").title() for m in metric_names
    ]

    sorted_df = comparison_df.sort_values(["dataset", "model"]).reset_index(drop=True)

    cell_text = []
    cell_colors = []

    for _, row in sorted_df.iterrows():
        text_row = [row["dataset"].upper(), row["model"], f"{row['changed_rate']:.1f}%"]
        color_row = ["#f0f0f0", "#f0f0f0", "#f7f7f7"]

        for metric in metric_names:
            original = row[f"{metric}_original"]
            resolved = row[f"{metric}_resolved"]
            delta = resolved - original

            direction = METRIC_GOOD_DIRECTION.get(metric, "up")
            if direction == "info":
                tag = "INFO"
                bg = "#d6eaf8"
            elif abs(delta) < 0.005:
                tag = "SAME"
                bg = "#ffffff"
            else:
                is_good = (delta > 0 and direction == "up") or (delta < 0 and direction == "down")
                tag = "GOOD" if is_good else "BAD"
                bg = "#d4edda" if is_good else "#f8d7da"

            text_row.append(f"{original:.1f} -> {resolved:.1f}\n({delta:+.1f}) {tag}")
            color_row.append(bg)

        cell_text.append(text_row)
        cell_colors.append(color_row)

    avg_row = ["", "Average", f"{sorted_df['changed_rate'].mean():.1f}%"]
    avg_colors = ["#e0e0e0", "#e0e0e0", "#e0e0e0"]
    for metric in metric_names:
        avg_delta = (sorted_df[f"{metric}_resolved"] - sorted_df[f"{metric}_original"]).mean()
        direction = METRIC_GOOD_DIRECTION.get(metric, "up")
        if direction == "info":
            tag = "INFO"
            bg = "#d6eaf8"
        elif abs(avg_delta) < 0.005:
            tag = "SAME"
            bg = "#ffffff"
        else:
            is_good = (avg_delta > 0 and direction == "up") or (avg_delta < 0 and direction == "down")
            tag = "GOOD" if is_good else "BAD"
            bg = "#d4edda" if is_good else "#f8d7da"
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

    fig.suptitle(
        "Answer-Change Resolution: Original (Correct) vs Resolved",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_summary_table_latex(comparison_df: pd.DataFrame, metric_names: list[str], save_path: str) -> None:
    """Save LaTeX summary table with resolved values and deltas in parentheses."""
    latex_df = pd.DataFrame({
        "dataset": comparison_df["dataset"],
        "model": comparison_df["model"],
        "changed_rate": comparison_df["changed_rate"].map(lambda x: f"{x:.2f}"),
    })

    for metric in metric_names:
        original_col = f"{metric}_original"
        resolved_col = f"{metric}_resolved"
        latex_df[metric] = comparison_df.apply(
            lambda row: f"{row[resolved_col]:.2f} ({row[resolved_col] - row[original_col]:+.2f})",
            axis=1,
        )

    avg_row = {
        "dataset": "AVG",
        "model": "ALL",
        "changed_rate": f"{comparison_df['changed_rate'].mean():.2f}",
    }
    for metric in metric_names:
        avg_original = comparison_df[f"{metric}_original"].mean()
        avg_resolved = comparison_df[f"{metric}_resolved"].mean()
        avg_row[metric] = f"{avg_resolved:.2f} ({avg_resolved - avg_original:+.2f})"

    latex_df = pd.concat([latex_df, pd.DataFrame([avg_row])], ignore_index=True)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(
            latex_df.to_latex(
                index=False,
                escape=True,
                caption="Answer-Change Resolution Metrics by Dataset and Model",
                label="tab:answer_change_resolution_metrics",
            )
        )


def main() -> None:
    metric_names = [name for name, _ in DEFAULT_METRICS]
    rows = []
    comparison_rows = []

    for dataset_name, dataset_info in DATASETS.items():
        for model_name, file_name in RESIDUAL_TRACE_FILES.items():
            if '_options' in dataset_name.lower():
                continue  # Skip option-level files for this analysis
            if 'arabic' in dataset_name.lower() or 'roman' in dataset_name.lower():
                continue  # Skip non-English datasets for this analysis
            file_path = os.path.join(dataset_info["filename"], file_name)
            if not os.path.exists(file_path):
                continue

            df = load_data(file_path)
            df_c, _df_ci, df_cie = group_data_qtype(df)

            original_counts, resolved_counts, n_total, n_changed = analyze_one_pair(df_c, df_cie)
            if not resolved_counts:
                continue

            row = {
                "dataset": dataset_name,
                "model": model_name,
                "n_total": n_total,
                "n_changed": n_changed,
                "changed_rate": (n_changed / n_total * 100.0) if n_total > 0 else 0.0,
            }
            comp_row = {
                "dataset": dataset_name,
                "model": model_name,
                "n_total": n_total,
                "n_changed": n_changed,
                "changed_rate": (n_changed / n_total * 100.0) if n_total > 0 else 0.0,
            }

            for metric_name, metric_fn in DEFAULT_METRICS:
                resolved_val = metric_fn(resolved_counts)
                original_val = metric_fn(original_counts)
                row[metric_name] = resolved_val
                comp_row[f"{metric_name}_original"] = original_val
                comp_row[f"{metric_name}_resolved"] = resolved_val

            rows.append(row)
            comparison_rows.append(comp_row)

    if not rows:
        print("No results produced. Check data availability and pairing logic.")
        return

    results_df = pd.DataFrame(rows).sort_values(["dataset", "model"]).reset_index(drop=True)

    table = PrettyTable()
    table.field_names = [
        "dataset",
        "model",
        "n_total",
        "n_changed",
        "changed_rate",
        *metric_names,
    ]

    for _, r in results_df.iterrows():
        table.add_row([
            r["dataset"],
            r["model"],
            int(r["n_total"]),
            int(r["n_changed"]),
            f"{r['changed_rate']:.2f}",
            *[f"{r[m]:.2f}" for m in metric_names],
        ])

    # Average row across all dataset-model pairs.
    avg_row = [
        "AVG",
        "ALL",
        int(results_df["n_total"].mean()),
        int(results_df["n_changed"].mean()),
        f"{results_df['changed_rate'].mean():.2f}",
        *[f"{results_df[m].mean():.2f}" for m in metric_names],
    ]
    table.add_row(avg_row)

    table.align = "r"
    print(table)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    results_df.to_csv(OUTPUT_CSV, index=False)
    comparison_df = pd.DataFrame(comparison_rows).sort_values(["dataset", "model"]).reset_index(drop=True)
    comparison_df.to_csv(OUTPUT_COMPARISON_CSV, index=False)
    save_comparison_table(comparison_df, metric_names, OUTPUT_COMPARISON_TABLE)
    save_summary_table_latex(comparison_df, metric_names, OUTPUT_TABLE_LATEX)

    print(f"Saved metrics CSV: {OUTPUT_CSV}")
    print(f"Saved comparison CSV: {OUTPUT_COMPARISON_CSV}")
    print(f"Saved comparison table plot: {OUTPUT_COMPARISON_TABLE}")
    print(f"Saved summary table LaTeX: {OUTPUT_TABLE_LATEX}")


if __name__ == "__main__":
    main()
