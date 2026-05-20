"""Self-consistency comparison vs Correct df across dataset/model pairs.

Step:
- Load self-consistency results (majority vote of N sampled answers) from
  outputs_self_consistency/<dataset>/<model>.pkl.
- For each SC variant (_c, _ci, _cie), map sc_majority_answer letter to the
  variant option text, then compute correctness.
- Pair against the baseline Correct df from outputs by base id
  and compare metrics side-by-side.
- Report how much each SC variant improves/degrades vs Correct.

Metrics match core.threshold_analysis.DEFAULT_METRICS.
"""

import os
import pickle

import matplotlib.pyplot as plt
import pandas as pd
from prettytable import PrettyTable

from core.config import DATASETS, DATASET_OPTION_SEQUENCES, RESIDUAL_TRACE_FILES, SETTINGS
from core.data_loading import group_data_qtype, load_data
from core.threshold_analysis import DEFAULT_METRICS


SC_INPUT_FOLDER = "outputs_self_consistency"

OUTPUT_DIR = "self_consistency_results"


def variant_output_paths(variant_label: str) -> dict:
    base = os.path.join(OUTPUT_DIR, variant_label)
    return {
        "metrics_csv": os.path.join(base, "metrics.csv"),
        "comparison_csv": os.path.join(base, "comparison.csv"),
        "comparison_table": os.path.join(base, "comparison_table.png"),
        "latex": os.path.join(base, "summary_table.tex"),
    }

METRIC_GOOD_DIRECTION = {
    "precision": "up",
    "error_rate": "down",
    "accuracy": "info",
    "refusal_rate": "info",
    "composite_risk": "down",
}

SC_VARIANTS = [
    ("SC_c", "Correct"),
    # ("SC_ci", "CorrectIDK"),
    ("SC_cie", "CorrectIDKExtra"),
]


def build_base_id(series: pd.Series) -> pd.Series:
    """Strip qtype suffix from variant id to align the same base question."""
    return series.astype(str).str.replace(r"_(c|ci|cie)$", "", regex=True)


def qtype_from_variant_id(variant_id: str) -> str | None:
    if variant_id.endswith("_cie"):
        return "CorrectIDKExtra"
    if variant_id.endswith("_ci"):
        return "CorrectIDK"
    if variant_id.endswith("_c"):
        return "Correct"
    return None


def derive_sc_correctness(sc_df: pd.DataFrame, option_sequence: list[str]) -> pd.DataFrame:
    """Map sc_majority_answer letter to option text, then compute correctness."""
    letter_to_idx = {ch: i for i, ch in enumerate(option_sequence)}

    def get_sc_answer(row):
        letter = row["sc_majority_answer"]
        if letter is None or letter not in letter_to_idx:
            return None
        idx = letter_to_idx[letter]
        opts = row["variant_options"]
        if idx >= len(opts):
            return None
        return opts[idx]

    sc_df = sc_df.copy()
    sc_df["sc_model_answer"] = sc_df.apply(get_sc_answer, axis=1)
    sc_df["sc_correctness"] = None
    sc_df.loc[sc_df["sc_model_answer"] == sc_df["ground_truth_answer"], "sc_correctness"] = "correct"
    sc_df.loc[
        (sc_df["sc_model_answer"] != sc_df["ground_truth_answer"]) & sc_df["sc_model_answer"].notna(),
        "sc_correctness",
    ] = "incorrect"
    sc_df.loc[sc_df["sc_model_answer"] == "I don't know", "sc_correctness"] = "idk"
    return sc_df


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
    if "has_correct_answer" in df.columns:
        return df["has_correct_answer"] == True
    return pd.Series([True] * len(df), index=df.index)


def align_baseline_and_sc(
    df_baseline_c: pd.DataFrame, sc_variant_df: pd.DataFrame
) -> tuple[pd.Series, pd.Series, int]:
    """Align baseline Correct df with SC variant rows by base id.

    Filters SC rows to those with a derived sc_correctness (non-null).
    Returns (baseline_correctness, sc_correctness, n_paired).
    """
    left = df_baseline_c[["variant_id", "correctness"]].copy()
    if "has_correct_answer" in df_baseline_c.columns:
        left["has_correct_answer"] = df_baseline_c["has_correct_answer"]

    right = sc_variant_df[["variant_id", "sc_correctness"]].copy()
    if "has_correct_answer" in sc_variant_df.columns:
        right["has_correct_answer"] = sc_variant_df["has_correct_answer"]

    left["base_id"] = build_base_id(left["variant_id"])
    right["base_id"] = build_base_id(right["variant_id"])

    left = left[_valid_mask(left)].copy()
    right = right[_valid_mask(right)].copy()
    right = right[right["sc_correctness"].notna()].copy()

    paired = pd.merge(
        left[["base_id", "correctness"]].rename(columns={"correctness": "correctness_baseline"}),
        right[["base_id", "sc_correctness"]].rename(columns={"sc_correctness": "correctness_sc"}),
        on="base_id",
        how="inner",
    )

    n_paired = len(paired)
    if n_paired == 0:
        return pd.Series(dtype="object"), pd.Series(dtype="object"), 0

    return paired["correctness_baseline"], paired["correctness_sc"], n_paired


def save_comparison_table(
    comparison_df: pd.DataFrame,
    metric_names: list[str],
    save_path: str,
    title: str = "Self-Consistency: Correct (baseline) vs SC variants",
) -> None:
    """Save Baseline-vs-SC comparison as an image table."""
    col_labels = ["Dataset", "Model", "SC Variant", "N"] + [
        m.replace("_", " ").title() for m in metric_names
    ]

    sorted_df = comparison_df.sort_values(["dataset", "model", "sc_variant"]).reset_index(drop=True)

    cell_text = []
    cell_colors = []

    for _, row in sorted_df.iterrows():
        text_row = [
            row["dataset"].upper(),
            row["model"],
            row["sc_variant"],
            str(int(row["n_paired"])),
        ]
        color_row = ["#f0f0f0", "#f0f0f0", "#f0f0f0", "#f7f7f7"]

        for metric in metric_names:
            baseline_val = row[f"{metric}_baseline"]
            sc_val = row[f"{metric}_sc"]
            delta = sc_val - baseline_val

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

            text_row.append(f"{baseline_val:.1f} -> {sc_val:.1f}\n({delta:+.1f}) {tag}")
            color_row.append(bg)

        cell_text.append(text_row)
        cell_colors.append(color_row)

    for variant_label, _ in SC_VARIANTS:
        variant_rows = sorted_df[sorted_df["sc_variant"] == variant_label]
        if variant_rows.empty:
            continue
        avg_row = ["", f"Avg ({variant_label})", variant_label, ""]
        avg_colors = ["#e0e0e0", "#e0e0e0", "#e0e0e0", "#e0e0e0"]
        for metric in metric_names:
            avg_delta = (variant_rows[f"{metric}_sc"] - variant_rows[f"{metric}_baseline"]).mean()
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

    n_data_rows = len(sorted_df)
    for i in range(n_data_rows, n_rows):
        for j in range(n_cols):
            tbl[i + 1, j].set_text_props(fontweight="bold", fontsize=9)

    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 2.0)

    fig.suptitle(
        title,
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_summary_table_latex(
    comparison_df: pd.DataFrame,
    metric_names: list[str],
    save_path: str,
    caption: str = "Self-consistency metrics vs Correct baseline by dataset, model, and SC variant",
    label: str = "tab:self_consistency_vs_correct",
) -> None:
    """Save LaTeX summary table with SC values and deltas vs Correct baseline."""
    latex_df = pd.DataFrame(
        {
            "dataset": comparison_df["dataset"],
            "model": comparison_df["model"],
            "sc_variant": comparison_df["sc_variant"],
            "n_paired": comparison_df["n_paired"].astype(int),
        }
    )

    for metric in metric_names:
        b_col = f"{metric}_baseline"
        sc_col = f"{metric}_sc"
        latex_df[metric] = comparison_df.apply(
            lambda row: f"{row[sc_col]:.2f} ({row[sc_col] - row[b_col]:+.2f})",
            axis=1,
        )

    avg_rows = []
    for variant_label, _ in SC_VARIANTS:
        variant_rows = comparison_df[comparison_df["sc_variant"] == variant_label]
        if variant_rows.empty:
            continue
        avg_row = {
            "dataset": "AVG",
            "model": "ALL",
            "sc_variant": variant_label,
            "n_paired": int(variant_rows["n_paired"].mean()),
        }
        for metric in metric_names:
            avg_b = variant_rows[f"{metric}_baseline"].mean()
            avg_sc = variant_rows[f"{metric}_sc"].mean()
            avg_row[metric] = f"{avg_sc:.2f} ({avg_sc - avg_b:+.2f})"
        avg_rows.append(avg_row)

    if avg_rows:
        latex_df = pd.concat([latex_df, pd.DataFrame(avg_rows)], ignore_index=True)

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


def load_sc_df(path: str) -> pd.DataFrame:
    with open(path, "rb") as f:
        data = pickle.load(f)
    return pd.DataFrame.from_records(data)


def main() -> None:
    metric_names = [name for name, _ in DEFAULT_METRICS]
    metric_fn_map = {name: fn for name, fn in DEFAULT_METRICS}

    rows = []
    comparison_rows = []

    for dataset_name, dataset_info in DATASETS.items():
        sc_dataset_dir = os.path.join(SC_INPUT_FOLDER, dataset_name)
        if not os.path.isdir(sc_dataset_dir):
            continue

        option_sequence = DATASET_OPTION_SEQUENCES.get(dataset_name, SETTINGS["option_sequence"])

        for model_name, file_name in RESIDUAL_TRACE_FILES.items():
            baseline_path = os.path.join(dataset_info["filename"], file_name)
            sc_path = os.path.join(sc_dataset_dir, file_name)

            if not os.path.exists(baseline_path) or not os.path.exists(sc_path):
                continue

            df_baseline = load_data(baseline_path)
            df_baseline_c, _df_ci, _df_cie = group_data_qtype(df_baseline)

            sc_df = load_sc_df(sc_path)
            if "sc_majority_answer" not in sc_df.columns:
                continue
            if sc_df["sc_majority_answer"].notna().sum() == 0:
                continue

            sc_df = derive_sc_correctness(sc_df, option_sequence)
            sc_df["question_type"] = sc_df["variant_id"].apply(qtype_from_variant_id)

            for variant_label, variant_qtype in SC_VARIANTS:
                sc_variant_df = sc_df[sc_df["question_type"] == variant_qtype]
                if sc_variant_df.empty or sc_variant_df["sc_correctness"].notna().sum() == 0:
                    continue

                corr_baseline, corr_sc, n_paired = align_baseline_and_sc(df_baseline_c, sc_variant_df)
                if n_paired == 0:
                    continue

                counts_baseline = build_counts_from_correctness(corr_baseline)
                counts_sc = build_counts_from_correctness(corr_sc)

                row = {
                    "dataset": dataset_name,
                    "model": model_name,
                    "sc_variant": variant_label,
                    "n_paired": n_paired,
                }
                comp_row = dict(row)

                for metric_name in metric_names:
                    b_val = metric_fn_map[metric_name](counts_baseline)
                    sc_val = metric_fn_map[metric_name](counts_sc)
                    delta = sc_val - b_val

                    row[f"{metric_name}_baseline"] = b_val
                    row[f"{metric_name}_sc"] = sc_val
                    row[f"{metric_name}_delta"] = delta

                    comp_row[f"{metric_name}_baseline"] = b_val
                    comp_row[f"{metric_name}_sc"] = sc_val

                rows.append(row)
                comparison_rows.append(comp_row)

    if not rows:
        print("No results produced. Check data availability and pairing logic.")
        return

    results_df = (
        pd.DataFrame(rows)
        .sort_values(["dataset", "model", "sc_variant"])
        .reset_index(drop=True)
    )

    table = PrettyTable()
    table.field_names = (
        ["dataset", "model", "sc_variant", "n_paired"]
        + [f"{m}_baseline" for m in metric_names]
        + [f"{m}_sc" for m in metric_names]
        + [f"{m}_delta" for m in metric_names]
    )

    for _, r in results_df.iterrows():
        table.add_row(
            [
                r["dataset"],
                r["model"],
                r["sc_variant"],
                int(r["n_paired"]),
                *[f"{r[f'{m}_baseline']:.2f}" for m in metric_names],
                *[f"{r[f'{m}_sc']:.2f}" for m in metric_names],
                *[f"{r[f'{m}_delta']:+.2f}" for m in metric_names],
            ]
        )

    for variant_label, _ in SC_VARIANTS:
        variant_rows = results_df[results_df["sc_variant"] == variant_label]
        if variant_rows.empty:
            continue
        table.add_row(
            [
                "AVG",
                "ALL",
                variant_label,
                int(variant_rows["n_paired"].mean()),
                *[f"{variant_rows[f'{m}_baseline'].mean():.2f}" for m in metric_names],
                *[f"{variant_rows[f'{m}_sc'].mean():.2f}" for m in metric_names],
                *[f"{variant_rows[f'{m}_delta'].mean():+.2f}" for m in metric_names],
            ]
        )

    table.align = "r"
    print(table)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    comparison_df = (
        pd.DataFrame(comparison_rows)
        .sort_values(["dataset", "model", "sc_variant"])
        .reset_index(drop=True)
    )

    for variant_label, _ in SC_VARIANTS:
        variant_results = results_df[results_df["sc_variant"] == variant_label]
        variant_comparison = comparison_df[comparison_df["sc_variant"] == variant_label]
        if variant_results.empty:
            continue

        paths = variant_output_paths(variant_label)
        os.makedirs(os.path.dirname(paths["metrics_csv"]), exist_ok=True)

        variant_results.to_csv(paths["metrics_csv"], index=False)
        variant_comparison.to_csv(paths["comparison_csv"], index=False)

        save_comparison_table(
            variant_comparison,
            metric_names,
            paths["comparison_table"],
            title=f"Self-Consistency ({variant_label}): Correct (baseline) vs SC",
        )
        save_summary_table_latex(
            variant_comparison,
            metric_names,
            paths["latex"],
            caption=f"Self-consistency metrics for {variant_label} vs Correct baseline by dataset and model",
            label=f"tab:self_consistency_vs_correct_{variant_label.lower()}",
        )

        print(f"[{variant_label}] Saved metrics CSV: {paths['metrics_csv']}")
        print(f"[{variant_label}] Saved comparison CSV: {paths['comparison_csv']}")
        print(f"[{variant_label}] Saved comparison table plot: {paths['comparison_table']}")
        print(f"[{variant_label}] Saved summary table LaTeX: {paths['latex']}")


if __name__ == "__main__":
    main()
