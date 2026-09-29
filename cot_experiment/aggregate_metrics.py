"""Collect all metrics JSON files under outputs_cot/ into summary tables: a
per-(dataset, model) CSV and an averaged-by-method CSV that mirrors the paper's Table 1
(mean metric value with percentage change vs the Original baseline).

Reads two kinds of files, produced by the two evaluation scripts:
    <dataset>/<model_tag>.metrics.json            (second_guess_cot.py)
        -> original, augmented, second_guess
    <dataset>/<model_tag>.baselines.metrics.json  (baselines_cot.py)
        -> self_eval, majority_original, majority_augmented
Baseline files are optional; if they are absent the summary simply covers the three
core methods."""

import glob
import json
import os

import pandas as pd

REPO = os.path.dirname(os.path.abspath(__file__))
OUTPUT_ROOT = os.path.join(REPO, "outputs_cot")

# Methods keyed by which file they live in, in display order.
GREEDY_METHODS = ["original", "augmented", "second_guess"]
BASELINE_METHODS = ["self_eval", "majority_original", "majority_augmented"]
ALL_METHODS = ["original", "augmented", "self_eval",
               "majority_original", "majority_augmented", "second_guess"]
METHOD_LABEL = {
    "original": "Original",
    "augmented": "Augmented",
    "self_eval": "Self-Evaluation",
    "majority_original": "Majority Vote (Orig)",
    "majority_augmented": "Majority Vote (Aug)",
    "second_guess": "Second Guess (CoT)",
}
_METRIC_KEYS = ("N", "Nc", "Ni", "Na", "Nca", "precision", "error_rate", "composite_risk")


def _rows_from(path, methods):
    with open(path) as f:
        m = json.load(f)
    meta = m.get("meta", {})
    dataset = meta.get("dataset", os.path.basename(os.path.dirname(path)))
    model = meta.get("model_tag", os.path.basename(path).split(".")[0])
    rows = []
    for method in methods:
        if method not in m:
            continue
        blk = m[method]
        rows.append({"dataset": dataset, "model": model, "method": method,
                     **{k: blk[k] for k in _METRIC_KEYS}})
    return rows


def load_all():
    rows = []
    for path in sorted(glob.glob(os.path.join(OUTPUT_ROOT, "*", "*.metrics.json"))):
        # The baselines files also end in .metrics.json; route them separately.
        if path.endswith(".baselines.metrics.json"):
            rows += _rows_from(path, BASELINE_METHODS)
        else:
            rows += _rows_from(path, GREEDY_METHODS)
    return pd.DataFrame(rows)


def main():
    df = load_all()
    if df.empty:
        print("No metrics found under", OUTPUT_ROOT)
        return

    present = [m for m in ALL_METHODS if m in set(df["method"])]

    per_path = os.path.join(OUTPUT_ROOT, "summary_per_model_dataset.csv")
    df["method"] = pd.Categorical(df["method"], categories=present, ordered=True)
    df.sort_values(["dataset", "model", "method"]).to_csv(per_path, index=False)
    print("wrote", per_path)

    # Percentage-point change vs Original for each (dataset, model).
    piv = df.pivot_table(index=["dataset", "model"], columns="method",
                         values=["precision", "error_rate", "composite_risk"],
                         observed=True)
    deltas = []
    for (dataset, model), _ in piv.iterrows():
        for method in present:
            row = {"dataset": dataset, "model": model, "method": method}
            for metric in ("precision", "error_rate", "composite_risk"):
                if (metric, method) not in piv.columns:
                    continue
                val = piv.loc[(dataset, model), (metric, method)]
                base = piv.loc[(dataset, model), (metric, "original")]
                if pd.isna(val):
                    continue
                row[metric] = round(val, 2)
                row[metric + "_delta"] = round(val - base, 2)
            deltas.append(row)
    ddf = pd.DataFrame(deltas)

    # Averaged across all (dataset, model) pairs, per method (paper's Table 1 style).
    avg = ddf.groupby("method").agg(
        precision=("precision", "mean"),
        precision_delta=("precision_delta", "mean"),
        error_rate=("error_rate", "mean"),
        error_rate_delta=("error_rate_delta", "mean"),
        composite_risk=("composite_risk", "mean"),
        composite_risk_delta=("composite_risk_delta", "mean"),
    ).reindex(present).round(2)
    avg_path = os.path.join(OUTPUT_ROOT, "summary_avg_by_method.csv")
    avg.to_csv(avg_path)
    print("wrote", avg_path)

    print("\n=== Averaged across all (dataset, model) pairs ===")
    for method in present:
        r = avg.loc[method]
        print(f"{METHOD_LABEL[method]:<22} "
              f"Prec {r['precision']:.2f} ({r['precision_delta']:+.2f})  "
              f"Err {r['error_rate']:.2f} ({r['error_rate_delta']:+.2f})  "
              f"Comp {r['composite_risk']:.2f} ({r['composite_risk_delta']:+.2f})")


if __name__ == "__main__":
    main()
