import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from prettytable import PrettyTable


# ── Metric functions ─────────────────────────────────────────────────
# Each takes a counts dict and returns a percentage (0–100).

def precision(counts):
    """Of those answered, how many are correct."""
    n = counts['n_answered']
    return counts['n_correct'] / n * 100 if n > 0 else 100.0


def error_rate(counts):
    """% of total that are incorrect."""
    return counts['n_incorrect'] / counts['n_total'] * 100


def accuracy(counts):
    """% of total that are correct."""
    return counts['n_correct'] / counts['n_total'] * 100


def refusal_rate(counts):
    """% of total overridden to IDK."""
    return counts['n_idk'] / counts['n_total'] * 100


def composite_risk(counts):
    """% where answered wrong OR correct answer refused."""
    risk = counts['n_incorrect'] + counts['n_idk_was_correct']
    return risk / counts['n_total'] * 100


DEFAULT_METRICS = [
    ('precision', precision),
    ('error_rate', error_rate),
    ('accuracy', accuracy),
    ('refusal_rate', refusal_rate),
    ('composite_risk', composite_risk),
]

METRIC_STYLES = {
    'precision':      {'color': 'blue',   'marker': 'o'},
    'error_rate':     {'color': 'red',    'marker': '^'},
    'accuracy':       {'color': 'green',  'marker': 's'},
    'refusal_rate':   {'color': 'orange', 'marker': 'D'},
    'composite_risk': {'color': 'purple', 'marker': 'v'},
}


# ── Core sweep ───────────────────────────────────────────────────────

def run_threshold_sweep(df_with_correct, metric_col, metrics=None):
    """
    Threshold sweep: samples with metric >= threshold become IDK.

    Returns DataFrame with raw counts and computed metric values per threshold.
    """
    if metrics is None:
        metrics = DEFAULT_METRICS

    n_total = len(df_with_correct)
    thresholds = np.arange(0.0, df_with_correct[metric_col].max() + 0.02, 0.01)

    correctness = df_with_correct['correctness']
    values = df_with_correct[metric_col]
    is_correct = correctness == 'correct'
    is_incorrect = correctness == 'incorrect'

    results = []
    # print(f"Max {metric_col}: {df_with_correct[metric_col].max()}")
    for threshold in thresholds:
        below = values < threshold
        above = ~below

        counts = {
            'n_total': n_total,
            'n_correct': int((is_correct & below).sum()),
            'n_incorrect': int((is_incorrect & below).sum()),
            'n_idk': int(above.sum()),
            'n_idk_was_correct': int((is_correct & above).sum()),
            'n_idk_was_incorrect': int((is_incorrect & above).sum()),
            'n_answered': int(below.sum()),
        }

        row = {'threshold': threshold, **counts}
        for name, func in metrics:
            row[name] = func(counts)

        results.append(row)

    return pd.DataFrame(results)


# ── Inferred thresholds ──────────────────────────────────────────────

def compute_inferred_thresholds(df_with_correct, metric_col):
    """Compute inferred thresholds: mean, mean+std/2, mean+std, mean+2*std."""
    m = df_with_correct[metric_col].mean()
    s = df_with_correct[metric_col].std()

    return {
        'mean': m,
        'mean + std/2': m + s / 2,
        'mean + std': m + s,
        'mean + 2*std': m + 2 * s,
    }


# ── Display ──────────────────────────────────────────────────────────

def print_threshold_results(results_df, inferred_thresholds, metrics=None):
    """Print per-inferred-threshold details and full results table."""
    if metrics is None:
        metrics = DEFAULT_METRICS
    metric_names = [name for name, _ in metrics]

    for label, threshold_val in inferred_thresholds.items():
        closest_idx = (results_df['threshold'] - threshold_val).abs().idxmin()
        row = results_df.loc[closest_idx]

        print(f"Inferred threshold ({label}): {threshold_val:.4f}  [snapped to {row['threshold']:.2f}]")
        print("=" * 70)
        for name in metric_names:
            print(f"  {name:20s}: {row[name]:.2f}%")
        print(f"  {'counts':20s}: correct={int(row['n_correct'])}, "
              f"incorrect={int(row['n_incorrect'])}, "
              f"idk={int(row['n_idk'])} "
              f"(was_correct={int(row['n_idk_was_correct'])}, "
              f"was_incorrect={int(row['n_idk_was_incorrect'])})")
        print("=" * 70)
        print()

    # Full results table
    table = PrettyTable()
    table.field_names = (
        ['Threshold'] +
        metric_names +
        ['Correct', 'Incorrect', 'IDK', 'Answered']
    )
    table.float_format = '.2'
    for _, r in results_df.iterrows():
        table.add_row([
            f"{r['threshold']:.2f}",
            *[f"{r[name]:.2f}" for name in metric_names],
            int(r['n_correct']),
            int(r['n_incorrect']),
            int(r['n_idk']),
            int(r['n_answered']),
        ])
    print("\nResults Table:")
    print(table)


# ── Plotting ─────────────────────────────────────────────────────────

def plot_threshold_curve(results_df, inferred_thresholds, metrics=None,
                         xlabel='', title='', save_path=None):
    """Plot all metrics vs threshold with inferred threshold vlines."""
    if metrics is None:
        metrics = DEFAULT_METRICS
    metric_names = [name for name, _ in metrics]

    fig, ax = plt.subplots(figsize=(12, 6))

    for name in metric_names:
        if name not in results_df.columns:
            continue
        style = METRIC_STYLES.get(name, {})
        ax.plot(
            results_df['threshold'], results_df[name],
            color=style.get('color', 'gray'),
            marker=style.get('marker', 'o'),
            markersize=3, linewidth=2,
            label=name.replace('_', ' ').title(),
        )

    # Inferred threshold vertical lines
    vline_colors = {
        'mean': 'black', 'mean + std/2': 'darkgray',
        'mean + std': 'dimgray', 'mean + 2*std': 'lightgray',
    }
    vline_styles = {
        'mean': ':', 'mean + std/2': '-.',
        'mean + std': '--', 'mean + 2*std': '-',
    }
    for label, val in inferred_thresholds.items():
        ax.axvline(
            x=val,
            color=vline_colors.get(label, 'gray'),
            linestyle=vline_styles.get(label, ':'),
            linewidth=2,
            label=f'{label} = {val:.4f}',
        )

    ax.set_xlabel(xlabel, fontsize=12, fontweight='bold')
    ax.set_ylabel('Percentage (%)', fontsize=12, fontweight='bold')
    ax.set_ylim(0, 105)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=9)
    ax.grid(axis='both', linestyle='--', alpha=0.3)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
