"""
Aggregate, programmatic estimators for the Hard Decision Layer (HDL).

Two complementary metrics, both computed from the per-layer rank trajectory of
'Option 1' (= the final layer's top-ranked token) across all samples in a cohort:

1. Max-drop HDL: argmax over layers L of (mean_rank[L-1] - mean_rank[L]).
   Reports the layer that produced the largest single-step reduction in mean
   Option-1 rank, plus the magnitude of that drop and the smallest contiguous
   layer window that contains 80% of the total positive drop (width).

2. Lock-in HDL: smallest layer L such that, for >= tau fraction of samples,
   Option 1 holds rank 1 continuously from L through the final layer.
   Reports L_50, L_95, and (L_95 - L_50) as a transition-band width.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from core.layer_ranking import get_layer_rankings_by_category


def _collect_option1_ranks(df_qtype):
    """
    Single pass over df_qtype. Returns (rank_matrix, layer_nums) where:
      - rank_matrix has shape (n_samples, n_layers) and entry [i, j] is the
        rank of Option 1 in sample i at layer_nums[j].
      - layer_nums is a 1-D array of layer indices (1-indexed, contiguous).
    """
    layer_nums = None
    rows = []
    for _, row in df_qtype.iterrows():
        sample_rankings = get_layer_rankings_by_category(row, by_correctness=False)
        opt1 = (
            sample_rankings[sample_rankings['category'] == 'Option 1']
            .sort_values('layer_num')
        )
        ln = opt1['layer_num'].to_numpy()
        rk = opt1['rank'].to_numpy()
        if layer_nums is None:
            layer_nums = ln
        rows.append(rk)
    if not rows:
        return np.empty((0, 0)), np.array([], dtype=int)
    return np.vstack(rows), layer_nums


def compute_aggregate_rank_curve(df_qtype):
    """Series indexed by layer_num -> mean rank of Option 1 across samples."""
    rank_matrix, layer_nums = _collect_option1_ranks(df_qtype)
    if rank_matrix.size == 0:
        return pd.Series(dtype=float)
    return pd.Series(rank_matrix.mean(axis=0), index=layer_nums)


def compute_lockin_curve(df_qtype):
    """
    Series indexed by layer_num -> fraction of samples for which Option 1 holds
    rank 1 continuously from this layer through the final layer.
    """
    rank_matrix, layer_nums = _collect_option1_ranks(df_qtype)
    if rank_matrix.size == 0:
        return pd.Series(dtype=float)
    return pd.Series(_lockin_fractions(rank_matrix), index=layer_nums)


def _lockin_fractions(rank_matrix):
    n_samples, n_layers = rank_matrix.shape
    locked = np.zeros((n_samples, n_layers), dtype=np.float64)
    for i in range(n_samples):
        ranks_i = rank_matrix[i]
        violations = np.where(ranks_i != 1)[0]
        if len(violations) == 0:
            locked[i, :] = 1.0
        else:
            latest = int(violations.max())
            if latest + 1 < n_layers:
                locked[i, latest + 1:] = 1.0
    return locked.mean(axis=0)


def _smallest_window_covering(values, fraction):
    """
    Smallest contiguous window over `values` (1-D, non-negative) whose sum
    is >= fraction * sum(values). Returns (start_idx, end_idx, width) on the
    array; or None if total is 0.
    """
    total = float(values.sum())
    if total <= 0:
        return None
    threshold = fraction * total
    n = len(values)
    best = None
    for start in range(n):
        running = 0.0
        for end in range(start, n):
            running += values[end]
            if running >= threshold:
                width = end - start + 1
                if best is None or width < best[2]:
                    best = (start, end, width)
                break
    return best


def find_hdl_max_drop(df_qtype, width_fraction=0.8):
    rank_matrix, layer_nums = _collect_option1_ranks(df_qtype)
    if rank_matrix.size == 0:
        return None

    mean_ranks = rank_matrix.mean(axis=0)
    drops = np.zeros_like(mean_ranks)
    drops[1:] = mean_ranks[:-1] - mean_ranks[1:]

    if len(drops) <= 1:
        max_idx = len(drops) - 1
    else:
        max_idx = int(np.argmax(drops[1:])) + 1

    rank_curve = pd.Series(mean_ranks, index=layer_nums)
    drop_curve = pd.Series(drops, index=layer_nums)

    positive_drops = np.maximum(drops, 0)
    window = _smallest_window_covering(positive_drops, width_fraction)
    if window is None:
        width = len(layer_nums)
        win_start = int(layer_nums[0])
        win_end = int(layer_nums[-1])
    else:
        s, e, width = window
        win_start = int(layer_nums[s])
        win_end = int(layer_nums[e])

    return {
        'hdl_layer': int(layer_nums[max_idx]),
        'drop_magnitude': float(drops[max_idx]),
        'total_positive_drop': float(positive_drops.sum()),
        'width_80': int(width),
        'width_80_start': win_start,
        'width_80_end': win_end,
        'width_fraction': float(width_fraction),
        'rank_curve': rank_curve,
        'drop_curve': drop_curve,
    }


def find_hdl_lockin(df_qtype, taus=(0.50, 0.95)):
    rank_matrix, layer_nums = _collect_option1_ranks(df_qtype)
    if rank_matrix.size == 0:
        return None

    fractions = _lockin_fractions(rank_matrix)
    lockin_curve = pd.Series(fractions, index=layer_nums)

    def first_layer_above(tau):
        idx = np.where(fractions >= tau)[0]
        return int(layer_nums[idx[0]]) if len(idx) else int(layer_nums[-1])

    l_lo = first_layer_above(taus[0])
    l_hi = first_layer_above(taus[1])

    return {
        'l_50': l_lo,
        'l_95': l_hi,
        'width': l_hi - l_lo,
        'lockin_curve': lockin_curve,
        'taus': tuple(float(t) for t in taus),
    }


def summarize_hdl(df_qtype, width_fraction=0.8, taus=(0.50, 0.95)):
    """
    Single-pass HDL summary. Returns a dict combining max-drop and lock-in
    metrics. All curves (Series) are included for downstream plotting.
    """
    rank_matrix, layer_nums = _collect_option1_ranks(df_qtype)
    if rank_matrix.size == 0:
        return None

    mean_ranks = rank_matrix.mean(axis=0)
    drops = np.zeros_like(mean_ranks)
    drops[1:] = mean_ranks[:-1] - mean_ranks[1:]

    if len(drops) <= 1:
        max_idx = len(drops) - 1
    else:
        max_idx = int(np.argmax(drops[1:])) + 1

    rank_curve = pd.Series(mean_ranks, index=layer_nums)
    drop_curve = pd.Series(drops, index=layer_nums)

    positive_drops = np.maximum(drops, 0)
    window = _smallest_window_covering(positive_drops, width_fraction)
    if window is None:
        width = len(layer_nums)
        win_start = int(layer_nums[0])
        win_end = int(layer_nums[-1])
    else:
        s, e, width = window
        win_start = int(layer_nums[s])
        win_end = int(layer_nums[e])

    fractions = _lockin_fractions(rank_matrix)
    lockin_curve = pd.Series(fractions, index=layer_nums)

    def first_layer_above(tau):
        idx = np.where(fractions >= tau)[0]
        return int(layer_nums[idx[0]]) if len(idx) else int(layer_nums[-1])

    l_lo = first_layer_above(taus[0])
    l_hi = first_layer_above(taus[1])

    return {
        'num_samples': int(rank_matrix.shape[0]),
        'num_layers': int(rank_matrix.shape[1]),
        'max_drop': {
            'hdl_layer': int(layer_nums[max_idx]),
            'drop_magnitude': float(drops[max_idx]),
            'total_positive_drop': float(positive_drops.sum()),
            'width_80': int(width),
            'width_80_start': win_start,
            'width_80_end': win_end,
            'width_fraction': float(width_fraction),
            'rank_curve': rank_curve,
            'drop_curve': drop_curve,
        },
        'lockin': {
            'l_50': l_lo,
            'l_95': l_hi,
            'width': l_hi - l_lo,
            'lockin_curve': lockin_curve,
            'taus': tuple(float(t) for t in taus),
        },
    }


def plot_hdl_diagnostic(summary, model_name, dataset_name, output_path,
                        hardcoded_hdl=None):
    """
    Three-panel diagnostic for one (model, dataset) cohort:
      1. Mean Option-1 rank curve, with HDL marker and 80%-drop band.
      2. Per-layer drop bars; HDL bar highlighted.
      3. Lock-in fraction curve with L_50 and L_95 markers.
    """
    md = summary['max_drop']
    lk = summary['lockin']
    rank_curve = md['rank_curve']
    drop_curve = md['drop_curve']
    lockin_curve = lk['lockin_curve']

    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True)

    ax = axes[0]
    ax.plot(rank_curve.index, rank_curve.values,
            color='#1f77b4', linewidth=2, label='Mean rank of Option 1')
    ax.axvspan(md['width_80_start'], md['width_80_end'],
               alpha=0.18, color='orange',
               label=f"{int(md['width_fraction']*100)}%-drop band "
                     f"(width={md['width_80']} layers)")
    ax.axvline(md['hdl_layer'], color='red', linewidth=2,
               label=f"HDL (max-drop) = {md['hdl_layer']}")
    if hardcoded_hdl is not None:
        ax.axvline(hardcoded_hdl, color='gray', linestyle='--', linewidth=1.5,
                   label=f'Hardcoded HDL = {hardcoded_hdl}')
    ax.invert_yaxis()
    ax.set_ylabel('Mean rank of Option 1\n(lower is better)')
    ax.set_title(f'{model_name} on {dataset_name}  '
                 f'(n={summary["num_samples"]} samples, '
                 f'{summary["num_layers"]} layers)')
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    layers = drop_curve.index.values
    drops = drop_curve.values
    colors = ['#d62728' if int(l) == md['hdl_layer'] else '#4c78a8'
              for l in layers]
    ax.bar(layers, drops, color=colors)
    ax.axhline(0, color='black', linewidth=0.7)
    ax.set_ylabel('Δ rank\n(prev − current)')
    ax.set_title(f"Per-layer rank drop  "
                 f"(max = {md['drop_magnitude']:.3f} at layer "
                 f"{md['hdl_layer']}, total positive = "
                 f"{md['total_positive_drop']:.2f})")
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.plot(lockin_curve.index, lockin_curve.values,
            color='#2ca02c', linewidth=2,
            label='Fraction of samples with sustained rank-1')
    ax.axhline(0.50, color='gray', linestyle=':', alpha=0.6)
    ax.axhline(0.95, color='gray', linestyle=':', alpha=0.6)
    ax.axvline(lk['l_50'], color='orange', linestyle='--',
               label=f"L_50 = {lk['l_50']}")
    ax.axvline(lk['l_95'], color='red', linestyle='--',
               label=f"L_95 = {lk['l_95']}")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel('Layer')
    ax.set_ylabel('Lock-in fraction')
    ax.set_title(f"Sustained rank-1 lock-in  "
                 f"(transition width = {lk['width']} layers: "
                 f"{lk['l_50']} → {lk['l_95']})")
    ax.legend(loc='best', fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=120, bbox_inches='tight')
    plt.close(fig)
