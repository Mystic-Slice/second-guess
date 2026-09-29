import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import prettytable as pt

from core.entropy import get_tracked_token_entropy_per_layer


def build_entropy_merged_df(dfs_dict, entropy_col):
    """
    Build a merged DataFrame with question_id and entropy per question type.

    Parameters:
        dfs_dict: dict mapping label (str) -> DataFrame with 'question_id', entropy_col, 'correctness'
                  e.g. {'Correct': df_c, 'CorrectIDK': df_ci, 'CorrectIDKExtra': df_cie}
        entropy_col: str, column name for entropy values (e.g. 'mean_entropy_last_n')

    Returns:
        entropy_merged: DataFrame with columns question_id, one column per label,
                        and correctness_<label> for each label
    """
    renamed_dfs = []
    for label, df in dfs_dict.items():
        temp = df[['question_id', entropy_col, 'correctness']].copy()
        temp = temp.rename(columns={
            entropy_col: label,
            'correctness': f'correctness_{label}'
        })
        renamed_dfs.append(temp)

    entropy_merged = renamed_dfs[0]
    for temp in renamed_dfs[1:]:
        entropy_merged = entropy_merged.merge(temp, on='question_id', how='outer')

    entropy_merged = entropy_merged.sort_values('question_id').reset_index(drop=True)
    return entropy_merged


def plot_grouped_entropy_bar(entropy_merged, last_n, model_chosen, dataset_chosen, output_folder):
    """Plot grouped bar chart of entropy by question type."""
    # qtypes = ['Correct', 'CorrectIDK', 'CorrectIDKExtra']
    qtypes = [col for col in entropy_merged.columns if 'correctness_' not in col and col != 'question_id']
    n_questions = len(entropy_merged)
    fig, ax = plt.subplots(figsize=(max(14, n_questions * 0.5), 7))

    x = np.arange(n_questions)
    width = 0.25
    qtype_colors = {'Correct': 'red', 'CorrectIDK': 'yellow', 'CorrectIDKExtra': 'green'}

    for i, qtype in enumerate(qtypes):
        values = entropy_merged[qtype].values
        ax.bar(x + i * width, values, width, label=qtype, color=qtype_colors[qtype], alpha=0.8)

    ax.set_xlabel('Question ID', fontsize=12, fontweight='bold')
    ax.set_ylabel(f'Mean Entropy (Last {last_n} Layers)', fontsize=12, fontweight='bold')
    ax.set_title(f'Mean Tracked Token Entropy (Last {last_n} Layers) by Question Type\n{model_chosen.upper()} on {dataset_chosen.upper()}',
                 fontsize=14, fontweight='bold')

    if n_questions <= 50:
        ax.set_xticks(x + width)
        ax.set_xticklabels(entropy_merged['question_id'].values, rotation=90, fontsize=8)
    else:
        step = max(1, n_questions // 30)
        ax.set_xticks(x[::step] + width)
        ax.set_xticklabels(entropy_merged['question_id'].values[::step], rotation=90, fontsize=8)

    ax.legend(title='Question Type', fontsize=10)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()

    os.makedirs(f'{output_folder}/entropy_comparison', exist_ok=True)
    plt.savefig(f'{output_folder}/entropy_comparison/mean_entropy_last{last_n}_grouped_bar.png',
                dpi=150, bbox_inches='tight')
    plt.show()

    # Print summary
    summary_table = pt.PrettyTable()
    summary_table.field_names = ['Question Type', 'Mean Entropy ± Std', 'Num Questions']
    for qtype in qtypes:
        vals = entropy_merged[qtype].dropna()
        summary_table.add_row([qtype, f'{vals.mean():.4f} ± {vals.std():.4f}', len(vals)])
    print(summary_table)


def plot_grouped_entropy_bar_by_correctness(entropy_merged, last_n, model_chosen, dataset_chosen, output_folder):
    """Plot grouped bar chart of entropy by question type, split by df_c correctness."""
    qtypes = [col for col in entropy_merged.columns if 'correctness_' not in col and col != 'question_id']
    correctness_groups = ['correct', 'incorrect']
    n_questions = len(entropy_merged)
    fig, axes = plt.subplots(1, 2, figsize=(max(14, n_questions * 0.3), 7), sharey=True)

    qtype_colors = {'Correct': 'red', 'CorrectIDK': 'yellow', 'CorrectIDKExtra': 'green'}
    width = 0.25

    for ax, corr_val in zip(axes, correctness_groups):
        subset = entropy_merged[entropy_merged['correctness_Correct'] == corr_val].reset_index(drop=True)
        n_q = len(subset)
        x = np.arange(n_q)

        for i, qtype in enumerate(qtypes):
            values = subset[qtype].values
            ax.bar(x + i * width, values, width, label=qtype, color=qtype_colors[qtype], alpha=0.8)

        ax.set_xlabel('Question ID', fontsize=12, fontweight='bold')
        ax.set_ylabel(f'Mean Entropy (Last {last_n} Layers)', fontsize=12, fontweight='bold')
        ax.set_title(f'df_c Correctness: {corr_val} (n={n_q})', fontsize=13, fontweight='bold')

        if n_q <= 50:
            ax.set_xticks(x + width)
            ax.set_xticklabels(subset['question_id'].values, rotation=90, fontsize=8)
        else:
            step = max(1, n_q // 30)
            ax.set_xticks(x[::step] + width)
            ax.set_xticklabels(subset['question_id'].values[::step], rotation=90, fontsize=8)

        ax.legend(title='Question Type', fontsize=9)
        ax.grid(axis='y', linestyle='--', alpha=0.5)

    fig.suptitle(f'Mean Tracked Token Entropy (Last {last_n} Layers) by Question Type\nSplit by df_c Correctness — {model_chosen.upper()} on {dataset_chosen.upper()}',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()

    os.makedirs(f'{output_folder}/entropy_comparison', exist_ok=True)
    plt.savefig(f'{output_folder}/entropy_comparison/mean_entropy_last{last_n}_grouped_bar_by_correctness.png',
                dpi=150, bbox_inches='tight')
    plt.show()

    # Print summary
    for corr_val in correctness_groups:
        subset = entropy_merged[entropy_merged['correctness_Correct'] == corr_val]
        summary_table = pt.PrettyTable()
        summary_table.field_names = ['Question Type', 'Mean Entropy ± Std', 'Num Questions']
        for qtype in qtypes:
            vals = subset[qtype].dropna()
            summary_table.add_row([qtype, f'{vals.mean():.4f} ± {vals.std():.4f}', len(vals)])
        print(f"\ndf_c correctness = {corr_val}:")
        print(summary_table)


def plot_pairwise_confusion_matrix(entropy_merged, qtypes, title, save_path,
                                   correctness_groups=None):
    """
    Plot pairwise confusion matrix heatmaps: for each pair of qtypes,
    count how many questions have higher entropy in the row type than the column type.
    """
    if correctness_groups is None:
        correctness_groups = ['correct', 'incorrect']

    fig, axes = plt.subplots(1, len(correctness_groups), figsize=(7 * len(correctness_groups), 5))
    if len(correctness_groups) == 1:
        axes = [axes]

    for ax, corr_val in zip(axes, correctness_groups):
        subset = entropy_merged[entropy_merged['correctness_Correct'] == corr_val].dropna(subset=qtypes)
        n_q = len(subset)

        matrix = np.zeros((len(qtypes), len(qtypes)), dtype=int)
        ties = np.zeros((len(qtypes), len(qtypes)), dtype=int)

        for i, qt_row in enumerate(qtypes):
            for j, qt_col in enumerate(qtypes):
                if i == j:
                    matrix[i, j] = n_q
                else:
                    matrix[i, j] = int((subset[qt_row] > subset[qt_col]).sum())
                    ties[i, j] = int((subset[qt_row] == subset[qt_col]).sum())

        im = ax.imshow(matrix, cmap='YlOrRd', vmin=0, vmax=n_q)

        for i in range(len(qtypes)):
            for j in range(len(qtypes)):
                if i == j:
                    text = f'n={n_q}'
                    color = 'gray'
                else:
                    tie_str = f'\n(ties: {ties[i, j]})' if ties[i, j] > 0 else ''
                    text = f'{matrix[i, j]}/{n_q}{tie_str}'
                    color = 'white' if matrix[i, j] > n_q * 0.6 else 'black'
                ax.text(j, i, text, ha='center', va='center', fontsize=11, fontweight='bold', color=color)

        ax.set_xticks(range(len(qtypes)))
        ax.set_xticklabels(qtypes, fontsize=10, fontweight='bold')
        ax.set_yticks(range(len(qtypes)))
        ax.set_yticklabels(qtypes, fontsize=10, fontweight='bold')
        ax.set_xlabel('Column (lower entropy)', fontsize=11, fontweight='bold')
        ax.set_ylabel('Row (higher entropy)', fontsize=11, fontweight='bold')
        ax.set_title(f'df_c Correctness: {corr_val} (n={n_q})', fontsize=12, fontweight='bold')
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='Count')

    fig.suptitle(title, fontsize=13, fontweight='bold', y=1.05)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def print_pairwise_summary(entropy_merged, qtypes, correctness_groups=None):
    """Print summary tables for pairwise comparisons."""
    if correctness_groups is None:
        correctness_groups = ['correct', 'incorrect']

    for corr_val in correctness_groups:
        subset = entropy_merged[entropy_merged['correctness_Correct'] == corr_val].dropna(subset=qtypes)
        n_q = len(subset)
        summary_table = pt.PrettyTable()
        summary_table.field_names = ['Row > Column'] + qtypes
        for i, qt_row in enumerate(qtypes):
            row_vals = []
            for j, qt_col in enumerate(qtypes):
                if i == j:
                    row_vals.append('—')
                else:
                    count = int((subset[qt_row] > subset[qt_col]).sum())
                    tie_count = int((subset[qt_row] == subset[qt_col]).sum())
                    row_vals.append(f'{count}/{n_q} (ties: {tie_count})')
            summary_table.add_row([qt_row] + row_vals)
        print(f"\ndf_c correctness = {corr_val} (n={n_q}):")
        print(summary_table)
