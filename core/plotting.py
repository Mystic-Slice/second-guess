import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.ticker import MultipleLocator
import seaborn as sns
import prettytable as pt

from core.layer_ranking import (
    get_layers_ranking_df,
    get_layer_rankings_by_category,
    get_model_final_prediction_category,
    is_correct_at_layer,
)
from core.config import CATEGORY_COLORS, OUTPUT_ORDER_COLORS, SETTINGS


def plot_ranking_by_layer(sample, tokens_key='tracked_token_results', legend=True, markers_right=True):
    layers_data = sample['layers']
    n_options = len(layers_data[next(iter(layers_data))][tokens_key])

    option_values = sample['variant_options']
    options_map = {
        SETTINGS['option_sequence'][i]: option_values[i]
        for i in range(len(option_values))
    }

    df = get_layers_ranking_df(sample, tokens_key=tokens_key)

    def line_color(option_desc):
        option_char = option_desc.split(":")[0]
        if option_char not in options_map:
            selected_colours = [x for x in mcolors.BASE_COLORS.keys() if x not in 'rgb']
            return random.choice(selected_colours)
        if option_char == SETTINGS['option_sequence'][sample['correct_idx']]:
            return 'green'
        elif "I don't know" in option_desc:
            return 'blue'
        else:
            return 'red'

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_ylim(0.5, n_options + 0.5)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_locator(MultipleLocator(1))

    for name, group in df.groupby("option"):
        name = name.replace("$", "\$").replace("\n", "\\n")[:110] + "..." if len(name) > 110 else name
        ax.plot("layer_num", "rank", "o-", data=group, mfc="w", label=name, linewidth=2, color=line_color(name))

    if markers_right:
        max_layer = df['layer_num'].max()
        final_positions = df[df['layer_num'] == max_layer]
        sec_ax = ax.secondary_yaxis("right")
        sec_ax.set_yticks(final_positions['rank'])
        sec_ax.set_yticklabels(
            [x.split(":")[0].strip() for x in final_positions.sort_values('rank')['option']],
            fontsize=10, fontweight='bold'
        )

    ax.invert_yaxis()
    ax.set(xlabel="Layer Number", ylabel="Rank", title="Token Ranking Evolution by Layer")
    ax.grid(axis="x", linestyle='--', alpha=0.7)

    if legend:
        ax.legend(title="Tokens", loc='lower right', bbox_to_anchor=(1.02, 1))

    plt.tight_layout()
    plt.close(fig)
    return fig


def plot_overall_aggregate(df_qtype, qtype_name, output_folder, by_correctness=True):
    """Create the overall aggregate plot (not split by prediction) for a QType."""
    all_rankings = []
    for idx, row in df_qtype.iterrows():
        sample_rankings = get_layer_rankings_by_category(row, by_correctness=by_correctness)
        sample_rankings['sample_idx'] = idx
        all_rankings.append(sample_rankings)

    combined_df = pd.concat(all_rankings, ignore_index=True)
    stats = combined_df.groupby(['layer_num', 'category'])['rank'].agg(['mean', 'std']).reset_index()

    fig, ax = plt.subplots(figsize=(12, 8))

    if by_correctness:
        color_map = CATEGORY_COLORS
        categories = sorted(stats['category'].unique(),
                            key=lambda x: (x != 'Correct', x != 'IDK', x))
        legend_title = 'Token Category'
        title_label = 'by Correctness'
        filename = 'aggregate_overall.png'
    else:
        color_map = OUTPUT_ORDER_COLORS
        categories = sorted(stats['category'].unique(),
                            key=lambda x: int(x.split()[-1]))
        legend_title = 'Final Layer Rank'
        title_label = 'by Output Order'
        filename = 'aggregate_overall_by_output_order.png'

    for category in categories:
        cat_data = stats[stats['category'] == category].sort_values('layer_num')
        color = color_map.get(category, 'gray')
        ax.plot(cat_data['layer_num'], cat_data['mean'],
                label=category, color=color, linewidth=2.5, marker='o', markersize=5)
        ax.fill_between(cat_data['layer_num'],
                        cat_data['mean'] - cat_data['std'],
                        cat_data['mean'] + cat_data['std'],
                        color=color, alpha=0.2)

    ax.set_xlabel('Layer Number', fontsize=13, fontweight='bold')
    ax.set_ylabel('Average Rank', fontsize=13, fontweight='bold')
    ax.set_title(f'Average Token Rankings {title_label}',
                 fontsize=15, fontweight='bold', pad=20)
    ax.invert_yaxis()
    ax.grid(axis='both', linestyle='--', alpha=0.3)
    ax.legend(title=legend_title, loc='best', fontsize=11, title_fontsize=12)
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.yaxis.set_major_locator(MultipleLocator(1))

    plt.tight_layout()
    qtype_folder = f'{output_folder}/{qtype_name}'
    os.makedirs(qtype_folder, exist_ok=True)
    plt.savefig(f'{qtype_folder}/{filename}', dpi=150)
    # plt.close(fig)
    return fig


def plot_aggregate_by_prediction_split(df_qtype, qtype_name, output_folder):
    """Create subplots for each QType split by the model's final prediction."""
    df_qtype = df_qtype.copy()
    df_qtype['prediction_category'] = df_qtype.apply(get_model_final_prediction_category, axis=1)

    prediction_categories = df_qtype['prediction_category'].unique()
    n_categories = len(prediction_categories)
    if n_categories == 0:
        print(f"No data for {qtype_name}")
        return

    n_cols = min(2, n_categories)
    n_rows = (n_categories + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12 * n_cols, 8 * n_rows))
    if n_categories == 1:
        axes = [axes]
    else:
        axes = axes.flatten() if n_categories > 1 else [axes]

    prediction_categories = sorted(prediction_categories,
                                   key=lambda x: (x != 'Correct', x != 'IDK', x))

    for idx, pred_cat in enumerate(prediction_categories):
        ax = axes[idx]
        df_pred = df_qtype[df_qtype['prediction_category'] == pred_cat]
        n_samples = len(df_pred)

        all_rankings = []
        for _, row in df_pred.iterrows():
            sample_rankings = get_layer_rankings_by_category(row)
            all_rankings.append(sample_rankings)

        if not all_rankings:
            ax.text(0.5, 0.5, f'No data for prediction: {pred_cat}',
                    ha='center', va='center', transform=ax.transAxes, fontsize=12)
            ax.set_title(f'Prediction: {pred_cat} (n=0)', fontsize=13, fontweight='bold')
            continue

        combined_df = pd.concat(all_rankings, ignore_index=True)
        stats = combined_df.groupby(['layer_num', 'category'])['rank'].agg(['mean', 'std']).reset_index()
        categories = sorted(stats['category'].unique(),
                            key=lambda x: (x != 'Correct', x != 'IDK', x))

        for category in categories:
            cat_data = stats[stats['category'] == category].sort_values('layer_num')
            color = CATEGORY_COLORS.get(category, 'gray')
            ax.plot(cat_data['layer_num'], cat_data['mean'],
                    label=category, color=color, linewidth=2.5, marker='o', markersize=5)
            ax.fill_between(cat_data['layer_num'],
                            cat_data['mean'] - cat_data['std'],
                            cat_data['mean'] + cat_data['std'],
                            color=color, alpha=0.2)

        ax.set_xlabel('Layer Number', fontsize=12, fontweight='bold')
        ax.set_ylabel('Average Rank', fontsize=12, fontweight='bold')
        ax.set_title(f'Prediction: {pred_cat} (n={n_samples})',
                     fontsize=13, fontweight='bold', pad=15)
        ax.invert_yaxis()
        ax.grid(axis='both', linestyle='--', alpha=0.3)
        ax.legend(title='Token Category', loc='best', fontsize=10, title_fontsize=11)
        ax.xaxis.set_major_locator(MultipleLocator(1))
        ax.yaxis.set_major_locator(MultipleLocator(1))

    for idx in range(len(prediction_categories), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(f'Average Rankings by Correctness - {qtype_name}\n(Split by Model Final Prediction)',
                 fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()

    qtype_folder = f'{output_folder}/{qtype_name}'
    os.makedirs(qtype_folder, exist_ok=True)
    plt.savefig(f'{qtype_folder}/aggregate_by_prediction.png', dpi=150, bbox_inches='tight')
    # plt.close(fig)
    return fig


def plot_accuracy_by_layer(df, num_layers, model_chosen, dataset_chosen, output_folder):
    """Plot accuracy at each layer as a bar chart."""
    layer_accuracies = []
    df_with_correct = df[df['has_correct_answer'] == True]

    num_options = len(df['variant_options'].iloc[0]) if not df.empty else 0
    if num_options == 0:
        print("No variant options found in the data.")
        return

    for layer_num in range(1, num_layers + 1):
        correct_count = df_with_correct.apply(lambda row: is_correct_at_layer(row, layer_num), axis=1).sum()
        accuracy = correct_count / len(df_with_correct) * 100
        layer_accuracies.append(accuracy)

    final_accuracy = (df_with_correct['correctness'] == 'correct').mean() * 100

    fig, ax = plt.subplots(figsize=(14, 6))
    x = list(range(1, num_layers + 1))
    bars = ax.bar(x, layer_accuracies, color='steelblue', alpha=0.7, label='Layer Accuracy')
    bars[-1].set_color('green')
    bars[-1].set_alpha(0.9)
    ax.axhline(y=final_accuracy, color='red', linestyle='--', linewidth=2,
               label=f'Final Output Accuracy: {final_accuracy:.2f}%')
    ax.axhline(y=(100 / num_options), color='magenta', linestyle='--', linewidth=2, label='Random Chance')

    ax.set_xlabel('Layer Number', fontsize=12, fontweight='bold')
    ax.set_ylabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax.set_title(f'Accuracy by Layer',
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x[::2])
    ax.set_xlim(0.5, num_layers + 0.5)
    ax.set_ylim(0, 100)
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(axis='y', linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.savefig(f'{output_folder}/accuracy_by_layer.png', dpi=150)
    # plt.show()

    print(f"\nAccuracy Summary:")
    print(f"  First Layer Accuracy: {layer_accuracies[0]:.2f}%")
    print(f"  Final Layer Accuracy: {layer_accuracies[-1]:.2f}%")
    print(f"  Final Output Accuracy: {final_accuracy:.2f}%")


def plot_accuracy_by_layer_per_qtype(qtype_dfs, qtype_names, num_layers, model_chosen, dataset_chosen, output_folder):
    """Plot accuracy by layer for each question type in subplots."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), sharex=True, sharey=True)

    for ax, df_qtype, qtype_name in zip(axes.flatten(), qtype_dfs, qtype_names):
        df_qtype_with_correct = df_qtype[df_qtype['has_correct_answer'] == True]

        if df_qtype_with_correct.empty:
            ax.text(0.5, 0.5, f'No samples with correct answer',
                    ha='center', va='center', transform=ax.transAxes, fontsize=12)
            ax.set_title(f'{qtype_name}', fontsize=13, fontweight='bold')
            continue

        layer_accuracies_qtype = []
        for layer_num in range(1, num_layers + 1):
            correct_count = df_qtype_with_correct.apply(
                lambda row: is_correct_at_layer(row, layer_num), axis=1
            ).sum()
            accuracy = correct_count / len(df_qtype_with_correct) * 100
            layer_accuracies_qtype.append(accuracy)

        final_accuracy_qtype = (df_qtype_with_correct['correctness'] == 'correct').mean() * 100

        x = list(range(1, num_layers + 1))
        bars = ax.bar(x, layer_accuracies_qtype, color='steelblue', alpha=0.7)
        bars[-1].set_color('green')
        bars[-1].set_alpha(0.9)
        ax.axhline(y=final_accuracy_qtype, color='red', linestyle='--', linewidth=2,
                   label=f'Final: {final_accuracy_qtype:.1f}%')

        ax.set_title(f'{qtype_name} (n={len(df_qtype_with_correct)})', fontsize=13, fontweight='bold')
        ax.set_xlabel('Layer Number', fontsize=11)
        ax.set_ylabel('Accuracy (%)', fontsize=11)
        ax.set_xticks(x[::4])
        ax.set_xlim(0.5, num_layers + 0.5)
        ax.set_ylim(0, 100)
        ax.legend(loc='lower right', fontsize=9)
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        ax.tick_params(labelleft=True)

    fig.suptitle(f'Model Accuracy by Layer per Question Type',
                 fontsize=15, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(f'{output_folder}/accuracy_by_layer_per_qtype.png', dpi=150, bbox_inches='tight')
    # plt.show()


def plot_density_by_correctness(df, x_col, correctness_values, colors, title, xlabel):
    """Generic KDE density plot split by correctness."""
    fig, ax = plt.subplots(figsize=(10, 6))

    for correctness_val in correctness_values:
        subset = df[df['correctness'] == correctness_val]
        if len(subset) > 1:
            sns.kdeplot(data=subset, x=x_col,
                        label=f'{correctness_val} (n={len(subset)})',
                        color=colors[correctness_val], ax=ax, fill=True, alpha=0.3)
        elif len(subset) == 1:
            ax.axvline(subset[x_col].values[0],
                       color=colors[correctness_val], linestyle='--',
                       label=f'{correctness_val} (n={len(subset)})')

    ax.set_xlabel(xlabel, fontsize=12, fontweight='bold')
    ax.set_ylabel('Density', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(title='Correctness', fontsize=11)
    ax.grid(axis='both', linestyle='--', alpha=0.3)

    plt.tight_layout()
    # plt.show()
    return fig


def print_summary_stats(df, x_col, correctness_values):
    """Generic summary table for a metric split by correctness."""
    summary = pt.PrettyTable()
    summary.field_names = ['Correctness', 'Mean ± Std', 'Median', 'N']
    for corr in correctness_values:
        subset = df[df['correctness'] == corr][x_col]
        if not subset.empty:
            summary.add_row([corr, f'{subset.mean():.4f} ± {subset.std():.4f}',
                             f'{subset.median():.4f}', len(subset)])
    # Add row for all samples
    all_subset = df[x_col]
    if not all_subset.empty:
        summary.add_row(['Total', f'{all_subset.mean():.4f} ± {all_subset.std():.4f}',
                        f'{all_subset.median():.4f}', len(all_subset)])
    print(summary)
