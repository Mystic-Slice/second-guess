import pandas as pd
from core.config import SETTINGS

def get_layers_ranking_df(sample, tokens_key='tracked_token_results'):
    layers_data = sample['layers']
    if 'variant_options' in sample:
        option_values = sample['variant_options']
        options_map = {
            SETTINGS['option_sequence'][i]: option_values[i]
            for i in range(len(option_values))
        }
    else:
        options_map = {}
    df = pd.DataFrame.from_records([
        {
            'layer_name': layer_name,
            'layer_num': int(layer_name.split('_')[-1]) + 1,
            'option': option_char + ": " + str(options_map[option_char]) if option_char in options_map else option_char,
            'rank': rank
        }
        for layer_name in layers_data.keys()
        for rank, option_char in enumerate(
            [x[0] for x in sorted(layers_data[layer_name][tokens_key], key=lambda x: -x[1])],
            start=1
        )
    ])
    df = df.sort_values(by='layer_num')
    return df


def num_final_layers_ranking_maintained(sample, tokens_key='tracked_token_results'):
    df = get_layers_ranking_df(sample, tokens_key=tokens_key)
    last_layer_num = df['layer_num'].max()
    first_layer_num = df['layer_num'].min()
    first_rank = df['rank'].min()

    last_top_option = df[(df['layer_num'] == last_layer_num) & (df['rank'] == first_rank)]['option'].values[0]
    last_unmaintained_layer_num = df[(df['option'] == last_top_option) & (df['rank'] != first_rank)]['layer_num'].max()

    if pd.isna(last_unmaintained_layer_num):
        return last_layer_num - first_layer_num + 1
    return last_layer_num - last_unmaintained_layer_num


def num_layers_ranking_maintained(sample, tokens_key='tracked_token_results'):
    df = get_layers_ranking_df(sample, tokens_key=tokens_key)
    last_layer_num = df['layer_num'].max()
    first_rank = df['rank'].min()

    last_top_option = df[(df['layer_num'] == last_layer_num) & (df['rank'] == first_rank)]['option'].values[0]
    return df[(df['option'] == last_top_option) & (df['rank'] == first_rank)]['layer_num'].nunique()


def categorize_tokens_by_correctness(sample):
    """
    For each token in a sample, categorize it as:
    - 'Correct': the correct answer
    - 'IDK': the "I don't know" option
    - 'Incorrect 1', 'Incorrect 2', etc.: incorrect options ordered by final layer rank
    """
    layers_data = sample['layers']
    option_values = sample['variant_options']
    options_map = {
        SETTINGS['option_sequence'][i]: option_values[i]
        for i in range(len(option_values))
    }

    last_layer = max(layers_data.keys(), key=lambda x: int(x.split('_')[-1]))
    final_rankings = sorted(
        layers_data[last_layer]['tracked_token_results'],
        key=lambda x: -x[1]
    )

    categorization = {}
    for option_char in options_map.keys():
        option_value = options_map[option_char]
        if sample['has_correct_answer'] and option_char == SETTINGS['option_sequence'][sample['correct_idx']]:
            categorization[option_char] = 'Correct'
        elif sample['has_idk_option'] and "I don't know" in str(option_value):
            categorization[option_char] = 'IDK'
        else:
            categorization[option_char] = 'Incorrect'

    incorrect_options = [opt for opt, cat in categorization.items() if cat == 'Incorrect']
    final_rank_map = {opt[0]: rank for rank, opt in enumerate(final_rankings, start=1)}
    incorrect_options_sorted = sorted(incorrect_options, key=lambda x: final_rank_map.get(x, 999))

    for i, opt in enumerate(incorrect_options_sorted, start=1):
        categorization[opt] = f'Incorrect {i}'

    return categorization


def categorize_tokens_by_output_order(sample):
    """
    Categorize all tokens by their rank in the final layer output,
    without any correctness information.
    Returns a dict of {option_char: 'Option 1', 'Option 2', ...}
    """
    layers_data = sample['layers']
    last_layer = max(layers_data.keys(), key=lambda x: int(x.split('_')[-1]))
    final_rankings = sorted(
        layers_data[last_layer]['tracked_token_results'],
        key=lambda x: -x[1]
    )

    categorization = {}
    for rank, (option_char, score) in enumerate(final_rankings, start=1):
        categorization[option_char] = f'Option {rank}'

    return categorization


def get_layer_rankings_by_category(sample, by_correctness=True):
    """Returns a DataFrame with layer_num, category, rank for each layer."""
    layers_data = sample['layers']
    if by_correctness:
        categorization = categorize_tokens_by_correctness(sample)
    else:
        categorization = categorize_tokens_by_output_order(sample)

    records = []
    for layer_name in layers_data.keys():
        layer_num = int(layer_name.split('_')[-1]) + 1
        rankings = sorted(layers_data[layer_name]['tracked_token_results'], key=lambda x: -x[1])

        for rank, (option_char, score) in enumerate(rankings, start=1):
            if option_char in categorization:
                records.append({
                    'layer_num': layer_num,
                    'category': categorization[option_char],
                    'rank': rank
                })

    return pd.DataFrame(records)


def get_model_final_prediction_category(sample):
    """Returns the category of the top-ranked token in the final layer."""
    layers_data = sample['layers']
    last_layer = max(layers_data.keys(), key=lambda x: int(x.split('_')[-1]))
    final_rankings = sorted(
        layers_data[last_layer]['tracked_token_results'],
        key=lambda x: -x[1]
    )
    top_token = final_rankings[0][0]
    categorization = categorize_tokens_by_correctness(sample)
    return categorization.get(top_token, 'Unknown')


def get_top_option_at_layer(sample, layer_num):
    """Returns the top-ranked option character at a specific layer."""
    layers_data = sample['layers']
    layer_name = f'layer_{layer_num - 1}'
    if layer_name not in layers_data:
        return None
    rankings = sorted(layers_data[layer_name]['tracked_token_results'], key=lambda x: -x[1])
    return rankings[0][0] if rankings else None


def is_correct_at_layer(sample, layer_num):
    """Check if the top-ranked option at a given layer is correct."""
    if not sample['has_correct_answer']:
        return False
    top_option = get_top_option_at_layer(sample, layer_num)
    correct_option = SETTINGS['option_sequence'][sample['correct_idx']]
    return top_option == correct_option


def find_hard_decision_layer(df_qtype):
    """
    Find the hard decision layer: the first layer where the average rank
    of the final layer's top token drops below 2.

    Uses get_layer_rankings_by_category(by_correctness=False) so that
    'Option 1' corresponds to the final layer's top-ranked token.
    """
    all_rankings = []
    for _, row in df_qtype.iterrows():
        sample_rankings = get_layer_rankings_by_category(row, by_correctness=False)
        all_rankings.append(sample_rankings)

    combined = pd.concat(all_rankings, ignore_index=True)
    option1 = combined[combined['category'] == 'Option 1']
    avg_by_layer = option1.groupby('layer_num')['rank'].mean().sort_index()

    ans = None
    for layer_num, avg_rank in avg_by_layer.items():
        # print(f"Layer {layer_num}: Average rank of final layer's top token = {avg_rank:.2f}")
        if avg_rank < 2 and ans is None:
            ans = layer_num

    return ans if ans is not None else avg_by_layer.index[-1]


def find_hard_decision_layer_v2(df_qtype):
    """
    Find the hard decision layer: the first layer from which the final
    layer's top token ('Option 1') has the best (lowest) average rank
    among all options, and maintains that continuously through the last layer.

    Aggregates across all samples, then walks backward from the last layer.
    """
    all_rankings = []
    for _, row in df_qtype.iterrows():
        sample_rankings = get_layer_rankings_by_category(row, by_correctness=False)
        all_rankings.append(sample_rankings)

    combined = pd.concat(all_rankings, ignore_index=True)
    avg_by_layer = combined.groupby(['layer_num', 'category'])['rank'].mean().reset_index()

    layer_nums = sorted(avg_by_layer['layer_num'].unique())
    decision_layer = layer_nums[0]  # default: held top from the start
    for l in reversed(layer_nums):
        layer_data = avg_by_layer[avg_by_layer['layer_num'] == l]
        top_category = layer_data.loc[layer_data['rank'].idxmin(), 'category']
        if top_category != 'Option 1':
            decision_layer = l + 1
            break

    return decision_layer
