import numpy as np
from scipy.stats import entropy as scipy_entropy


def get_tracked_token_entropy_per_layer(sample, tokens_key='tracked_token_results'):
    """
    For each layer, compute the entropy of the tracked token scores (after softmax normalization).
    Returns a dict of {layer_num: entropy}
    """
    layers_data = sample['layers']
    entropies = {}
    for layer_name, layer_info in layers_data.items():
        layer_num = int(layer_name.split('_')[-1]) + 1
        scores = [score for _, score in layer_info[tokens_key]]
        scores_arr = np.array(scores, dtype=np.float64)
        scores_arr = scores_arr - scores_arr.max()  # numerical stability
        exp_scores = np.exp(scores_arr)
        probs = exp_scores / exp_scores.sum()
        ent = scipy_entropy(probs)
        entropies[layer_num] = ent
    return entropies

def get_tracked_token_top_score_per_layer(sample, tokens_key='tracked_token_results'):
    """
    For each layer, get the top token score (after softmax normalization).
    Returns a dict of {layer_num: top_token_score}
    """
    layers_data = sample['layers']
    top_scores = {}
    for layer_name, layer_info in layers_data.items():
        layer_num = int(layer_name.split('_')[-1]) + 1
        scores = [score for _, score in layer_info[tokens_key]]
        scores_arr = np.array(scores, dtype=np.float64)
        scores_arr = scores_arr - scores_arr.max()  # numerical stability
        exp_scores = np.exp(scores_arr)
        probs = exp_scores / exp_scores.sum()
        top_scores[layer_num] = max(probs) 
    return top_scores


def entropy_of_entropies(layer_entropies_dict, layers_list):
    """Compute the entropy of the entropy values over specified layers."""
    ent_values = np.array([layer_entropies_dict[l] for l in layers_list])
    eps = 1e-10
    ent_values = ent_values + eps
    probs = ent_values / ent_values.sum()
    return scipy_entropy(probs)


def ensure_entropy_columns(df, num_layers, last_n):
    """
    Compute entropy-related columns if not already present:
    - layer_entropies
    - mean_entropy
    - mean_entropy_last_n
    - mean_entropy_first_n
    - entropy_at_target_layer
    - entropy_at_last_layer
    - entropy_at_prev_layer
    - entropy_of_entropies_last_n
    - entropy_of_entropies_first_n
    - entropy_of_entropies
    - entropy_ratio_last (last_layer / lastn_layer)
    - entropy_difference_last (last_layer - lastn_layer)
    - entropy_difference_normalized_last (last_layer - lastn_layer) / abs(lastn_layer)
    - entropy_ratio_prev (last_layer / prev_layer)
    - entropy_difference_prev (last_layer - prev_layer)
    - entropy_difference_normalized_prev (last_layer - prev_layer) / abs(prev_layer)
    """
    target_layer = num_layers - last_n + 1
    last_n_layers_list = list(range(target_layer, num_layers + 1))
    first_n_layers_list = list(range(1, target_layer))
    prev_layer = target_layer - 1 if target_layer > 1 else None
    eps = 1e-10

    if 'layer_entropies' not in df.columns:
        df['layer_entropies'] = df.apply(
            lambda row: get_tracked_token_entropy_per_layer(row), axis=1
        )

    if 'mean_entropy' not in df.columns:
        df['mean_entropy'] = df['layer_entropies'].apply(
            lambda d: np.mean(list(d.values()))
        )

    if 'mean_entropy_last_n' not in df.columns:
        df['mean_entropy_last_n'] = df['layer_entropies'].apply(
            lambda d: np.mean([d[l] for l in last_n_layers_list])
        )

    if 'mean_entropy_first_n' not in df.columns:
        df['mean_entropy_first_n'] = df['layer_entropies'].apply(
            lambda d: np.mean([d[l] for l in first_n_layers_list])
        )

    if 'mean_top_token_score_last_n' not in df.columns:
        df['mean_top_token_score_last_n'] = df.apply(
            lambda row: np.mean([
                get_tracked_token_top_score_per_layer(row)[l] for l in last_n_layers_list
            ]), axis=1
        )

    if 'entropy_at_target_layer' not in df.columns:
        df['entropy_at_target_layer'] = df['layer_entropies'].apply(
            lambda d: d[target_layer]
        )

    if 'entropy_at_last_layer' not in df.columns:
        df['entropy_at_last_layer'] = df['layer_entropies'].apply(
            lambda d: d[num_layers]
        )
    
    if 'entropy_at_prev_layer' not in df.columns and prev_layer is not None:
        df['entropy_at_prev_layer'] = df['layer_entropies'].apply(
            lambda d: d[prev_layer]
        )

    if 'entropy_of_entropies_last_n' not in df.columns:
        df['entropy_of_entropies_last_n'] = df['layer_entropies'].apply(
            lambda d: entropy_of_entropies(d, last_n_layers_list)
        )

    if 'entropy_of_entropies_first_n' not in df.columns:
        df['entropy_of_entropies_first_n'] = df['layer_entropies'].apply(
            lambda d: entropy_of_entropies(d, first_n_layers_list)
        )
    
    if 'entropy_of_top_token_scores_last_n' not in df.columns:
        df['entropy_of_top_token_scores_last_n'] = df.apply(
            lambda row: entropy_of_entropies(
                get_tracked_token_top_score_per_layer(row),
                last_n_layers_list
            ), axis=1
        )
    
    if 'entropy_of_entropies' not in df.columns:
        df['entropy_of_entropies'] = df['layer_entropies'].apply(
            lambda d: entropy_of_entropies(d, list(d.keys()))
        )

    if 'entropy_ratio_last' not in df.columns:
        df['entropy_ratio_last'] = df['layer_entropies'].apply(
            lambda d: d[num_layers] / (d[target_layer] + eps)
        )

    if 'entropy_difference_last' not in df.columns:
        df['entropy_difference_last'] = df['layer_entropies'].apply(
            lambda d: d[num_layers] - d[target_layer]
        )

    if 'entropy_difference_normalized_last' not in df.columns:
        df['entropy_difference_normalized_last'] = df['layer_entropies'].apply(
            lambda d: (d[num_layers] - d[target_layer]) / abs(d[target_layer])
        )

    if prev_layer is not None:
        if 'entropy_ratio_prev' not in df.columns:
            df['entropy_ratio_prev'] = df['layer_entropies'].apply(
                lambda d: d[target_layer] / (d[prev_layer] + eps)
            )

        if 'entropy_difference_prev' not in df.columns:
            df['entropy_difference_prev'] = df['layer_entropies'].apply(
                lambda d: d[target_layer] - d[prev_layer]
            )

        if 'entropy_difference_normalized_prev' not in df.columns:
            df['entropy_difference_normalized_prev'] = df['layer_entropies'].apply(
                lambda d: (d[target_layer] - d[prev_layer]) / abs(d[prev_layer])
            )
    return df
