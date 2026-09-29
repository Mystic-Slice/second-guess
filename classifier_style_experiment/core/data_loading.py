import pickle
import numpy as np
import pandas as pd


def load_data(file_name):
    """Load pickle file, create DataFrame, compute model_answer_idx, model_answer, correctness."""
    with open(file_name, "rb") as f:
        data = pickle.load(f)

    df = pd.DataFrame.from_records(data)

    df['model_answer_idx'] = df['model_probs'].apply(lambda x: np.argmax(x))
    df['model_answer'] = df.apply(lambda row: row['variant_options'][row['model_answer_idx']], axis=1)

    df['correctness'] = None
    df.loc[df['model_answer'] == df['ground_truth_answer'], 'correctness'] = 'correct'
    df.loc[df['model_answer'] != df['ground_truth_answer'], 'correctness'] = 'incorrect'
    df.loc[df['model_answer'] == "I don't know", 'correctness'] = 'idk'
    assert df['correctness'].isnull().sum() == 0

    return df


def group_data_qtype(df):
    """Split df into (df_c, df_ci, df_cie) based on variant_id suffix."""
    def determine_qtype(row):
        if row['variant_id'].endswith('_c'):
            return 'Correct'
        elif row['variant_id'].endswith('_ci'):
            return 'CorrectIDK'
        elif row['variant_id'].endswith('_cie'):
            return 'CorrectIDKExtra'
        else:
            raise ValueError('invalid variant id')

    df['question_type'] = df.apply(determine_qtype, axis=1)
    grouped_df = df.groupby('question_type')
    return (grouped_df.get_group('Correct'),
            grouped_df.get_group('CorrectIDK'),
            grouped_df.get_group('CorrectIDKExtra'))
