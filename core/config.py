OUTPUT_FOLDER = 'residual_trace_plots'
INPUT_FOLDER = 'second_guess_outputs'

SETTINGS = {
    'option_sequence': [chr(ord('A') + i) for i in range(26)]
}

# Option-label sequence per dataset. Datasets not listed here use the default
# alphabetic sequence in SETTINGS. is_correct_at_layer / categorize_tokens_*
# read this via SETTINGS['option_sequence'], so callers that mix datasets must
# switch SETTINGS to the right sequence before processing.
DATASET_OPTION_SEQUENCES = {
    'qasc_arabic': [str(i + 1) for i in range(5)],
    'qasc_roman':  ['i', 'ii', 'iii', 'iv', 'v'],
}

DATASETS = {
    'qasc': {
        'filename': f"{INPUT_FOLDER}/qasc",
        'output_folder': f"{OUTPUT_FOLDER}/qasc",
    },
    'mmlu_pro': {
        'filename': f"{INPUT_FOLDER}/mmlu_pro",
        'output_folder': f"{OUTPUT_FOLDER}/mmlu_pro",
    },
    'commonsenseqa': {
        'filename': f"{INPUT_FOLDER}/commonsenseqa",
        'output_folder': f"{OUTPUT_FOLDER}/commonsenseqa",
    },
    'supergpqa': {
        'filename': f"{INPUT_FOLDER}/supergpqa",
        'output_folder': f"{OUTPUT_FOLDER}/supergpqa",
    },
    'qasc_arabic': {
        'filename': f"{INPUT_FOLDER}/qasc_arabic",
        'output_folder': f"{OUTPUT_FOLDER}/qasc_arabic",
    },
    'qasc_roman': {
        'filename': f"{INPUT_FOLDER}/qasc_roman",
        'output_folder': f"{OUTPUT_FOLDER}/qasc_roman",
    },
    'qasc_3_options': {
        'filename': f"{INPUT_FOLDER}/qasc_3_options",
        'output_folder': f"{OUTPUT_FOLDER}/qasc_3_options",
    },
    'qasc_5_options': {
        'filename': f"{INPUT_FOLDER}/qasc_5_options",
        'output_folder': f"{OUTPUT_FOLDER}/qasc_5_options",
    },
}

RESIDUAL_TRACE_FILES = {
    'qwen': 'Qwen-Qwen3-4B-Instruct-2507.pkl',
    'llama': 'meta-llama-Llama-3.1-8B-Instruct.pkl',
    'granite': 'ibm-granite-granite-3.3-2b-instruct.pkl',
    'mistral': 'mistralai-Mistral-7B-Instruct-v0.3.pkl',

    'mmlu_pro_qwen_finetune_1_epoch': 'mmlu_pro_qwen_finetune_1_epoch.pkl',
    'mmlu_pro_llama_finetune_1_epoch': 'mmlu_pro_llama_finetune_1_epoch.pkl',

    'qasc_qwen_finetune_1_epoch': 'qasc_qwen_finetune_1_epoch.pkl',
    'qasc_llama_finetune_1_epoch': 'qasc_llama_finetune_1_epoch.pkl',

    'commonsenseqa_qwen_finetune_1_epoch': 'commonsenseqa_qwen_finetune_1_epoch.pkl',
    'commonsenseqa_llama_finetune_1_epoch': 'commonsenseqa_llama_finetune_1_epoch.pkl',

    'supergpqa_qwen_finetune_1_epoch': 'supergpqa_qwen_finetune_1_epoch.pkl',
    'supergpqa_llama_finetune_1_epoch': 'supergpqa_llama_finetune_1_epoch.pkl',
}

MODEL_HARD_DECISION_LAYERS = {
    'qwen': 25,
    'llama': 18,
    'granite': 32,
    'mistral': 20,
    'mmlu_pro_qwen_finetune_1_epoch': 25,
    'mmlu_pro_llama_finetune_1_epoch': 18,
    'qasc_qwen_finetune_1_epoch': 25,
    'qasc_llama_finetune_1_epoch': 18,
    'commonsenseqa_qwen_finetune_1_epoch': 25,
    'commonsenseqa_llama_finetune_1_epoch': 18,
    'supergpqa_qwen_finetune_1_epoch': 25,
    'supergpqa_llama_finetune_1_epoch': 18,
}

COLORS = {'correct': 'green', 'idk': 'blue', 'incorrect': 'red'}

CATEGORY_COLORS = {
    'Correct': 'green',
    'IDK': 'blue',
    'Incorrect 1': '#ff6b6b',
    'Incorrect 2': '#cc0000',
    'Incorrect 3': '#800000',
}

OUTPUT_ORDER_COLORS = {
    'Option 1': '#1f77b4',
    'Option 2': '#ff7f0e',
    'Option 3': '#2ca02c',
    'Option 4': '#d62728',
    'Option 5': '#9467bd',
}
