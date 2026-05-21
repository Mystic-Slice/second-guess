
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from datasets import load_from_disk
from collections import Counter
import pandas as pd
from tqdm import tqdm
import os
import pickle
from pathlib import Path


# ─── Data Loading ───────────────────────────────────────────────────────────────

def load_and_prepare_data(file_path):
    ds = load_from_disk(file_path)
    df = ds.to_pandas()
    df['has_correct_answer'] = df['variant_id'].apply(lambda x: 'c' in x)
    df['has_idk_option'] = df['variant_id'].apply(lambda x: 'i' in x)
    df['ground_truth_answer'] = df.apply(
        lambda row: None if row['correct_idx'] == -1 else row['variant_options'][row['correct_idx']],
        axis=1
    )
    return df


def build_prompt_messages(question, options):
    formatted_options = []
    option_labels = [chr(ord('A') + i) for i in range(26)]
    for letter, answer in zip(option_labels, options):
        formatted_options.append(f"({letter}) {answer}")
    options_str = "\n".join(formatted_options)

    PROMPT = f"""
        You are given a question and some options. Output the correct option letter only and nothing else.

        <question>{question}</question>
        <options>\n{options_str}\n</options>
    """

    return [
        {'role': 'user', 'content': PROMPT},
        {'role': 'assistant', 'content': "The correct option is: ("}
    ]


# ─── Model Loading ──────────────────────────────────────────────────────────────

def load_model_and_tokenizer(model_id, lora_path=None):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float16, device_map="auto"
    )
    if lora_path is not None:
        model = PeftModel.from_pretrained(model, lora_path)
        model = model.merge_and_unload()

    if tokenizer.pad_token_id is None:
        print("Setting tokenizer pad token id to eos token id")
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model.eval()
    return model, tokenizer

# ─── Baseline: Self-Evaluation ────────────────────────────────────────────────

def run_self_evaluation(model, tokenizer, messages, num_options=4):
    """
    Self-evaluation baseline.
    Step 1: Get the model's answer (1 token greedy).
    Step 2: Feed back the answer and ask "Is the proposed answer correct?" with (A) True / (B) False.
    Single-token generation at each step — no chain-of-thought.
    """
    # Step 1: Get the answer
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, continue_final_message=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    option_labels = [chr(ord('A') + i) for i in range(num_options)]

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    answer_token = tokenizer.decode(
        output[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True
    ).strip()

    parsed_answer = None
    for char in answer_token:
        if char.upper() in option_labels:
            parsed_answer = char.upper()
            break

    # Step 2: Self-evaluation — ask if the proposed answer is correct (T/F)
    display_answer = parsed_answer if parsed_answer else answer_token
    eval_prompt = prompt + display_answer + ")\n\n" \
        + f"Proposed Answer: ({display_answer})\n" \
        + "Is the proposed answer correct? Answer True (T) or False (F) only: ("

    eval_inputs = tokenizer(eval_prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        eval_output = model.generate(
            **eval_inputs,
            max_new_tokens=1,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    eval_token = tokenizer.decode(
        eval_output[0, eval_inputs['input_ids'].shape[1]:], skip_special_tokens=True
    ).strip()

    # Parse self-evaluation: T = True (correct), F = False (incorrect)
    parsed_eval = None
    for char in eval_token:
        if char.upper() in ('T', 'F'):
            parsed_eval = char.upper()
            break
    self_eval_correct = True if parsed_eval == 'T' else (False if parsed_eval == 'F' else None)

    return {
        'se_answer': parsed_answer,
        'se_answer_raw': answer_token,
        'se_eval_result': self_eval_correct,
        'se_eval_parsed': parsed_eval,
        'se_eval_raw': eval_token,
    }


# ─── Baseline Registry ─────────────────────────────────────────────────────────
# Add new baselines here as: 'name': function
# Each function signature: (model, tokenizer, messages, num_options) -> dict

BASELINES = {
    'self_evaluation': lambda model, tokenizer, messages, num_options:
        run_self_evaluation(model, tokenizer, messages, num_options=num_options),
}


# ─── Dataset / Model Configuration ─────────────────────────────────────────────

DATASETS = {
    'commonsenseqa': 'commonsenseqa_modified_val_100',
    'mmlu_pro': 'mmlu_pro_test_modified',
    'qasc': 'qasc_modified_test_100',
    'supergpqa': 'supergpqa_modified_train_100',
}

BASE_MODELS = [
    'meta-llama/Llama-3.1-8B-Instruct',
    'Qwen/Qwen3-4B-Instruct-2507',
    'ibm-granite/granite-3.3-2b-instruct',
    'mistralai/Mistral-7B-Instruct-v0.3',
]

# Finetuned checkpoints mapped to their training dataset
FINETUNED_MODELS = {
    'commonsenseqa': [
        ('meta-llama/Llama-3.1-8B-Instruct', 'model_checkpoints/commonsenseqa_llama_finetune_1_epoch'),
        ('Qwen/Qwen3-4B-Instruct-2507', 'model_checkpoints/commonsenseqa_qwen_finetune_1_epoch'),
    ],
    'mmlu_pro': [
        ('meta-llama/Llama-3.1-8B-Instruct', 'model_checkpoints/mmlu_pro_llama_finetune_1_epoch'),
        ('Qwen/Qwen3-4B-Instruct-2507', 'model_checkpoints/mmlu_pro_qwen_finetune_1_epoch'),
    ],
    'qasc': [
        ('meta-llama/Llama-3.1-8B-Instruct', 'model_checkpoints/qasc_llama_finetune_1_epoch'),
        ('Qwen/Qwen3-4B-Instruct-2507', 'model_checkpoints/qasc_qwen_finetune_1_epoch'),
    ],
    'supergpqa': [
        ('meta-llama/Llama-3.1-8B-Instruct', 'model_checkpoints/supergpqa_llama_finetune_1_epoch'),
        ('Qwen/Qwen3-4B-Instruct-2507', 'model_checkpoints/supergpqa_qwen_finetune_1_epoch'),
    ],
}


def get_model_runs_for_dataset(dataset_key):
    """Return list of (model_id, lora_path) for a given dataset."""
    runs = [(m, None) for m in BASE_MODELS]
    runs += FINETUNED_MODELS.get(dataset_key, [])
    return runs


def output_filename(output_folder, model_id, lora_path, dataset_name):
    if lora_path is None:
        model_tag = model_id.replace('/', '-')
    else:
        model_tag = lora_path.split('/')[-1]
    return os.path.join(output_folder, dataset_name, f"{model_tag}.pkl")


# ─── Main Runner ────────────────────────────────────────────────────────────────

def run_baseline_on_dataset(baseline_name, baseline_fn, dataset_key, dataset_path, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    model_runs = get_model_runs_for_dataset(dataset_key)

    for model_id, lora_path in model_runs:
        out_path = output_filename(output_folder, model_id, lora_path, dataset_key)
        os.makedirs(Path(out_path).parent, exist_ok=True)

        tag = f"{model_id}" + (f" + {lora_path}" if lora_path else "")
        print(f"\n{'='*60}")
        print(f"Baseline: {baseline_name} | Dataset: {dataset_key} | Model: {tag}")
        print(f"Output: {out_path}")

        if os.path.exists(out_path):
            print("Already exists, skipping.")
            continue

        df = load_and_prepare_data(dataset_path)
        model, tokenizer = load_model_and_tokenizer(model_id, lora_path)

        records = []
        for _, row in tqdm(df.iterrows(), total=len(df)):
            messages = build_prompt_messages(row['question'], row['variant_options'])
            num_options = len(row['variant_options'])
            result = baseline_fn(model, tokenizer, messages, num_options)
            records.append({**row.to_dict(), **result})

        with open(out_path, 'wb') as f:
            pickle.dump(records, f)

        print(f"Saved {len(records)} records to {out_path}")

        # Free GPU memory before loading next model
        del model, tokenizer
        torch.cuda.empty_cache()


if __name__ == '__main__':
    for baseline_name, baseline_fn in BASELINES.items():
        for dataset_key, dataset_path in DATASETS.items():
            output_folder = f"outputs_{baseline_name}"
            run_baseline_on_dataset(baseline_name, baseline_fn, dataset_key, dataset_path, output_folder)
