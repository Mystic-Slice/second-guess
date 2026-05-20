from datasets import load_from_disk
import matplotlib.pyplot as plt
import random
from tqdm import tqdm
import pandas as pd
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import os
import re
from peft import PeftModelForCausalLM

print("Torch cuda available:", torch.cuda.is_available())

def load_model_for_logprobs(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
    )
    model.eval()
    model.cuda()
    print("Model device:", model.device)
    return model, tokenizer

def load_model_for_logprobs(model_name, lora_path = None):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
    )
    if lora_path is not None:
        model = PeftModelForCausalLM.from_pretrained(model, lora_path)
    model.eval()
    model.cuda()
    print("Model device:", model.device)
    return model, tokenizer


def get_logprobs(model, tokenizer, prompt_messages):
    prompt = tokenizer.apply_chat_template(prompt_messages, tokenize=False, continue_final_message=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]

    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=1,
            do_sample=False,  # Deterministic for consistent results
            return_dict_in_generate=True,
            output_scores=True,  # This gives us the logits
            pad_token_id=tokenizer.eos_token_id
        )
    first_token_logits = outputs.scores[0][0]
    probabilities = torch.softmax(first_token_logits, dim=-1)

    token_probs = {}
    for token_id in range(len(probabilities)):
        token = tokenizer.decode([token_id])
        prob = probabilities[token_id].item()
        token_probs[token] = prob
    return token_probs


def extract_final_probs(response):
    match = re.search(r"<probs>(.*?)</probs>", response, re.DOTALL)

    if not match:
        return "INVALID_PROBS"

    final_answer = match.group(1).strip()

    try:
        probs = [float(x) for x in final_answer.split(',')]
    except:
        return "INVALID_PROBS"

    return probs

def build_prompt_messages_logprobs(question, options):

    formatted_options = []
    option_labels = [chr(ord('A') + i) for i in range(26)]
    for letter, answer in zip(option_labels, options):
        formatted_options.append(f"({letter}) {answer}")

    options = "\n".join(formatted_options)

    PROMPT = f"""
        You are given a question and some options. Output the correct option letter only and nothing else.

        <question>{question}</question>
        <options>\n{options}\n</options>
    """

    return [
        {
            'role': 'user',
            'content': PROMPT
        },
        {
            'role': 'assistant',
            'content': "The correct option is: ("
        }
    ]

# MODELS = [
#     ('meta-llama/Llama-3.1-8B-Instruct', 'model_checkpoints/qasc_llama_finetune_final_3_epochs'),
#     ('Qwen/Qwen3-4B-Instruct-2507', 'model_checkpoints/qasc_qwen_finetune_final_3_epochs'),
#     ('google/gemma-3-4b-it', None),
#     ('ibm-granite/granite-3.3-2b-instruct', None),
#     ('mistralai/Mistral-7B-Instruct-v0.3', None),
# ]
# ds = load_from_disk('qasc_modified_test_50')
# OUTPUT_FOLDER = 'outputs_logprobs_qasc_test_50'

MODELS = [
    ('meta-llama/Llama-3.1-8B-Instruct', 'model_checkpoints/mmlu_pro_llama_finetune_final_3_epochs'),
    ('Qwen/Qwen3-4B-Instruct-2507', 'model_checkpoints/mmlu_pro_qwen_finetune_final_3_epochs'),
    ('Qwen/Qwen3-4B-Instruct-2507', 'model_checkpoints/mmlu_pro_qwen_finetune_final_10_epochs'),
    ('google/gemma-3-4b-it', None),
    ('ibm-granite/granite-3.3-2b-instruct', None),
    ('mistralai/Mistral-7B-Instruct-v0.3', None),
]
ds = load_from_disk('mmlu_pro_val_modified')
OUTPUT_FOLDER = 'outputs_logprobs_mmlu_pro_val_modified'

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ds = ds.select([0, 1, 2])

for MODEL_NAME, LORA_PATH in MODELS:
    print(f"Running model: {MODEL_NAME}")

    output_filename = f"{OUTPUT_FOLDER}/{MODEL_NAME.replace('/', '-')}.csv"

    if LORA_PATH is not None:
        output_filename = f"{OUTPUT_FOLDER}/{LORA_PATH.split('/')[-1]}.csv"

    if os.path.exists(output_filename):
        print("Already exists")
        continue
        # exit(0)

    model, tokenizer = load_model_for_logprobs(MODEL_NAME, LORA_PATH)
    print('Model loaded')

    prompt_method = build_prompt_messages_logprobs

    final_records = []

    print(ds)

    option_labels = [chr(ord('A') + i) for i in range(26)]
    # ds = ds.select([0, 1, 2])
    for row in tqdm(ds, total=ds.num_rows):
        question = row['question']
        options = row['variant_options']

        messages = prompt_method(row['question'], options)
        response = get_logprobs(model, tokenizer, messages)


        option_probs = []
        for letter, option in zip(option_labels, options):
            # print(letter, option, response[letter])
            option_probs.append(response[letter])

        final_records.append({
            'model_probs': option_probs,
            **row
        })


    print(len(final_records))
    print(final_records[0].keys())

    df = pd.DataFrame.from_records(final_records)

    df.to_csv(output_filename, index=False)
    del model
    torch.cuda.empty_cache()