"""Merge the LoRA fine-tune adapters into their base models and save the merged
models to disk, so vLLM can load them as ordinary full models.

The adapters were trained with the Tinker library and contain a non-standard output-
head module (`model.unembed_tokens` on Qwen, `lm_head` on Llama) that vLLM's LoRA
loader rejects. We side-step that by merging with PEFT on the transformers side:

    model = AutoModelForCausalLM.from_pretrained(base)
    model = PeftModelForCausalLM.from_pretrained(model, adapter)
    model = model.merge_and_unload()
    model.save_pretrained(merged_dir)

PEFT resolves `target_modules="all-linear"` against the base model, which merges all
attention/MLP LoRA weights; the output-head tensors have no matching base module and are
ignored. The result is a standard merged checkpoint that vLLM loads with no LoRA support.

Merged models are written to model_checkpoints_merged/<dataset>_<base_tag>/ and skipped
if already present, so this is safe to re-run.

    python merge_adapters.py                 # all datasets, llama + qwen
    python merge_adapters.py --model qwen --dataset commonsenseqa
"""

import argparse
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModelForCausalLM

from second_guess_cot import ENGINES, DATASETS, LLAMA_FT, QWEN_FT, REPO

MERGED_ROOT = os.path.join(REPO, "model_checkpoints_merged")

# base_tag -> (base model id, {dataset: adapter_path})
FT_MODELS = {
    "llama": (ENGINES["llama"]["base"], LLAMA_FT),
    "qwen":  (ENGINES["qwen"]["base"],  QWEN_FT),
}


def merged_dir(dataset, base_tag):
    return os.path.join(MERGED_ROOT, f"{dataset}_{base_tag}")


def is_merged(path):
    return os.path.exists(os.path.join(path, "config.json"))


def merge_one(base_id, adapter_path, out_dir):
    print(f"  base    : {base_id}")
    print(f"  adapter : {adapter_path}")
    model = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16)
    model = PeftModelForCausalLM.from_pretrained(model, os.path.join(REPO, adapter_path))
    model = model.merge_and_unload()
    model.eval()

    os.makedirs(out_dir, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    AutoTokenizer.from_pretrained(base_id).save_pretrained(out_dir)
    print(f"  wrote   : {out_dir}")
    del model
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="all", choices=list(FT_MODELS) + ["all"])
    ap.add_argument("--dataset", default="all",
                    help="one dataset key, or 'all'")
    args = ap.parse_args()

    tags = list(FT_MODELS) if args.model == "all" else [args.model]
    dsets = list(DATASETS) if args.dataset == "all" else [args.dataset]

    os.makedirs(MERGED_ROOT, exist_ok=True)
    for base_tag in tags:
        base_id, adapters = FT_MODELS[base_tag]
        for dkey in dsets:
            out_dir = merged_dir(dkey, base_tag)
            print(f"\n=== merge {base_tag} / {dkey} ===")
            if is_merged(out_dir):
                print(f"  [skip] already merged: {out_dir}")
                continue
            merge_one(base_id, adapters[dkey], out_dir)


if __name__ == "__main__":
    main()
