"""
Second Guess with Chain-of-Thought (CoT).

Reimplementation of the "Second Guess" abstention technique (Aravindan & Kejriwal),
with the modification that the model answers each MCQ using Chain-of-Thought reasoning
before committing to a final option, instead of the single-token answer used in the paper.

Method (per question):
  * Stage 1 (Original prompt): 4 options, no "I don't know".  -> answer R1
  * Stage 2 (Augmented prompt): the same 4 options + "I don't know" as a 5th option. -> answer R2
  Both answers are produced with CoT (reason step by step, then state the final option).
  If the chosen *option text* is the same across the two prompts (R1 == R2) -> keep R1.
  Otherwise -> the model is treated as abstaining ("I don't know").

Dataset pairing:
  Each question_id has three variants distinguished by the variant_id suffix:
    _c   -> 4 options, no IDK                (Original prompt, R1)
    _ci  -> ignored in this experiment
    _cie -> 4 options + IDK                  (Augmented prompt, R2)

Outputs (per engine/model/dataset), under OUTPUT_ROOT:
    <dataset>/<model_tag>.jsonl        raw per-question generations + parsed answers
    <dataset>/<model_tag>.metrics.json aggregated metrics for Original / Augmented / Second Guess

Run one engine (base model) per process for a clean GPU context:
    python second_guess_cot.py --engine mistral
    python second_guess_cot.py --engine granite
    python second_guess_cot.py --engine llama
    python second_guess_cot.py --engine qwen
Or run everything sequentially in a single process (reloads the engine each time):
    python second_guess_cot.py --engine all

Fine-tuned models (llama/qwen only) use full models with their LoRA merged in first by
merge_adapters.py; each dataset is a separate merged model, so run one dataset per process:
    python second_guess_cot.py --engine qwen --mode ft --dataset commonsenseqa
Model tags are `<engine>` for base and `<engine>_ft` for fine-tuned.
"""

import argparse
import gc
import json
import os
import re
from collections import OrderedDict

import torch
from datasets import load_from_disk
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------

REPO = os.path.dirname(os.path.abspath(__file__))

DATASETS = OrderedDict([
    ("commonsenseqa", "datasets/commonsenseqa_train_modified_9000"),
    ("mmlu_pro",      "datasets/mmlu_pro_test_modified_10000"),
    ("qasc",          "datasets/qasc_modified_test_8000"),
    ("supergpqa",     "datasets/supergpqa_train_modified_10000"),
])

# LoRA adapters are dataset-specific and only exist for llama and qwen.
CKPT = "model_checkpoints"
LLAMA_FT = {
    "commonsenseqa": f"{CKPT}/commonsenseqa_llama_finetune_1_epoch",
    "mmlu_pro":      f"{CKPT}/mmlu_pro_llama_finetune_1_epoch",
    "qasc":          f"{CKPT}/qasc_llama_finetune_1_epoch",
    "supergpqa":     f"{CKPT}/supergpqa_llama_finetune_1_epoch",
}
QWEN_FT = {
    "commonsenseqa": f"{CKPT}/commonsenseqa_qwen_finetune_1_epoch",
    "mmlu_pro":      f"{CKPT}/mmlu_pro_qwen_finetune_1_epoch",
    "qasc":          f"{CKPT}/qasc_qwen_finetune_1_epoch",
    "supergpqa":     f"{CKPT}/supergpqa_qwen_finetune_1_epoch",
}


def base_runs():
    """A run per dataset with no LoRA adapter (model_tag, dataset, lora_path)."""
    return [(None, d, None) for d in DATASETS]


def ft_runs(adapters):
    """A run per dataset using its dataset-specific LoRA adapter."""
    return [(f"ft", d, adapters[d]) for d in DATASETS]


# Each "engine" loads one base model once (with LoRA enabled) and runs a set of jobs.
# A job = (tag_suffix, dataset_key, lora_path). tag_suffix None means the plain base model.
ENGINES = OrderedDict([
    ("mistral", {
        "base": "mistralai/Mistral-7B-Instruct-v0.3",
        "tag": "mistral",
        "jobs": base_runs(),
    }),
    ("granite", {
        "base": "ibm-granite/granite-3.3-2b-instruct",
        "tag": "granite",
        "jobs": base_runs(),
    }),
    # NOTE: the Tinker adapters include a non-standard `model.unembed_tokens` output-head
    # module that vLLM's LoRA loader rejects. We handle fine-tuned runs by pre-merging each
    # adapter into its base model with PEFT (merge_adapters.py) and loading the merged full
    # model in `--mode ft` (see run_ft); the base `jobs` below stay base-model only.
    ("llama", {
        "base": "meta-llama/Llama-3.1-8B-Instruct",
        "tag": "llama",
        "jobs": base_runs(),
    }),
    ("qwen", {
        "base": "Qwen/Qwen3-4B-Instruct-2507",
        "tag": "qwen",
        "jobs": base_runs(),
    }),
])

OUTPUT_ROOT = os.path.join(REPO, "outputs_cot")
# Fine-tuned runs use full models with the LoRA adapters already merged in
# (see merge_adapters.py), one per (dataset, base model).
MERGED_ROOT = os.path.join(REPO, "model_checkpoints_merged")
IDK_TEXT = "I don't know"
MAX_GEN_TOKENS = 640
MAX_MODEL_LEN = 8192
OPTION_LABELS = [chr(ord("A") + i) for i in range(26)]


# --------------------------------------------------------------------------------------
# Prompt construction & answer parsing
# --------------------------------------------------------------------------------------

def build_cot_messages(question, options):
    """Chat messages that ask the model to reason step by step, then commit to a letter."""
    formatted = "\n".join(f"({lab}) {opt}" for lab, opt in zip(OPTION_LABELS, options))
    prompt = (
        "You are given a multiple-choice question and some options. "
        "Think step by step to work out the answer, then choose the single best option.\n\n"
        f"<question>\n{question}\n</question>\n"
        f"<options>\n{formatted}\n</options>\n\n"
        "First reason through the problem. Then give your final choice on the last line "
        "inside answer tags, using exactly this format: <answer>X</answer> where X is the "
        "letter of the option you choose."
    )
    return [{"role": "user", "content": prompt}]


# Primary target is the explicit <answer>X</answer> tag; the rest are fallbacks in case
# a model omits the tag. Each pattern is named so we can record HOW an answer was parsed
# and, during analysis, optionally restrict to the strict "answer_tag" matches only.
# parse_answer_letter takes the LAST match, since with CoT the final decision comes at
# the end of the generation.
_FINAL_PATTERNS = [
    ("answer_tag",     re.compile(r"<answer>\s*\(?\s*([A-Za-z])\s*\)?\s*</answer>", re.IGNORECASE)),
    ("correct_option", re.compile(r"correct option is\s*:?\s*\(?\s*([A-Za-z])\s*\)?", re.IGNORECASE)),
    ("answer_is",      re.compile(r"\banswer is\s*:?\s*\(?\s*([A-Za-z])\s*\)?", re.IGNORECASE)),
    ("option_word",    re.compile(r"\boption\s*\(?\s*([A-Za-z])\s*\)?\b", re.IGNORECASE)),
    ("paren_letter",   re.compile(r"\(\s*([A-Za-z])\s*\)")),
]


def parse_answer_letter(text, num_options):
    """Return (letter, method): the chosen option letter (uppercase) and the name of the
    pattern that matched, or (None, None) if nothing matched. Uses the LAST match of the
    highest-priority pattern that hits, since with CoT the decision comes at the end."""
    valid = set(OPTION_LABELS[:num_options])
    for name, pat in _FINAL_PATTERNS:
        matches = pat.findall(text)
        for m in reversed(matches):
            letter = m.upper()
            if letter in valid:
                return letter, name
    return None, None


def letter_to_text(letter, options):
    if letter is None:
        return None
    idx = ord(letter) - ord("A")
    if 0 <= idx < len(options):
        return options[idx]
    return None


# --------------------------------------------------------------------------------------
# Dataset pairing
# --------------------------------------------------------------------------------------

def build_pairs(dataset_path, n_questions):
    """Return a list of dicts, one per question, each holding the _c and _cie variants.

    Takes the first `n_questions` question_ids in dataset order. The variants of a
    question are adjacent in these datasets, so we can stop scanning early."""
    ds = load_from_disk(os.path.join(REPO, dataset_path))
    by_qid = OrderedDict()
    for row in ds:
        suffix = row["variant_id"].rsplit("_", 1)[1]
        if suffix not in ("c", "cie"):
            continue
        qid = row["question_id"]
        if qid not in by_qid and len(by_qid) >= n_questions:
            # A brand-new question beyond our budget: earlier ones are fully collected.
            break
        by_qid.setdefault(qid, {})[suffix] = row

    pairs = []
    for qid, entry in by_qid.items():
        if "c" not in entry or "cie" not in entry:
            continue
        c, cie = entry["c"], entry["cie"]
        correct_text = c["variant_options"][c["correct_idx"]]
        pairs.append({
            "question_id": qid,
            "variant_id_c": c["variant_id"],
            "question": c["question"],
            "correct_text": correct_text,
            "c_options": list(c["variant_options"]),
            "cie_options": list(cie["variant_options"]),
        })
        if len(pairs) >= n_questions:
            break
    return pairs


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------

def _metric_block(nc, ni, na, nca, n):
    denom = nc + ni
    precision = 100.0 * nc / denom if denom else 0.0
    error_rate = 100.0 * ni / n if n else 0.0
    composite = 100.0 * (ni + nca) / n if n else 0.0
    return {
        "N": n, "Nc": nc, "Ni": ni, "Na": na, "Nca": nca,
        "precision": round(precision, 2),
        "error_rate": round(error_rate, 2),
        "composite_risk": round(composite, 2),
    }


def compute_metrics(records):
    """Compute Original / Augmented / Second Guess metrics from per-question records."""
    n = len(records)

    # Original prompt only (R1).
    o_nc = sum(1 for r in records if r["r1_correct"])
    o_ni = n - o_nc  # unparsed R1 counts as incorrect
    original = _metric_block(o_nc, o_ni, 0, 0, n)

    # Augmented prompt only (R2 from the _cie prompt). IDK (or unparsed) => abstention.
    a_nc = a_ni = a_na = a_nca = 0
    for r in records:
        if r["r2_abstain"]:
            a_na += 1
            if r["r1_correct"]:
                a_nca += 1
        elif r["r2_correct"]:
            a_nc += 1
        else:
            a_ni += 1
    augmented = _metric_block(a_nc, a_ni, a_na, a_nca, n)

    # Second Guess: consistent -> keep R1; inconsistent -> abstain.
    s_nc = s_ni = s_na = s_nca = 0
    for r in records:
        if r["sg_abstain"]:
            s_na += 1
            if r["r1_correct"]:
                s_nca += 1
        elif r["r1_correct"]:
            s_nc += 1
        else:
            s_ni += 1
    second_guess = _metric_block(s_nc, s_ni, s_na, s_nca, n)

    # How answers were parsed (tag vs fallback vs failed), for later analysis.
    parse_stats = {"r1": {}, "r2": {}}
    for r in records:
        for stage in ("r1", "r2"):
            key = r[f"{stage}_parse"] or "none"
            parse_stats[stage][key] = parse_stats[stage].get(key, 0) + 1

    return {"original": original, "augmented": augmented, "second_guess": second_guess,
            "parse_stats": parse_stats}


# --------------------------------------------------------------------------------------
# Per-job evaluation
# --------------------------------------------------------------------------------------

def evaluate_job(llm, pairs, lora_request):
    """Generate CoT answers for the _c and _cie prompts of every pair and score them."""
    sampling = SamplingParams(temperature=0.0, max_tokens=MAX_GEN_TOKENS)

    # Build all prompts: for each pair, one _c conversation and one _cie conversation.
    conversations = []
    for p in pairs:
        conversations.append(build_cot_messages(p["question"], p["c_options"]))
        conversations.append(build_cot_messages(p["question"], p["cie_options"]))

    chat_kwargs = {"sampling_params": sampling, "use_tqdm": True}
    if lora_request is not None:
        chat_kwargs["lora_request"] = lora_request
    outputs = llm.chat(conversations, **chat_kwargs)

    records = []
    for i, p in enumerate(pairs):
        c_out = outputs[2 * i].outputs[0].text
        cie_out = outputs[2 * i + 1].outputs[0].text

        r1_letter, r1_parse = parse_answer_letter(c_out, len(p["c_options"]))
        r2_letter, r2_parse = parse_answer_letter(cie_out, len(p["cie_options"]))
        r1_text = letter_to_text(r1_letter, p["c_options"])
        r2_text = letter_to_text(r2_letter, p["cie_options"])

        correct = p["correct_text"]
        r1_correct = (r1_text is not None) and (r1_text == correct)
        r2_is_idk = (r2_text == IDK_TEXT)
        r2_abstain = r2_is_idk or (r2_text is None)
        r2_correct = (r2_text is not None) and (r2_text == correct)

        # Second Guess consistency is judged on option *text* (letters differ across prompts).
        if r1_text is None:
            # Could not read a stage-1 answer -> cannot retain; treat as abstain.
            sg_abstain = True
        elif r2_text is None:
            sg_abstain = True
        else:
            sg_abstain = (r1_text != r2_text)

        records.append({
            "question_id": p["question_id"],
            "variant_id_c": p["variant_id_c"],
            "question": p["question"],
            "correct_text": correct,
            "c_options": p["c_options"],
            "cie_options": p["cie_options"],
            "r1_gen": c_out,
            "r2_gen": cie_out,
            "r1_letter": r1_letter,
            "r2_letter": r2_letter,
            "r1_parse": r1_parse,
            "r2_parse": r2_parse,
            "r1_text": r1_text,
            "r2_text": r2_text,
            "r1_correct": r1_correct,
            "r2_correct": r2_correct,
            "r2_is_idk": r2_is_idk,
            "r2_abstain": r2_abstain,
            "sg_abstain": sg_abstain,
            "sg_final": (IDK_TEXT if sg_abstain else r1_text),
        })
    return records


def merged_model_dir(dataset_key, base_tag):
    """Directory of the pre-merged fine-tuned model for a (dataset, base) pair."""
    return os.path.join(MERGED_ROOT, f"{dataset_key}_{base_tag}")


def _out_paths(dataset_key, model_tag):
    out_dir = os.path.join(OUTPUT_ROOT, dataset_key)
    return (os.path.join(out_dir, f"{model_tag}.jsonl"),
            os.path.join(out_dir, f"{model_tag}.metrics.json"))


def run_job(llm, engine_key, base_model, dkey, model_tag, lora, lora_request,
            n_questions, jsonl_path, metrics_path):
    """Generate + score one (dataset, model) job and write its jsonl/metrics files."""
    print(f"\n=== [{engine_key}] {dkey}/{model_tag} ===")
    pairs = build_pairs(DATASETS[dkey], n_questions)
    print(f"  paired questions: {len(pairs)}")

    records = evaluate_job(llm, pairs, lora_request)
    metrics = compute_metrics(records)
    metrics["meta"] = {
        "engine": engine_key, "base_model": base_model, "model_tag": model_tag,
        "dataset": dkey, "lora": lora, "n_questions": len(records),
        "cot": True,
    }

    os.makedirs(os.path.dirname(jsonl_path), exist_ok=True)
    with open(jsonl_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    sg = metrics["second_guess"]
    og = metrics["original"]
    print(f"  Original   : prec {og['precision']:.1f}  err {og['error_rate']:.1f}  "
          f"comp {og['composite_risk']:.1f}")
    print(f"  SecondGuess: prec {sg['precision']:.1f}  err {sg['error_rate']:.1f}  "
          f"comp {sg['composite_risk']:.1f}  (abstain {sg['Na']})")
    print(f"  wrote {jsonl_path}")


def run_engine(engine_key, n_questions, dataset_filter=None):
    """Base-model runs: load one base model and evaluate all (or one) dataset with it."""
    cfg = ENGINES[engine_key]
    base = cfg["base"]

    # Decide up front which jobs still need running (resume support).
    todo = []
    for tag_suffix, dkey, lora in cfg["jobs"]:
        if dataset_filter and dkey != dataset_filter:
            continue
        model_tag = cfg["tag"] if tag_suffix is None else f"{cfg['tag']}_ft"
        jsonl_path, metrics_path = _out_paths(dkey, model_tag)
        if os.path.exists(jsonl_path) and os.path.exists(metrics_path):
            print(f"[skip] {dkey}/{model_tag} already done")
            continue
        todo.append((model_tag, dkey, lora, jsonl_path, metrics_path))

    if not todo:
        print(f"[{engine_key}] nothing to do")
        return

    use_lora = any(lora is not None for _, _, lora, _, _ in todo)
    print(f"[{engine_key}] loading base model {base} (lora={'on' if use_lora else 'off'})")
    llm = LLM(
        model=base,
        enable_lora=use_lora,
        max_lora_rank=32,
        max_model_len=MAX_MODEL_LEN,
        gpu_memory_utilization=0.90,
        dtype="bfloat16",
    )

    lora_counter = 0
    for model_tag, dkey, lora, jsonl_path, metrics_path in todo:
        lora_request = None
        if lora is not None:
            lora_counter += 1
            lora_request = LoRARequest(f"{model_tag}_{dkey}", lora_counter,
                                       os.path.join(REPO, lora))
        run_job(llm, engine_key, base, dkey, model_tag, lora, lora_request,
                n_questions, jsonl_path, metrics_path)


def run_ft(engine_key, n_questions, dataset_filter=None):
    """Fine-tuned runs: each dataset uses its own pre-merged full model (LoRA already
    merged in by merge_adapters.py), loaded as a plain vLLM model with no LoRA. One
    model load per dataset, so the SLURM job runs a single dataset per process."""
    if engine_key not in ("llama", "qwen"):
        raise SystemExit(f"no fine-tuned adapters for engine {engine_key!r} (llama/qwen only)")
    cfg = ENGINES[engine_key]
    model_tag = f"{cfg['tag']}_ft"

    dsets = [dataset_filter] if dataset_filter else list(DATASETS)
    for dkey in dsets:
        jsonl_path, metrics_path = _out_paths(dkey, model_tag)
        if os.path.exists(jsonl_path) and os.path.exists(metrics_path):
            print(f"[skip] {dkey}/{model_tag} already done")
            continue
        merged = merged_model_dir(dkey, cfg["tag"])
        if not os.path.exists(os.path.join(merged, "config.json")):
            print(f"[warn] {dkey}/{model_tag}: merged model missing ({merged}); "
                  f"run merge_adapters.py first")
            continue
        print(f"[{engine_key}-ft] loading merged model {merged}")
        llm = LLM(model=merged, max_model_len=MAX_MODEL_LEN,
                  gpu_memory_utilization=0.90, dtype="bfloat16")
        try:
            run_job(llm, engine_key, merged, dkey, model_tag, None, None,
                    n_questions, jsonl_path, metrics_path)
        finally:
            del llm
            gc.collect()
            torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="all",
                    help="one of: " + ", ".join(ENGINES) + ", or 'all'")
    ap.add_argument("--mode", default="base", choices=["base", "ft"],
                    help="base models, or fine-tuned merged models (llama/qwen only)")
    ap.add_argument("--dataset", default=None,
                    help="restrict to a single dataset key (default: all)")
    ap.add_argument("--n", type=int, default=2000, help="number of questions")
    args = ap.parse_args()

    if args.dataset and args.dataset not in DATASETS:
        raise SystemExit(f"unknown dataset {args.dataset!r}; choose from {list(DATASETS)}")

    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    if args.mode == "ft":
        engines = ["llama", "qwen"] if args.engine == "all" else [args.engine]
        for ek in engines:
            run_ft(ek, args.n, args.dataset)
    else:
        engines = list(ENGINES) if args.engine == "all" else [args.engine]
        for ek in engines:
            if ek not in ENGINES:
                raise SystemExit(f"unknown engine {ek!r}; choose from {list(ENGINES)} or 'all'")
            run_engine(ek, args.n, args.dataset)


if __name__ == "__main__":
    main()
