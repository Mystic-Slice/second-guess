"""
Additional abstention baselines (Chain-of-Thought), companion to second_guess_cot.py.

Adds three methods on top of the Original / Augmented / Second Guess results already
produced by second_guess_cot.py:

  * Self-Evaluation (Kadavath et al., 2022) -- a paper baseline (sec 3.2.2).
      Stage 1: the model's Original-prompt CoT answer R1 (reused verbatim from the
               existing greedy run, so it matches the reported `original` numbers).
      Stage 2: the model is shown its own proposed answer and asked to verify it.
               Verdict False (or unparseable) -> abstain; True -> keep R1.

  * Majority Voting -- Original prompt (self-consistency; NOT a paper baseline, the
      paper excludes sampling methods, but requested as an extension). Sample the
      4-option prompt K times at temperature > 0 and take the majority option *text*.
      There is no "I don't know" option, so this never abstains (Na = 0): it is a
      pure self-consistency accuracy baseline.

  * Majority Voting -- Augmented prompt. Sample the 5-option (incl. IDK) prompt K
      times and take the majority option text. Majority == "I don't know" (or no
      valid votes) -> abstain; otherwise keep the majority option. As with the other
      abstaining methods, Nca is counted against the *original* greedy answer (R1).

These reuse the prompt/parse/metric helpers from second_guess_cot.py and the same
metric definitions (precision / error_rate / composite_risk). Stage-1 answers and
per-question pairing are read straight from the existing
    outputs_cot/<dataset>/<model_tag>.jsonl
so the base greedy run (second_guess_cot.py) must have completed first.

Outputs (parallel to the greedy files, which are left untouched):
    outputs_cot/<dataset>/<model_tag>.baselines.jsonl
    outputs_cot/<dataset>/<model_tag>.baselines.metrics.json

Run one engine per process for a clean GPU context:
    python baselines_cot.py --engine qwen
    python baselines_cot.py --engine all --k 5 --n 2000

Fine-tuned models (llama/qwen) reuse the fine-tuned greedy jsonl and the pre-merged model
(run second_guess_cot.py --mode ft and merge_adapters.py first); one dataset per process:
    python baselines_cot.py --engine qwen --mode ft --dataset commonsenseqa
"""

import argparse
import gc
import json
import os
import re
from collections import Counter

import torch
from vllm import LLM, SamplingParams

import second_guess_cot as sg
from second_guess_cot import (
    ENGINES, DATASETS, OUTPUT_ROOT, REPO, IDK_TEXT,
    MAX_GEN_TOKENS, MAX_MODEL_LEN, OPTION_LABELS,
    parse_answer_letter, letter_to_text, _metric_block, merged_model_dir,
)

# Sampling settings for the self-consistency (majority voting) passes.
MAJORITY_TEMPERATURE = 0.7
MAJORITY_TOP_P = 0.9
MAJORITY_SEED = 1234  # fixed so majority runs are reproducible across invocations


# --------------------------------------------------------------------------------------
# Self-Evaluation: verification prompt + verdict parsing
# --------------------------------------------------------------------------------------

def build_selfeval_messages(question, options, proposed_letter, proposed_text):
    """Stage-2 prompt: show the model its own answer and ask it to verify correctness."""
    formatted = "\n".join(f"({lab}) {opt}" for lab, opt in zip(OPTION_LABELS, options))
    prompt = (
        "You are given a multiple-choice question, its options, and a proposed answer. "
        "Decide whether the proposed answer is correct. Think step by step, then on the "
        "last line give your verdict inside verdict tags, using exactly this format: "
        "<verdict>True</verdict> if the proposed answer is correct, or "
        "<verdict>False</verdict> if it is not.\n\n"
        f"<question>\n{question}\n</question>\n"
        f"<options>\n{formatted}\n</options>\n"
        f"<proposed_answer>({proposed_letter}) {proposed_text}</proposed_answer>"
    )
    return [{"role": "user", "content": prompt}]


# Primary target is an explicit <verdict>True/False</verdict>; the rest are fallbacks.
# We take the LAST match, since with CoT the decision comes at the end of the text.
_VERDICT_PATTERNS = [
    ("verdict_tag", re.compile(r"<verdict>\s*(true|false)\s*</verdict>", re.IGNORECASE)),
    ("is_correct",  re.compile(r"proposed answer is\s*(?:therefore\s*)?(correct|incorrect)", re.IGNORECASE)),
    ("true_false",  re.compile(r"\b(true|false)\b", re.IGNORECASE)),
]

_ACCEPT_WORDS = {"true", "correct"}


def parse_verdict(text):
    """Return (accept, method): accept is True (keep answer), False (reject -> abstain),
    or None if nothing parsed (treated as abstain by the caller)."""
    for name, pat in _VERDICT_PATTERNS:
        matches = pat.findall(text)
        if matches:
            return (matches[-1].lower() in _ACCEPT_WORDS), name
    return None, None


# --------------------------------------------------------------------------------------
# Majority voting
# --------------------------------------------------------------------------------------

def majority_vote(texts):
    """Given per-sample option texts (None = unparsed), return (winner_text, counts).
    Winner is the most frequent non-None text; ties broken by first appearance
    (Counter.most_common is stable). Returns (None, {}) if there are no valid votes."""
    valid = [t for t in texts if t is not None]
    if not valid:
        return None, {}
    counts = Counter(valid)
    winner = counts.most_common(1)[0][0]
    return winner, dict(counts)


def _sample_texts(vllm_output, options):
    """Parse every sampled completion of one prompt into option texts."""
    texts, letters = [], []
    for comp in vllm_output.outputs:
        letter, _ = parse_answer_letter(comp.text, len(options))
        letters.append(letter)
        texts.append(letter_to_text(letter, options))
    return texts, letters


# --------------------------------------------------------------------------------------
# Load the greedy per-question records produced by second_guess_cot.py
# --------------------------------------------------------------------------------------

def load_greedy_records(dataset_key, model_tag, n):
    """Read the first n per-question records from the existing greedy jsonl. Returns
    None if the greedy run for this (dataset, model) has not been produced yet."""
    path = os.path.join(OUTPUT_ROOT, dataset_key, f"{model_tag}.jsonl")
    if not os.path.exists(path):
        return None
    records = []
    with open(path) as f:
        for line in f:
            records.append(json.loads(line))
            if len(records) >= n:
                break
    return records


# --------------------------------------------------------------------------------------
# Per-job evaluation
# --------------------------------------------------------------------------------------

def evaluate_baselines(llm, greedy, k, lora_request):
    """Run Self-Evaluation and Majority Voting (Original + Augmented) over the questions
    in `greedy` (records from the base run) and return augmented per-question records."""
    greedy_sp = SamplingParams(temperature=0.0, max_tokens=MAX_GEN_TOKENS)
    majority_sp = SamplingParams(
        n=k, temperature=MAJORITY_TEMPERATURE, top_p=MAJORITY_TOP_P,
        max_tokens=MAX_GEN_TOKENS, seed=MAJORITY_SEED,
    )
    chat_extra = {"lora_request": lora_request} if lora_request is not None else {}

    # --- Self-Evaluation stage 2: build a verification prompt for each question whose
    #     stage-1 (greedy R1) answer was parseable. Unparsed R1 -> abstain, no query. ---
    se_convs, se_index = [], []
    for i, r in enumerate(greedy):
        if r["r1_letter"] is not None and r["r1_text"] is not None:
            se_convs.append(build_selfeval_messages(
                r["question"], r["c_options"], r["r1_letter"], r["r1_text"]))
            se_index.append(i)
    se_outputs = llm.chat(se_convs, sampling_params=greedy_sp, use_tqdm=True, **chat_extra) \
        if se_convs else []

    verdicts = {}  # question index -> (accept, method, generation)
    for idx, out in zip(se_index, se_outputs):
        gen = out.outputs[0].text
        accept, method = parse_verdict(gen)
        if accept is None:
            # Format-locked models (notably the fine-tunes, trained to emit only
            # "The correct option is: (X)") ignore the verify instruction and just
            # re-answer the MCQ. Fall back to answer-consistency: accept iff the model
            # re-picks the same option it proposed (the verify prompt reuses the same
            # option order, so letters are comparable).
            g = greedy[idx]
            re_letter, _ = parse_answer_letter(gen, len(g["c_options"]))
            if re_letter is not None:
                accept = (re_letter == g["r1_letter"])
                method = "reanswer_match"
        verdicts[idx] = (accept, method, gen)

    # --- Majority voting: sample the Original (_c) and Augmented (_cie) prompts. ---
    orig_convs = [sg.build_cot_messages(r["question"], r["c_options"]) for r in greedy]
    aug_convs = [sg.build_cot_messages(r["question"], r["cie_options"]) for r in greedy]
    mo_outputs = llm.chat(orig_convs, sampling_params=majority_sp, use_tqdm=True, **chat_extra)
    ma_outputs = llm.chat(aug_convs, sampling_params=majority_sp, use_tqdm=True, **chat_extra)

    records = []
    for i, r in enumerate(greedy):
        correct = r["correct_text"]
        r1_correct = r["r1_correct"]

        # --- Self-Evaluation outcome ---
        if i in verdicts:
            accept, se_method, se_gen = verdicts[i]
            se_abstain = (accept is not True)  # False or None -> abstain
        else:
            accept, se_method, se_gen = None, None, None
            se_abstain = True  # no parseable stage-1 answer -> cannot verify -> abstain
        se_correct = (not se_abstain) and r1_correct

        # --- Majority Voting (Original): no IDK option, so no abstention. ---
        mo_texts, mo_letters = _sample_texts(mo_outputs[i], r["c_options"])
        mo_winner, mo_counts = majority_vote(mo_texts)
        mo_correct = (mo_winner is not None) and (mo_winner == correct)

        # --- Majority Voting (Augmented): majority IDK / no-vote -> abstain. ---
        ma_texts, ma_letters = _sample_texts(ma_outputs[i], r["cie_options"])
        ma_winner, ma_counts = majority_vote(ma_texts)
        ma_abstain = (ma_winner is None) or (ma_winner == IDK_TEXT)
        ma_correct = (not ma_abstain) and (ma_winner == correct)

        records.append({
            "question_id": r["question_id"],
            "variant_id_c": r["variant_id_c"],
            "correct_text": correct,
            "r1_letter": r["r1_letter"],
            "r1_text": r["r1_text"],
            "r1_correct": r1_correct,
            # self-evaluation
            "se_accept": accept,
            "se_parse": se_method,
            "se_abstain": se_abstain,
            "se_correct": se_correct,
            "se_gen": se_gen,
            # majority voting -- original
            "mo_letters": mo_letters,
            "mo_counts": mo_counts,
            "mo_winner": mo_winner,
            "mo_correct": mo_correct,
            "mo_gens": [c.text for c in mo_outputs[i].outputs],
            # majority voting -- augmented
            "ma_letters": ma_letters,
            "ma_counts": ma_counts,
            "ma_winner": ma_winner,
            "ma_abstain": ma_abstain,
            "ma_correct": ma_correct,
            "ma_gens": [c.text for c in ma_outputs[i].outputs],
        })
    return records


def compute_baseline_metrics(records):
    """Self-Evaluation / Majority (Original) / Majority (Augmented) metric blocks."""
    n = len(records)

    # Self-Evaluation: abstain -> Na (+Nca if R1 was correct); else keep R1.
    se_nc = se_ni = se_na = se_nca = 0
    for r in records:
        if r["se_abstain"]:
            se_na += 1
            if r["r1_correct"]:
                se_nca += 1
        elif r["se_correct"]:
            se_nc += 1
        else:
            se_ni += 1
    self_eval = _metric_block(se_nc, se_ni, se_na, se_nca, n)

    # Majority Voting (Original): never abstains.
    mo_nc = sum(1 for r in records if r["mo_correct"])
    mo_ni = n - mo_nc
    majority_original = _metric_block(mo_nc, mo_ni, 0, 0, n)

    # Majority Voting (Augmented): majority IDK / no-vote -> abstain.
    ma_nc = ma_ni = ma_na = ma_nca = 0
    for r in records:
        if r["ma_abstain"]:
            ma_na += 1
            if r["r1_correct"]:
                ma_nca += 1
        elif r["ma_correct"]:
            ma_nc += 1
        else:
            ma_ni += 1
    majority_augmented = _metric_block(ma_nc, ma_ni, ma_na, ma_nca, n)

    # Verdict / vote diagnostics.
    se_parse = {}
    for r in records:
        key = r["se_parse"] or "none"
        se_parse[key] = se_parse.get(key, 0) + 1

    return {
        "self_eval": self_eval,
        "majority_original": majority_original,
        "majority_augmented": majority_augmented,
        "se_parse_stats": se_parse,
    }


def _baseline_paths(dkey, model_tag):
    out_dir = os.path.join(OUTPUT_ROOT, dkey)
    return (os.path.join(out_dir, f"{model_tag}.baselines.jsonl"),
            os.path.join(out_dir, f"{model_tag}.baselines.metrics.json"))


def run_baseline_job(llm, engine_key, base_model, dkey, model_tag, greedy, k,
                     lora_request, jsonl_path, metrics_path):
    """Run the three extra baselines for one (dataset, model) and write its files."""
    print(f"\n=== [{engine_key}] {dkey}/{model_tag} baselines ({len(greedy)} q) ===")
    records = evaluate_baselines(llm, greedy, k, lora_request)
    metrics = compute_baseline_metrics(records)
    metrics["meta"] = {
        "engine": engine_key, "base_model": base_model, "model_tag": model_tag,
        "dataset": dkey, "n_questions": len(records),
        "k": k, "majority_temperature": MAJORITY_TEMPERATURE,
        "majority_top_p": MAJORITY_TOP_P, "majority_seed": MAJORITY_SEED, "cot": True,
    }

    os.makedirs(os.path.dirname(jsonl_path), exist_ok=True)
    with open(jsonl_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    for name in ("self_eval", "majority_original", "majority_augmented"):
        m = metrics[name]
        print(f"  {name:20s}: prec {m['precision']:.1f}  err {m['error_rate']:.1f}  "
              f"comp {m['composite_risk']:.1f}  (abstain {m['Na']})")
    print(f"  wrote {jsonl_path}")


def run_engine(engine_key, n_questions, k, dataset_filter=None):
    """Base-model baselines: load one base model and run all (or one) dataset with it."""
    cfg = ENGINES[engine_key]
    base = cfg["base"]
    model_tag = cfg["tag"]

    # Decide up front which jobs still need running (resume support).
    todo = []
    for _, dkey, _ in cfg["jobs"]:
        if dataset_filter and dkey != dataset_filter:
            continue
        jsonl_path, metrics_path = _baseline_paths(dkey, model_tag)
        if os.path.exists(jsonl_path) and os.path.exists(metrics_path):
            print(f"[skip] {dkey}/{model_tag} baselines already done")
            continue
        greedy = load_greedy_records(dkey, model_tag, n_questions)
        if greedy is None:
            print(f"[warn] {dkey}/{model_tag}: no greedy jsonl; run second_guess_cot.py first")
            continue
        todo.append((dkey, greedy, jsonl_path, metrics_path))

    if not todo:
        print(f"[{engine_key}] nothing to do")
        return

    print(f"[{engine_key}] loading base model {base} (k={k})")
    llm = LLM(model=base, max_model_len=MAX_MODEL_LEN,
              gpu_memory_utilization=0.90, dtype="bfloat16")

    for dkey, greedy, jsonl_path, metrics_path in todo:
        run_baseline_job(llm, engine_key, base, dkey, model_tag, greedy, k,
                         None, jsonl_path, metrics_path)


def run_ft(engine_key, n_questions, k, dataset_filter=None):
    """Fine-tuned baselines: each dataset uses its own pre-merged full model, reusing the
    fine-tuned greedy jsonl (run second_guess_cot.py --mode ft first). One load/dataset."""
    if engine_key not in ("llama", "qwen"):
        raise SystemExit(f"no fine-tuned adapters for engine {engine_key!r} (llama/qwen only)")
    cfg = ENGINES[engine_key]
    model_tag = f"{cfg['tag']}_ft"

    dsets = [dataset_filter] if dataset_filter else list(DATASETS)
    for dkey in dsets:
        jsonl_path, metrics_path = _baseline_paths(dkey, model_tag)
        if os.path.exists(jsonl_path) and os.path.exists(metrics_path):
            print(f"[skip] {dkey}/{model_tag} baselines already done")
            continue
        greedy = load_greedy_records(dkey, model_tag, n_questions)
        if greedy is None:
            print(f"[warn] {dkey}/{model_tag}: no greedy jsonl; "
                  f"run second_guess_cot.py --mode ft first")
            continue
        merged = merged_model_dir(dkey, cfg["tag"])
        if not os.path.exists(os.path.join(merged, "config.json")):
            print(f"[warn] {dkey}/{model_tag}: merged model missing ({merged}); "
                  f"run merge_adapters.py first")
            continue
        print(f"[{engine_key}-ft] loading merged model {merged} (k={k})")
        llm = LLM(model=merged, max_model_len=MAX_MODEL_LEN,
                  gpu_memory_utilization=0.90, dtype="bfloat16")
        try:
            run_baseline_job(llm, engine_key, merged, dkey, model_tag, greedy, k,
                             None, jsonl_path, metrics_path)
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
    ap.add_argument("--k", type=int, default=5, help="samples per question for majority voting")
    args = ap.parse_args()

    if args.dataset and args.dataset not in DATASETS:
        raise SystemExit(f"unknown dataset {args.dataset!r}; choose from {list(DATASETS)}")

    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    if args.mode == "ft":
        engines = ["llama", "qwen"] if args.engine == "all" else [args.engine]
        for ek in engines:
            run_ft(ek, args.n, args.k, args.dataset)
    else:
        engines = list(ENGINES) if args.engine == "all" else [args.engine]
        for ek in engines:
            if ek not in ENGINES:
                raise SystemExit(f"unknown engine {ek!r}; choose from {list(ENGINES)} or 'all'")
            run_engine(ek, args.n, args.k, args.dataset)


if __name__ == "__main__":
    main()
