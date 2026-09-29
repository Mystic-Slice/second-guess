"""Measure model-load time and per-dataset generation throughput at a small N, then
extrapolate to the full N=1000 run. Reuses the real pipeline's prompt building so token
counts are representative. Writes nothing to outputs_cot/."""

import time
import argparse

from vllm import LLM, SamplingParams

import second_guess_cot as sg

PROBE_N = 64
FULL_N = 1000


def probe_engine(engine_key):
    cfg = sg.ENGINES[engine_key]
    base = cfg["base"]

    t0 = time.time()
    llm = LLM(model=base, max_model_len=sg.MAX_MODEL_LEN,
              gpu_memory_utilization=0.90, dtype="bfloat16")
    load_s = time.time() - t0

    sampling = SamplingParams(temperature=0.0, max_tokens=sg.MAX_GEN_TOKENS)
    results = []
    for dkey in sg.DATASETS:
        pairs = sg.build_pairs(sg.DATASETS[dkey], PROBE_N)
        convos = []
        for p in pairs:
            convos.append(sg.build_cot_messages(p["question"], p["c_options"]))
            convos.append(sg.build_cot_messages(p["question"], p["cie_options"]))

        t1 = time.time()
        outs = llm.chat(convos, sampling_params=sampling, use_tqdm=False)
        gen_s = time.time() - t1

        out_tokens = sum(len(o.outputs[0].token_ids) for o in outs)
        n_prompts = len(convos)
        results.append({
            "dataset": dkey, "n_pairs": len(pairs), "n_prompts": n_prompts,
            "gen_s": gen_s, "out_tokens": out_tokens,
            "tok_per_s": out_tokens / gen_s if gen_s else 0,
            "s_per_prompt": gen_s / n_prompts if n_prompts else 0,
        })

    return base, load_s, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, choices=list(sg.ENGINES))
    args = ap.parse_args()

    base, load_s, results = probe_engine(args.engine)
    scale = FULL_N / PROBE_N

    print("\n" + "=" * 78)
    print(f"ENGINE {args.engine}  ({base})")
    print(f"  model load: {load_s:.1f}s")
    total_full_gen = 0.0
    print(f"  {'dataset':<14} {'probe_gen_s':>11} {'tok/s':>8} "
          f"{'s/prompt':>9} {'-> full n=1000 gen':>20}")
    for r in results:
        full_gen = r["gen_s"] * scale
        total_full_gen += full_gen
        print(f"  {r['dataset']:<14} {r['gen_s']:>11.1f} {r['tok_per_s']:>8.0f} "
              f"{r['s_per_prompt']:>9.3f} {full_gen/60:>17.1f} min")
    full_total = load_s + total_full_gen
    print(f"  ---> full n=1000 all 4 datasets: gen {total_full_gen/60:.1f} min "
          f"+ load {load_s/60:.1f} min = {full_total/60:.1f} min")


if __name__ == "__main__":
    main()
