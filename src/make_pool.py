# src/make_pool.py  -- sample n solutions per Set A/B problem with vLLM and label them with the unit tests
# writes after every chunk and resumes on rerun, like eval.py. run_loop.py calls this once per generation.
#   smoke test:     python make_pool.py --run smoke --limit 20
#   gen 0, Set A:   python make_pool.py --set A          (labeled data for the classifier)
#   gen 1+:         python make_pool.py --gen 1 --adapter adapters/none/gen1
import os, json, time, argparse
from concurrent.futures import ThreadPoolExecutor
from datasets import load_dataset
from prompts import mbpp_prompt
from extract import extract_code
from sandbox import run_tests
from vllm_gen import load_engine, generate

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=int, default=0)        # generation doing the sampling (0 = base model)
    ap.add_argument("--run", default="none")             # output folder, usually the selection strategy
    ap.add_argument("--adapter", default=None)           # LoRA adapter dir for gen >= 1
    ap.add_argument("--set", choices=["A", "B"], default="B")
    ap.add_argument("--limit", type=int, default=None)   # first N problems only, for timing
    ap.add_argument("--n", type=int, default=5)          # samples per problem
    ap.add_argument("--chunk", type=int, default=64)     # problems per vLLM call / checkpoint
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # Set A/B ids come from make_split.py, drawn from MBPP train + validation
    split = json.load(open("data/split.json"))
    ids = set(split[f"set_{args.set}"])
    ds = load_dataset("google-research-datasets/mbpp", "full")
    exs = sorted((dict(e, id=e["task_id"]) for s in ("train", "validation") for e in ds[s]
                  if e["task_id"] in ids), key=lambda e: e["id"])[:args.limit]

    out_dir = f"pools/{args.run}"
    os.makedirs(out_dir, exist_ok=True)
    name = f"gen{args.gen}_set{args.set}"
    path = f"{out_dir}/{name}.jsonl"
    done = set()
    if os.path.exists(path):                             # resume: skip finished problems
        for l in open(path):
            done.add(json.loads(l)["problem_id"])
        print(f"{name}: resuming, {len(done)} already done", flush=True)
    todo = [e for e in exs if e["id"] not in done]

    llm = load_engine(lora=args.adapter is not None) if todo else None
    start = time.time()
    with open(path, "a") as f:
        for i in range(0, len(todo), args.chunk):
            batch = todo[i:i + args.chunk]
            prompts = [mbpp_prompt(e) for e in batch]
            outs = generate(llm, prompts, args.n, args.adapter, args.seed)
            jobs = []                                    # (code, tests) for every sample in the chunk
            for e, samples in zip(batch, outs):
                tests = e["test_setup_code"] + "\n" + "\n".join(e["test_list"])
                jobs += [(extract_code(s), tests) for s in samples]
            with ThreadPoolExecutor(8) as pool:
                passed = list(pool.map(lambda j: run_tests(*j), jobs))
            for k, (e, p, samples) in enumerate(zip(batch, prompts, outs)):
                sl = slice(k * args.n, (k + 1) * args.n)
                # prompt is stored so the LoRA trainer can rebuild the chat input exactly
                r = {"problem_id": e["id"], "prompt": p, "raw": samples,
                     "code": [c for c, _ in jobs[sl]], "passed": passed[sl]}
                f.write(json.dumps(r) + "\n")
            f.flush()                                    # checkpoint after every chunk
            n_done = i + len(batch)
            per = (time.time() - start) / n_done
            print(f"{name}: {len(done) + n_done}/{len(exs)}  {per:.2f}s/problem  "
                  f"eta {per * (len(todo) - n_done) / 60:.1f} min", flush=True)

    rows = [json.loads(l) for l in open(path)]
    flat = [p for r in rows for p in r["passed"]]
    summary = {"gen": args.gen, "adapter": args.adapter, "n": args.n, "seed": args.seed,
               "problems": len(rows), "samples": len(flat),
               "sample_pass_rate": sum(flat) / max(len(flat), 1),
               "problems_with_a_pass": sum(any(r["passed"]) for r in rows)}
    if todo:                                             # timing estimate for the full set
        per = (time.time() - start) / len(todo)
        summary["sec_per_problem"] = per
        summary[f"est_min_full_set_{args.set}"] = per * len(ids) / 60
    json.dump(summary, open(f"{out_dir}/{name}_summary.json", "w"), indent=2)
    print(summary)

if __name__ == "__main__":     # spawn re-imports this file, so the body must not run on import
    main()
