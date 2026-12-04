# src/eval.py  -- held-out eval (HumanEval + MBPP test) of every generation in a run
#   python eval.py --run none               # gen 0 plus every finished adapter
#   python eval.py --run none --gens 0 3    # only these generations
#   python eval.py --run smoke --limit 10   # first N problems of each set
# Samples go to results/<run>/gen<g>_<set>.jsonl and pass@k to results/<run>/metrics.json.
# Saves after every chunk, so rerunning the same command continues. Needs the vLLM env.
import os, re, glob, json, argparse, functools
from concurrent.futures import ThreadPoolExecutor
from datasets import load_dataset
from prompts import mbpp_prompt, humaneval_prompt
from extract import extract_code
from sandbox import run_tests
from metrics import mean_pass_at_k
from vllm_gen import load_engine, generate

engine = functools.cache(lambda: load_engine(lora=True))   # only start vLLM if there is work to do

def finished_gens(run):
    # train_config.json is written last by train_lora.py, so half-trained adapters don't count
    paths = glob.glob(f"adapters/{run}/gen*/train_config.json")
    return sorted([0] + [int(re.search(r"gen(\d+)/train_config", p).group(1)) for p in paths])

def evaluate(path, g, adapter, exs, make_prompt, make_program, args):
    done = {}
    if os.path.exists(path):                         # resume: load finished problems
        for l in open(path):
            r = json.loads(l)
            done[r["problem_id"]] = r
        print(f"{path}: resuming, {len(done)} already done", flush=True)
    todo = [e for e in exs if e["id"] not in done]
    with open(path, "a") as f:
        for i in range(0, len(todo), args.chunk):
            batch = todo[i:i + args.chunk]
            prompts = [make_prompt(e) for e in batch]
            # lora_id=g: vLLM caches adapters by id, so a shared id would reuse the first adapter
            outs = generate(engine(), prompts, args.n, adapter, args.seed, lora_id=g or 1)
            jobs = [make_program(e, extract_code(s)) for e, samples in zip(batch, outs) for s in samples]
            with ThreadPoolExecutor(8) as pool:
                passed = list(pool.map(lambda j: run_tests(*j), jobs))
            for k, (e, samples) in enumerate(zip(batch, outs)):
                sl = slice(k * args.n, (k + 1) * args.n)
                r = {"problem_id": e["id"], "raw": samples,
                     "code": [extract_code(s) for s in samples], "passed": passed[sl]}
                f.write(json.dumps(r) + "\n")
                done[e["id"]] = r
            f.flush()                                # checkpoint after every chunk
            print(f"{path}: {len(done)}/{len(exs)}", flush=True)
    res = {e["id"]: done[e["id"]]["passed"] for e in exs}   # ignore rows outside --limit
    return {"problems": len(res), "pass@1": mean_pass_at_k(res, 1),
            f"pass@{args.n}": mean_pass_at_k(res, args.n)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="none")             # same name as run_loop.py's --run
    ap.add_argument("--gens", type=int, nargs="+", default=None)   # default: all finished generations
    ap.add_argument("--limit", type=int, default=None)   # first N problems of each set
    ap.add_argument("--n", type=int, default=5)          # samples per problem
    ap.add_argument("--chunk", type=int, default=64)     # problems per vLLM call / checkpoint
    ap.add_argument("--seed", type=int, default=0)       # same seed for every generation
    args = ap.parse_args()

    gens = args.gens if args.gens is not None else finished_gens(args.run)
    adapters = {g: f"adapters/{args.run}/gen{g}" if g > 0 else None for g in gens}
    for g, a in adapters.items():                        # fail now, not hours into the eval
        if a and not os.path.exists(f"{a}/train_config.json"):
            raise SystemExit(f"gen {g}: no finished adapter at {a}")
    print(f"{args.run}: evaluating generations {gens}", flush=True)

    he = load_dataset("openai/openai_humaneval")["test"]
    he = [dict(e, id=e["task_id"]) for e in he][:args.limit]
    mb = load_dataset("google-research-datasets/mbpp", "full")["test"]
    mb = [dict(e, id=e["task_id"]) for e in mb][:args.limit]
    sets = [("humaneval", he, humaneval_prompt,
             lambda e, c: (e["prompt"] + "\n" + c, e["test"] + f"\ncheck({e['entry_point']})")),
            ("mbpp_test", mb, mbpp_prompt,
             lambda e, c: (c, e["test_setup_code"] + "\n" + "\n".join(e["test_list"])))]

    out_dir = f"results/{args.run}{os.environ.get('EVAL_TAG', '')}"
    os.makedirs(out_dir, exist_ok=True)
    metrics_path = f"{out_dir}/metrics.json"
    metrics = json.load(open(metrics_path)) if os.path.exists(metrics_path) else {}
    for g in gens:
        m = metrics.setdefault(f"gen{g}", {})
        m.update(adapter=adapters[g], n=args.n, seed=args.seed)
        for name, exs, make_prompt, make_program in sets:
            m[name] = evaluate(f"{out_dir}/gen{g}_{name}.jsonl", g, adapters[g], exs,
                               make_prompt, make_program, args)
            json.dump(metrics, open(metrics_path, "w"), indent=2)   # save partial summary

    print(f"\n{args.run}: held-out results per generation")
    for key in sorted(metrics, key=lambda k: int(k[3:])):
        cols = [f"{name} pass@1 {metrics[key][name]['pass@1']:.3f}, "
                f"pass@{args.n} {metrics[key][name][f'pass@{args.n}']:.3f}"
                for name, *_ in sets if name in metrics[key]]
        print(f"  {key}: " + "; ".join(cols))

if __name__ == "__main__":     # spawn re-imports this file, so the body must not run on import
    main()
