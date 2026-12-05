# src/diversity_metrics.py  -- every diversity metric for every run, in one file per run. No GPU needed.
#   python diversity_metrics.py                       # all runs found in results/
#   python diversity_metrics.py --runs none_cumulative exec_cumulative
# Reads the eval samples in results/<run>/gen{g}_<set>.jsonl and writes results/<run>/diversity.json:
#   {set: {"gen<g>": {metric: value}}}. The figures and tables should read these files, so every
#   number in the report comes from the same definitions.
# Metrics, per generation (all samples, pass or fail):
#   d2, d2_fixed, d2_within, tokens   distinct-2 and its length check, from distinct2.py
#                                     (d2 is the hypothesis metric)
#   ast_dist        mean pairwise structural distance among a problem's samples (diversity.py),
#                   averaged over problems. Problems with fewer than 2 parseable samples are skipped.
#   collapse_rate   share of problems whose parseable samples are all structurally identical
#   parse_rate      share of samples that parse as Python (struct_seq is None otherwise)
#   pass@1          mean fraction of passing samples per problem
# Note: the diverse / diverse_exec strategies select samples by the same structural distance, so
# ast_dist partly measures what they optimize. Use d2 as the primary metric when comparing them.
import os, re, glob, json, argparse
import numpy as np
from distinct2 import load, summarize
from diversity import diversity_stats

SETS = ["humaneval", "mbpp_test"]

def all_runs():
    return sorted({p.split("/")[1] for p in glob.glob("results/*/gen0_humaneval.jsonl")})

def ast_metrics(path):
    probs = [json.loads(l) for l in open(path)]
    stats = [diversity_stats(r["code"]) for r in probs]
    dists = [s["mean_dist"] for s in stats if s["mean_dist"] is not None]
    n_samples = sum(len(r["code"]) for r in probs)
    return {"ast_dist": float(np.mean(dists)) if dists else None,
            "collapse_rate": float(np.mean([s["all_identical"] for s in stats
                                             if s["mean_dist"] is not None])) if dists else None,
            "parse_rate": sum(s["parsed"] for s in stats) / n_samples,
            "ast_problems": len(dists)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=None)
    ap.add_argument("--reps", type=int, default=20)     # random subsets for d2_fixed
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    runs = args.runs or all_runs()
    rng = np.random.default_rng(args.seed)
    out = {run: {} for run in runs}
    for s in SETS:
        vocab = {}
        data = {run: load(run, s, vocab) for run in runs}
        data = {run: d for run, d in data.items() if d}
        # one bigram budget per set, shared by every run, so d2_fixed compares like with like
        budget = min(sum(len(a) for arrs, *_ in probs for a in arrs)
                     for d in data.values() for probs in d.values())
        for run, d in data.items():
            rows = {}
            for g, probs in d.items():
                m = summarize(probs, budget, rng, args.reps)
                m.update(ast_metrics(f"results/{run}/gen{g}_{s}.jsonl"))
                rows[f"gen{g}"] = m
            out[run][s] = rows
            print(f"{run:<55} {s:<10} gens {min(d)}-{max(d)}")
    for run, sets in out.items():
        if sets:
            json.dump(sets, open(f"results/{run}/diversity.json", "w"), indent=2)

if __name__ == "__main__":
    main()
