# src/run_loop.py  -- recursive self-training on Set B
# Each round: generation g samples a pool (make_pool.py), then a fresh LoRA on the base model is
# trained on it (train_lora.py), and that adapter is generation g+1. Gen 0 is the base model.
# With --cumulative, generation g+1 continues training from generation g's adapter instead.
# After the last round, the final generation samples one more pool so it gets measured too,
# then eval.py scores every generation on the held-out sets (results/<run>/metrics.json).
#   python run_loop.py --rounds 5 --n 5 --strategy none
# Every step is skipped if its output already exists, so rerunning the same command continues.
import os, sys, json, argparse, subprocess

ap = argparse.ArgumentParser()
ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--n", type=int, default=5)          # samples per problem
# keep these choices in step with FILTERS / MATCH_BY in train_lora.py
ap.add_argument("--strategy", choices=["none", "exec", "random", "learned", "soft", "diverse", "diverse_exec"],
                default="none")
ap.add_argument("--m", type=int, default=2)          # diverse / diverse_exec only
# learned / soft score each pool with the frozen classifier first (score_pool.py). learned keeps
# the top-scoring samples, sized by --match / --match_by like random; soft weights every sample.
ap.add_argument("--classifier", default="classifier")
# random only, see train_lora.py: --match names the run to compare against (a folder in
# adapters/, default exec, or exec_cumulative with --cumulative). Each round, random trains on as
# many samples as that run trained on in the same round, in total or per problem. That run has
# to be finished first, for at least as many rounds. --keep_frac keeps a fixed fraction instead.
ap.add_argument("--match", default=None)
ap.add_argument("--match_by", choices=["total", "problem"], default=None)
ap.add_argument("--keep_frac", type=float, default=None)
ap.add_argument("--run", default=None)               # output folder name, defaults to the strategy
ap.add_argument("--seed", type=int, default=0)       # generation g uses seed + g
ap.add_argument("--limit", type=int, default=None)   # first N Set B problems only, for a smoke test
ap.add_argument("--skip_eval", action="store_true")  # stop after the pools; run eval.py later
ap.add_argument("--cumulative", action="store_true") # carry LoRA weights over between generations
# batch size 1 x 16 accumulation steps (same effective batch of 16) with gradient checkpointing,
# for runs that run out of GPU memory in training, e.g. the n=10, temperature 1.1 runs
ap.add_argument("--low_mem", action="store_true")
args = ap.parse_args()
if args.strategy == "learned":
    if args.keep_frac is not None:
        sys.exit("--keep_frac only applies to --strategy random")
    args.match = args.match or ("exec_cumulative" if args.cumulative else "exec")
    args.match_by = args.match_by or "total"
    name = f"learned-{args.match}-{args.match_by}"
elif args.strategy != "random":
    if args.match or args.match_by or args.keep_frac is not None:
        sys.exit("--match, --match_by and --keep_frac only apply to --strategy random or learned")
    name = (f"diverse{args.m}" if args.strategy == "diverse" else
            f"diverse{args.m}-exec" if args.strategy == "diverse_exec" else args.strategy)
elif args.keep_frac is not None:
    if args.match or args.match_by:
        sys.exit("use either --keep_frac or --match/--match_by")
    name = f"random-{args.keep_frac}"
else:
    args.match = args.match or ("exec_cumulative" if args.cumulative else "exec")
    args.match_by = args.match_by or "total"
    name = f"random-{args.match}-{args.match_by}"    # e.g. random-exec-total
# every setting gets its own default folder, so one run can never resume from another's outputs
run = args.run or (f"{name}_cumulative" if args.cumulative else name)
n_set_b = len(json.load(open("data/split.json"))["set_B"])
if args.limit:
    n_set_b = min(n_set_b, args.limit)
def match_ref(g):
    """What round g matches: the adapter the --match run trained this round, or, for an exec run
    whose adapters aren't here (adapters/ isn't in git), the committed pool that adapter trained on.
    None if neither exists."""
    adapter = f"adapters/{args.match}/gen{g + 1}"
    if os.path.exists(f"{adapter}/train_config.json"):
        return adapter
    pool = f"pools/{args.match}/gen{g}_setB.jsonl"
    if args.match.split("_")[0] == "exec" and os.path.exists(pool):
        return pool
    return None

if args.match:                                       # check up front, not hours in
    missing = [g + 1 for g in range(args.rounds) if match_ref(g) is None]
    if missing:
        sys.exit(f"--match {args.match}: generations {missing} aren't trained yet; "
                 f"finish that run for {args.rounds} rounds first")

def random_flags(g):
    if args.keep_frac is not None:
        return ["--keep_frac", str(args.keep_frac)]
    if args.match:
        return ["--match", match_ref(g), "--match_by", args.match_by]
    return []

def step(*cmd):
    # separate process per step, so vLLM's GPU memory is freed before training starts
    print(">>", " ".join(cmd), flush=True)
    subprocess.run([sys.executable, *cmd], check=True)

def pool_done(g):
    p = f"pools/{run}/gen{g}_setB_summary.json"
    return os.path.exists(p) and json.load(open(p))["problems"] == n_set_b

for g in range(args.rounds + 1):
    adapter = f"adapters/{run}/gen{g}" if g > 0 else None
    if not pool_done(g):
        step("make_pool.py", "--gen", str(g), "--run", run, "--n", str(args.n),
             "--seed", str(args.seed + g), *(["--adapter", adapter] if adapter else []),
             *(["--limit", str(args.limit)] if args.limit else []))
    if g == args.rounds:
        break
    nxt = f"adapters/{run}/gen{g + 1}"
    scores = f"pools/{run}/gen{g}_setB_scores.json"
    if args.strategy in ("learned", "soft") and not os.path.exists(scores):
        step("score_pool.py", "--pool", f"pools/{run}/gen{g}_setB.jsonl",
             "--classifier", args.classifier)
    if not os.path.exists(f"{nxt}/train_config.json"):
        step("train_lora.py", "--pool", f"pools/{run}/gen{g}_setB.jsonl",
             "--strategy", args.strategy, "--out", nxt, "--seed", str(args.seed + g),
             *random_flags(g),
             *(["--m", str(args.m)] if args.strategy in ("diverse", "diverse_exec") else []),
             *(["--bs", "1", "--grad_accum", "16", "--grad_ckpt"] if args.low_mem else []),
             *(["--resume_from", adapter] if args.cumulative and adapter else []))

print(f"\n{run}: Set B pool results per generation")
for g in range(args.rounds + 1):
    s = json.load(open(f"pools/{run}/gen{g}_setB_summary.json"))
    print(f"  gen {g}: sample pass rate {s['sample_pass_rate']:.3f}, "
          f"problems with a pass {s['problems_with_a_pass']}/{s['problems']}")

if not args.skip_eval:                               # skips anything already saved in results/
    step("eval.py", "--run", run, "--n", str(args.n), "--seed", str(args.seed),
         *(["--limit", str(args.limit)] if args.limit else []))
