# src/distinct2.py  -- output diversity (distinct-2) vs accuracy (pass@1) per generation. No GPU needed.
#   python distinct2.py --runs none none_cumulative
#   python distinct2.py --runs none none_s1 none_s2 --average      # also the mean of per-seed ratios
#   python distinct2.py --runs none --sets humaneval mbpp_test setB --boot 0
# Reads samples that are already saved: results/<run>/gen{g}_<set>.jsonl (eval.py) and
# pools/<run>/gen{g}_setB.jsonl (make_pool.py). Writes results/<run>/distinct2.json. (diversity.py is the AST metric and the diversity selectors.)
#
# distinct-2 = unique token bigrams / total bigrams over the extracted code of every sample a
# generation wrote for one set. Bigrams don't cross sample boundaries. Tokens come from Python's
# tokenizer with comments and layout tokens dropped, so formatting and comments don't count.
# Columns:
#   d2         distinct-2 as defined above (the hypothesis metric)
#   d2_fixed   distinct-2 over random subsets with the same number of bigrams for every generation
#              and run; plain d2 rises when outputs get shorter, so check that the two agree
#   d2_within  distinct-2 among each problem's own samples, averaged over problems
#   tokens     mean tokens per sample
#   pass@1     mean fraction of passing samples per problem (same as eval.py's pass@1)
#   D/D0 A/A0  d2 and pass@1 as a fraction of generation 0
# --boot N resamples problems N times, using the same draw for every generation, and reports 95%
# intervals for D/D0 and A/A0 and the share of draws where D/D0 < A/A0.
import io, re, os, glob, json, tokenize, argparse
import numpy as np

SKIP = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
        tokenize.ENCODING, tokenize.ENDMARKER}
FALLBACK = re.compile(r"\w+|[^\w\s]")
fallbacks = 0

def code_tokens(code):
    global fallbacks
    try:
        return [t.string for t in tokenize.generate_tokens(io.StringIO(code).readline)
                if t.type not in SKIP]
    except Exception:                                # unfinished code: split on words and symbols
        fallbacks += 1
        return FALLBACK.findall(re.sub(r"#[^\n]*", "", code))

def sample_path(run, s, g):
    return f"pools/{run}/gen{g}_setB.jsonl" if s == "setB" else f"results/{run}/gen{g}_{s}.jsonl"

def gens_of(run, s):
    pat = sample_path(run, s, "*")
    return sorted(int(re.search(r"gen(\d+)_", p).group(1)) for p in glob.glob(pat))

def load(run, s, vocab):
    """-> {gen: list of problems}, each problem = (per-sample bigram id arrays, pass fraction, tokens).
    Only problems present in every generation are kept, in the same order."""
    gens = gens_of(run, s)
    if 0 not in gens:
        return None
    rows = {}
    for g in gens:
        rows[g] = {}
        for l in open(sample_path(run, s, g)):
            r = json.loads(l)
            rows[g][r["problem_id"]] = r
    ids = sorted(set.intersection(*(set(r) for r in rows.values())), key=str)
    out = {}
    for g in gens:
        probs = []
        for pid in ids:
            r = rows[g][pid]
            arrs, ntok = [], 0
            for c in r["code"]:
                t = code_tokens(c)
                ntok += len(t)
                arrs.append(np.array([vocab.setdefault(b, len(vocab)) for b in zip(t, t[1:])],
                                     dtype=np.int64))
            probs.append((arrs, sum(r["passed"]) / len(r["passed"]), ntok, len(r["code"])))
        out[g] = probs
    return out

def summarize(probs, budget, rng, reps):
    samples = [a for arrs, *_ in probs for a in arrs]
    allb = np.concatenate(samples)
    within = [len(np.unique(np.concatenate(arrs))) / sum(map(len, arrs))
              for arrs, *_ in probs if sum(map(len, arrs))]
    fixed = []
    for _ in range(reps):                            # shuffle samples, keep the first `budget` bigrams
        order = rng.permutation(len(samples))
        sub = np.concatenate([samples[i] for i in order])[:budget]
        fixed.append(len(np.unique(sub)) / budget)
    return {"d2": len(np.unique(allb)) / max(len(allb), 1),
            "d2_fixed": float(np.mean(fixed)),
            "d2_within": float(np.mean(within)),
            "tokens": sum(p[2] for p in probs) / sum(p[3] for p in probs),
            "pass@1": float(np.mean([p[1] for p in probs])),
            "problems": len(probs), "bigrams": int(len(allb))}

def bootstrap(data, n, rng):
    """Same problem draw for every generation. -> {gen: (D/D0 draws, A/A0 draws)}"""
    gens = sorted(data)
    P = len(data[0])
    uniq = {g: [np.unique(np.concatenate(arrs)) for arrs, *_ in data[g]] for g in gens}
    tot = {g: np.array([sum(map(len, arrs)) for arrs, *_ in data[g]]) for g in gens}
    acc = {g: np.array([p[1] for p in data[g]]) for g in gens}
    d = {g: np.empty(n) for g in gens}
    a = {g: np.empty(n) for g in gens}
    for b in range(n):
        idx = rng.integers(0, P, P)
        for g in gens:
            d[g][b] = len(np.unique(np.concatenate([uniq[g][i] for i in idx]))) / tot[g][idx].sum()
            a[g][b] = acc[g][idx].mean()
    return {g: (d[g] / d[0], a[g] / a[0]) for g in gens}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["none"])
    ap.add_argument("--sets", nargs="+", default=["humaneval", "mbpp_test"],
                    choices=["humaneval", "mbpp_test", "setB"])
    ap.add_argument("--average", action="store_true")   # runs are seeds of one condition
    ap.add_argument("--boot", type=int, default=1000)   # 0 to skip the bootstrap
    ap.add_argument("--reps", type=int, default=20)     # random subsets for d2_fixed
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    report = {run: {} for run in args.runs}
    for s in args.sets:
        vocab = {}
        data = {run: load(run, s, vocab) for run in args.runs}
        data = {run: d for run, d in data.items() if d}
        if not data:
            print(f"{s}: no samples found, skipping")
            continue
        # one bigram budget per set, so d2_fixed compares like with like across generations and runs
        budget = min(sum(len(a) for arrs, *_ in probs for a in arrs)
                     for d in data.values() for probs in d.values())
        for run, d in data.items():
            rows = {g: summarize(probs, budget, rng, args.reps) for g, probs in d.items()}
            for g, m in rows.items():
                m["D/D0"] = m["d2"] / rows[0]["d2"]
                m["A/A0"] = m["pass@1"] / rows[0]["pass@1"]
            boot = bootstrap(d, args.boot, rng) if args.boot else None
            if boot:
                for g, (db, ab) in boot.items():
                    rows[g].update({"D/D0_ci": list(np.percentile(db, [2.5, 97.5])),
                                    "A/A0_ci": list(np.percentile(ab, [2.5, 97.5])),
                                    "P(D/D0<A/A0)": float(np.mean(db < ab))})
            report[run][s] = rows
            print(f"\n{run} · {s}  ({rows[0]['problems']} problems, d2_fixed budget {budget} bigrams)")
            hdr = f"  {'gen':>3}  {'d2':>6} {'d2_fix':>6} {'d2_in':>6} {'tokens':>6} {'pass@1':>6}  " \
                  f"{'D/D0':>5} {'A/A0':>5}  D<A"
            if boot:
                hdr += f"   {'D/D0 95% CI':>13} {'A/A0 95% CI':>13} P(D<A)"
            print(hdr)
            for g, m in rows.items():
                line = (f"  {g:>3}  {m['d2']:6.3f} {m['d2_fixed']:6.3f} {m['d2_within']:6.3f} "
                        f"{m['tokens']:6.1f} {m['pass@1']:6.3f}  {m['D/D0']:5.3f} {m['A/A0']:5.3f}  "
                        f"{'yes' if g and m['D/D0'] < m['A/A0'] else ('-' if not g else 'no')}")
                if boot and g:
                    lo, hi = m["D/D0_ci"]; alo, ahi = m["A/A0_ci"]
                    line += f"   {lo:.3f}–{hi:.3f}   {alo:.3f}–{ahi:.3f}   {m['P(D/D0<A/A0)']:.2f}"
                print(line)

        if args.average and len(data) > 1:              # mean of each seed's own ratios
            gens = sorted(set.intersection(*(set(report[r][s]) for r in data)))
            print(f"\nmean over {len(data)} runs · {s}")
            print(f"  {'gen':>3}  {'D/D0':>5} {'A/A0':>5}  D<A")
            for g in gens:
                dm = np.mean([report[r][s][g]["D/D0"] for r in data])
                am = np.mean([report[r][s][g]["A/A0"] for r in data])
                print(f"  {g:>3}  {dm:5.3f} {am:5.3f}  {'-' if not g else ('yes' if dm < am else 'no')}")

    for run, sets in report.items():
        if sets:
            os.makedirs(f"results/{run}", exist_ok=True)
            json.dump({s: {f"gen{g}": m for g, m in rows.items()} for s, rows in sets.items()},
                      open(f"results/{run}/distinct2.json", "w"), indent=2)
    if fallbacks:
        print(f"\n{fallbacks} samples didn't tokenize as Python and were split on words and symbols")

if __name__ == "__main__":
    main()
