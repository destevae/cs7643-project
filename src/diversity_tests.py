# from diversity import diverse_indices, dist, struct_seq
# a = "def f(x):\n    return sorted(x)"
# b = "def g(lst):\n    '''doc'''\n    return sorted(lst)"
# c = "def f(x):\n    out=[]\n    for i in x:\n        out.append(i)\n    out.sort()\n    return out"
# print(dist(struct_seq(a), struct_seq(b)))   # should be 0.0 (rename + docstring only)
# print(dist(struct_seq(a), struct_seq(c)))   # clearly > 0
# print(diverse_indices([a, b, c, "def broken(:"], 2))   # [0, 2] or [1, 2], never 3

# import json
# from diversity import diverse_indices, diversity_stats
# rows = [json.loads(l) for l in open("src/pools/none_cumulative/gen1_setB.jsonl")]
# kept = [len(diverse_indices(r["code"], 2)) for r in rows]
# print(len(rows), "problems; kept counts:", {k: kept.count(k) for k in set(kept)})
# print("all-identical rate:", sum(diversity_stats(r["code"])["all_identical"] for r in rows) / len(rows))

import json, time
from diversity import diverse_indices
rows = [json.loads(l) for l in open("src/pools/none_cumulative/gen1_setB.jsonl")]
t = time.time()
out = [diverse_indices(r["code"] * 2, 2) for r in rows]
print(set(map(len, out)), f"{time.time()-t:.1f}s")   # expect {2}, a few seconds



# module load anaconda3
# conda activate collapse-vllm
# python -c "import peft, transformers, datasets, rapidfuzz; print('imports ok')"
# python - <<'EOF'
# import json, time
# from diversity import diverse_indices
# rows = [json.loads(l) for l in open("src/pools/none_cumulative/gen1_setB.jsonl")]
# t = time.time()
# out = [diverse_indices(r["code"] * 2, 2) for r in rows]   # 5 samples doubled to 10
# print(set(map(len, out)), f"{time.time()-t:.1f}s")        # expect {2} and a few seconds
# EOF