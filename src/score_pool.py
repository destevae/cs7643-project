# src/score_pool.py  -- score every sample in a pool with the frozen classifier
#   python score_pool.py --pool pools/learned-exec_cumulative-total_cumulative/gen0_setB.jsonl
# Writes <pool>_scores.json: {"scores": {problem_id: [p per sample]}, plus how well the scores
# agree with the unit tests on this pool}. The tests are only used for that report, never to
# select. run_loop.py calls this before training a learned or soft round.
import json, argparse
import torch
from sklearn.metrics import roc_auc_score
from classifier import problem_texts, flatten, load, predict

ap = argparse.ArgumentParser()
ap.add_argument("--pool", required=True)
ap.add_argument("--classifier", default="classifier")
args = ap.parse_args()

rows = [json.loads(l) for l in open(args.pool)]
data = flatten(rows, problem_texts())
tok, model = load(args.classifier, "cuda" if torch.cuda.is_available() else "cpu")
p = predict(tok, model, [d[2] for d in data], [d[3] for d in data])

scores = {r["problem_id"]: [] for r in rows}
for d, pi in zip(data, p):
    scores[d[0]].append(pi)
y = [int(d[4]) for d in data]
report = {"classifier": args.classifier, "samples": len(y), "pass_rate": sum(y) / len(y),
          "auc": roc_auc_score(y, p) if 0 < sum(y) < len(y) else None,
          "acc@0.5": sum((pi >= 0.5) == yi for pi, yi in zip(p, y)) / len(y),
          "mean_score": sum(p) / len(p)}
print(report)
json.dump(dict(report, scores=scores), open(args.pool.replace(".jsonl", "_scores.json"), "w"))
