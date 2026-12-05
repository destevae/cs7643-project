# src/train_classifier.py  -- train the learned selector on Set A, then freeze it
# CodeBERT with a single-logit head predicts whether a solution passes its unit tests, from the
# problem description and the code alone. Labels come from Model 0's Set A pool:
#   python make_pool.py --set A --run setA                 # 100 problems x 5 samples, labeled
#   python train_classifier.py --pool pools/setA/gen0_setA.jsonl --out classifier
# 20% of the problems (all their samples) are held out for early stopping on validation AUC.
# Writes the best model to --out and its validation metrics to results/classifier/metrics.json.
import os, json, random, argparse
import torch
from sklearn.metrics import roc_auc_score
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          get_linear_schedule_with_warmup)
from classifier import BASE, problem_texts, flatten, encode, predict

ap = argparse.ArgumentParser()
ap.add_argument("--pool", default="pools/setA/gen0_setA.jsonl")
ap.add_argument("--out", default="classifier")
ap.add_argument("--val_frac", type=float, default=0.2)
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--patience", type=int, default=3)    # epochs without a better val AUC
ap.add_argument("--lr", type=float, default=2e-5)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

random.seed(args.seed)
torch.manual_seed(args.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"

rows = [json.loads(l) for l in open(args.pool)]
pids = sorted(r["problem_id"] for r in rows)
random.Random(args.seed).shuffle(pids)
val_pids = set(pids[:round(args.val_frac * len(pids))])   # split by problem, not by sample
data = flatten(rows, problem_texts())
train = [d for d in data if d[0] not in val_pids]
val = [d for d in data if d[0] in val_pids]
n_pos = sum(d[4] for d in train)
n_neg = len(train) - n_pos
print(f"train {len(train)} samples ({n_pos} pass), val {len(val)} samples "
      f"({sum(d[4] for d in val)} pass) from {len(val_pids)} problems", flush=True)

tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1).to(device)
# weight the positive class by neg/pos, so an imbalanced pool doesn't push every score one way
loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / max(n_pos, 1), device=device))
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
steps = args.epochs * -(-len(train) // args.bs)
sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)

def evaluate():
    model.eval()
    p = predict(tok, model, [d[2] for d in val], [d[3] for d in val])
    y = [int(d[4]) for d in val]
    return {"auc": roc_auc_score(y, p),
            "acc@0.5": sum((pi >= 0.5) == yi for pi, yi in zip(p, y)) / len(y),
            "mean_score_pass": sum(pi for pi, yi in zip(p, y) if yi) / max(sum(y), 1),
            "mean_score_fail": sum(pi for pi, yi in zip(p, y) if not yi) / max(len(y) - sum(y), 1)}

best, best_epoch, history = -1.0, -1, []
for epoch in range(args.epochs):
    model.train()
    random.shuffle(train)
    total = 0.0
    for i in range(0, len(train), args.bs):
        b = train[i:i + args.bs]
        x = encode(tok, [d[2] for d in b], [d[3] for d in b]).to(device)
        y = torch.tensor([float(d[4]) for d in b], device=device)
        loss = loss_fn(model(**x).logits.squeeze(-1), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        total += loss.item() * len(b)
    m = dict(epoch=epoch, train_loss=total / len(train), **evaluate())
    history.append(m)
    print(m, flush=True)
    if m["auc"] > best:
        best, best_epoch = m["auc"], epoch
        model.save_pretrained(args.out)
        tok.save_pretrained(args.out)
    elif epoch - best_epoch >= args.patience:
        break

result = {"pool": args.pool, "base": BASE, "train_samples": len(train), "val_samples": len(val),
          "val_problems": sorted(val_pids), "best_epoch": best_epoch, "val": history[best_epoch],
          "history": history, "args": vars(args)}
os.makedirs("results/classifier", exist_ok=True)
for path in (f"{args.out}/metrics.json", "results/classifier/metrics.json"):
    json.dump(result, open(path, "w"), indent=2)
print(f"best epoch {best_epoch}: {history[best_epoch]}")
