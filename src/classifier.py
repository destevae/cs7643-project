# src/classifier.py  -- shared pieces of the learned selector (train_classifier.py, score_pool.py)
# The classifier sees the problem description and a candidate solution, never the asserts, so it
# matches the setting it emulates, where no tests are available.
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

BASE = "microsoft/codebert-base"
MAX_LEN = 512

def problem_texts():
    """{task_id: natural-language problem description} for every MBPP problem."""
    ds = load_dataset("google-research-datasets/mbpp", "full")
    return {e["task_id"]: e["text"] for s in ds for e in ds[s]}

def flatten(rows, texts):
    """Pool rows -> parallel lists (problem_id, sample index, description, code, passed)."""
    out = []
    for r in rows:
        for i, (code, ok) in enumerate(zip(r["code"], r["passed"])):
            out.append((r["problem_id"], i, texts[r["problem_id"]], code, ok))
    return out

def encode(tok, descs, codes):
    return tok(descs, codes, truncation="longest_first", max_length=MAX_LEN,
               padding=True, return_tensors="pt")

def load(path, device):
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
    return tok, model

@torch.no_grad()
def predict(tok, model, descs, codes, bs=32):
    """Probability that each solution passes its tests."""
    device = next(model.parameters()).device
    probs = []
    for i in range(0, len(descs), bs):
        x = encode(tok, descs[i:i + bs], codes[i:i + bs]).to(device)
        probs += torch.sigmoid(model(**x).logits.squeeze(-1).float()).tolist()
    return probs
