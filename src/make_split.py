import json, random
from datasets import load_dataset

ds = load_dataset("google-research-datasets/mbpp", "full")
ids = sorted(ex["task_id"] for s in ("train", "validation") for ex in ds[s])
random.Random(42).shuffle(ids)

split = {"seed": 42, "set_A": sorted(ids[:100]), "set_B": sorted(ids[100:])}
json.dump(split, open("data/split.json", "w"))
print(len(ids), "pooled ->", len(split["set_A"]), "A,", len(split["set_B"]), "B")