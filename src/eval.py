# src/eval_model0.py
import json, sys, argparse, torch
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from prompts import MODEL, mbpp_prompt, humaneval_prompt
from extract import extract_code
from sandbox import run_tests
from metrics import mean_pass_at_k

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=None)   # use 5 for a smoke test
ap.add_argument("--n", type=int, default=10)         # samples per problem
ap.add_argument("--bs", type=int, default=4)         # problems per batch
args = ap.parse_args()

RESULTS = Path(__file__).resolve().parent.parent / "results"  # repo-root results/, tracked in git
RESULTS.mkdir(exist_ok=True)

tok = AutoTokenizer.from_pretrained(MODEL)
tok.pad_token = tok.eos_token
tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16, device_map="auto")

def generate(prompts, n):
    texts = [tok.apply_chat_template([{"role": "user", "content": p}],
             tokenize=False, add_generation_prompt=True) for p in prompts]
    inp = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(**inp, do_sample=True, temperature=0.8, top_p=0.95,
                             max_new_tokens=512, num_return_sequences=n,
                             pad_token_id=tok.eos_token_id)
    dec = tok.batch_decode(out[:, inp.input_ids.shape[1]:], skip_special_tokens=True)
    return [dec[i * n:(i + 1) * n] for i in range(len(prompts))]

def evaluate(name, exs, make_prompt, make_program):
    rows = []
    for i in range(0, len(exs), args.bs):
        batch = exs[i:i + args.bs]
        outs = generate([make_prompt(e) for e in batch], args.n)
        for e, samples in zip(batch, outs):
            codes = [extract_code(s) for s in samples]
            with ThreadPoolExecutor(8) as pool:
                passed = list(pool.map(lambda c: run_tests(*make_program(e, c)), codes))
            rows.append({"problem_id": e["id"], "raw": samples, "code": codes, "passed": passed})
        print(f"{name}: {len(rows)}/{len(exs)}", flush=True)
    with open(RESULTS / f"gen0_{name}_samples.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    res = {r["problem_id"]: r["passed"] for r in rows}
    return {"pass@1": mean_pass_at_k(res, 1), f"pass@{args.n}": mean_pass_at_k(res, args.n)}

mb = load_dataset("google-research-datasets/mbpp", "full")["test"]
mb = [dict(e, id=e["task_id"]) for e in mb][:args.limit]
he = load_dataset("openai/openai_humaneval")["test"]
he = [dict(e, id=e["task_id"]) for e in he][:args.limit]

metrics = {
  "mbpp_test": evaluate("mbpp_test", mb, mbpp_prompt,
      lambda e, c: (c, e["test_setup_code"] + "\n" + "\n".join(e["test_list"]))),
  "humaneval": evaluate("humaneval", he, humaneval_prompt,
      lambda e, c: (e["prompt"] + "\n" + c, e["test"] + f"\ncheck({e['entry_point']})")),
}
print(metrics)
json.dump(metrics, open(RESULTS / "gen0_metrics.json", "w"), indent=2)