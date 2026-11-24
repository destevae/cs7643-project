# src/train_lora.py  -- train a fresh LoRA adapter on the base model from one generation's pool
#   python train_lora.py --pool pools/none/gen0_setB.jsonl --strategy none --out adapters/none/gen1
# By default every round starts from the base model, so generations differ only in their training
# data. With --resume_from, training continues from an earlier adapter, so weights carry over too.
import os, json, random, argparse
# must be set before torch loads: reduces the fragmentation that caused a GPU out-of-memory crash
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments,
                          DataCollatorForSeq2Seq)
from peft import LoraConfig, PeftModel, get_peft_model
from prompts import MODEL

# Filters: for one problem's row, the indices of the samples to keep.
# The classifier / diversity strategies plug in here, and random can then match them too.
FILTERS = {
    "none": lambda r: list(range(len(r["raw"]))),                 # every sample
    "exec": lambda r: [i for i, ok in enumerate(r["passed"]) if ok],  # samples that pass the tests
}
MATCHABLE = sorted(set(FILTERS) - {"none"})          # matching "none" would just be "none"
MATCH_BY = ["total", "problem"]

ap = argparse.ArgumentParser()
ap.add_argument("--pool", required=True)             # jsonl written by make_pool.py
ap.add_argument("--strategy", choices=[*FILTERS, "random"], default="none")
# random only. By default it keeps as many samples as --match would keep (exec unless given),
# counted over the whole pool (--match_by total) or problem by problem (--match_by problem).
# --keep_frac instead keeps a fixed fraction of the pool, and can't be combined with --match.
ap.add_argument("--match", choices=MATCHABLE, default=None)
ap.add_argument("--match_by", choices=MATCH_BY, default=None)
ap.add_argument("--keep_frac", type=float, default=None)
ap.add_argument("--out", required=True)              # adapter dir, e.g. adapters/none/gen1
ap.add_argument("--resume_from", default=None)       # adapter dir to keep training, default a fresh LoRA
ap.add_argument("--rank", type=int, default=16)      # keep <= max_lora_rank in vllm_gen.py
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--grad_accum", type=int, default=2)
ap.add_argument("--max_len", type=int, default=1024)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

def select(rows, strategy, match="exec", match_by="total", keep_frac=None, seed=0):
    """Selection strategy -> (prompt, completion) pairs to train on, in pool order.
    A filter (none, exec, ...) keeps the samples it picks from each problem.
    random ignores sample content and keeps a uniform random subset, sized to match a filter:
      match_by total:   as many samples as the filter keeps over the whole pool, drawn from
                        all samples, so the amount of data matches but not which problems
      match_by problem: from each problem, as many samples as the filter keeps from it, drawn
                        from that problem's samples, so the problem mix matches as well
    or, with keep_frac, a fixed fraction of all samples."""
    if strategy != "random":
        return [(r["prompt"], r["raw"][i]) for r in rows for i in FILTERS[strategy](r)]
    rng = random.Random(seed)
    if match_by == "problem":
        return [(r["prompt"], r["raw"][i]) for r in rows
                for i in sorted(rng.sample(range(len(r["raw"])), len(FILTERS[match](r))))]
    everything = select(rows, "none")
    k = (round(keep_frac * len(everything)) if keep_frac is not None
         else len(select(rows, match)))
    return [everything[i] for i in sorted(rng.sample(range(len(everything)), k))]

if args.strategy != "random":
    assert args.match is args.match_by is args.keep_frac is None, \
        "--match, --match_by and --keep_frac only apply to --strategy random"
elif args.keep_frac is not None:
    assert args.match is args.match_by is None, "use either --keep_frac or --match/--match_by"
    assert 0 < args.keep_frac <= 1, "--keep_frac must be in (0, 1]"
else:
    args.match, args.match_by = args.match or "exec", args.match_by or "total"
rows = [json.loads(l) for l in open(args.pool)]
pairs = select(rows, args.strategy, args.match, args.match_by, args.keep_frac, args.seed)
label = (args.strategy if args.strategy != "random" else
         f"random (keep {args.keep_frac})" if args.keep_frac is not None else
         f"random (matching {args.match} by {args.match_by})")
print(f"{label}: training on {len(pairs)} of {sum(len(r['raw']) for r in rows)} samples", flush=True)
assert pairs, "selection kept nothing"

tok = AutoTokenizer.from_pretrained(MODEL)
tok.pad_token = tok.eos_token
tok.padding_side = "right"

def encode(prompt, completion):
    # same chat formatting vLLM uses at generation time; loss only on the model's answer
    head = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   tokenize=False, add_generation_prompt=True)
    p = tok(head, add_special_tokens=False).input_ids
    c = tok(completion.strip() + tok.eos_token, add_special_tokens=False).input_ids
    ids = (p + c)[:args.max_len]
    labels = ([-100] * len(p) + c)[:args.max_len]
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}

ds = Dataset.from_list([encode(p, c) for p, c in pairs])

model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
if args.resume_from:                                 # rank and targets come from the saved adapter
    model = PeftModel.from_pretrained(model, args.resume_from, is_trainable=True)
else:
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()

targs = TrainingArguments(
    output_dir=args.out, num_train_epochs=args.epochs, learning_rate=args.lr,
    per_device_train_batch_size=args.bs, gradient_accumulation_steps=args.grad_accum,
    lr_scheduler_type="cosine", warmup_steps=10, bf16=True, logging_steps=10,
    save_strategy="no", report_to="none", seed=args.seed, remove_unused_columns=False)
Trainer(model=model, args=targs, train_dataset=ds,
        data_collator=DataCollatorForSeq2Seq(tok, padding=True)).train()

model.save_pretrained(args.out)                      # adapter weights only (tens of MB)
# written last: run_loop.py treats this file as "training finished"
json.dump(dict(vars(args), examples=len(pairs)), open(f"{args.out}/train_config.json", "w"), indent=2)
