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
from diversity import diverse_indices, diverse_passing_indices

# Filters: for one problem's row, the indices of the samples to keep.
# The classifier / diversity strategies plug in here, and random can then match them too.
FILTERS = {
    "none": lambda r: list(range(len(r["raw"]))),                 # every sample
    "exec": lambda r: [i for i, ok in enumerate(r["passed"]) if ok],  # samples that pass the tests
    "diverse": lambda r: diverse_indices(r["code"], args.m),   # args exists by the time this runs
    "diverse_exec": lambda r: diverse_passing_indices(r["code"], r["passed"], args.m),  # passing, then diverse

}
MATCH_BY = ["total", "problem"]
# Strategies that read the frozen classifier's scores (<pool>_scores.json, from score_pool.py):
#   learned: the highest-scoring samples, as many as the --match run kept (hard selection)
#   soft:    every sample, each one's loss scaled by its score (soft selection)
SCORED = ["learned", "soft"]

ap = argparse.ArgumentParser()
ap.add_argument("--pool", required=True)             # jsonl written by make_pool.py
ap.add_argument("--strategy", choices=[*FILTERS, "random", *SCORED], default="none")
ap.add_argument("--m", type=int, default=2)          # diverse / diverse_exec: samples kept per problem
# random and learned. --match is the adapter another run trained at this same step (e.g.
# adapters/exec/gen1): they keep as many samples as that run actually trained on, in total
# (--match_by total) or problem by problem (--match_by problem). Any strategy can be matched,
# since the counts come from the selection.json it saved, not from re-running its filter.
# --match can also be an exec run's pool (pools/exec/gen0_setB.jsonl, the pool adapters/exec/gen1
# trained on): exec keeps exactly the passing samples, so its counts follow from the labels.
# --keep_frac (random only) keeps a fixed fraction of the pool instead, and can't be combined with --match.
ap.add_argument("--match", default=None)
ap.add_argument("--match_by", choices=MATCH_BY, default=None)
ap.add_argument("--keep_frac", type=float, default=None)
ap.add_argument("--scores", default=None)            # learned/soft, default <pool>_scores.json
ap.add_argument("--out", required=True)              # adapter dir, e.g. adapters/none/gen1
ap.add_argument("--resume_from", default=None)       # adapter dir to keep training, default a fresh LoRA
ap.add_argument("--rank", type=int, default=16)      # keep <= max_lora_rank in vllm_gen.py
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--grad_accum", type=int, default=2)
ap.add_argument("--max_len", type=int, default=1024)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--grad_ckpt", action="store_true")  # gradient checkpointing: less GPU memory, slower
args = ap.parse_args()

def reference_counts(adapter):
    """{problem_id: samples kept} for the run that trained `adapter`, read from its selection.json.
    Adapters trained before selection.json existed are rebuilt from their train_config.json,
    which works for the deterministic filters in FILTERS. A .jsonl path is an exec run's pool."""
    if adapter.endswith(".jsonl"):
        return {r["problem_id"]: len(FILTERS["exec"](r)) for r in map(json.loads, open(adapter))}
    sel = f"{adapter}/selection.json"
    if os.path.exists(sel):
        return {int(pid): len(kept) for pid, kept in json.load(open(sel)).items()}
    cfg = json.load(open(f"{adapter}/train_config.json"))
    assert cfg["strategy"] in FILTERS, \
        f"{adapter} has no selection.json and its {cfg['strategy']} selection can't be rebuilt"
    return {r["problem_id"]: len(FILTERS[cfg["strategy"]](r))
            for r in map(json.loads, open(cfg["pool"]))}

def top_scored(rows, scores, counts, match_by):
    """learned: the highest-scoring samples, sized like random below (in total or per problem).
    Ties go to the earlier problem / sample, so the selection is deterministic."""
    if match_by == "problem":
        return {r["problem_id"]: sorted(sorted(range(len(r["raw"])),
                                               key=lambda i: -scores[r["problem_id"]][i])
                                        [:counts[r["problem_id"]]]) for r in rows}
    everything = [(r["problem_id"], i) for r in rows for i in range(len(r["raw"]))]
    best = sorted(everything, key=lambda s: -scores[s[0]][s[1]])[:sum(counts.values())]
    kept = {r["problem_id"]: [] for r in rows}
    for pid, i in best:
        kept[pid].append(i)
    return {pid: sorted(ix) for pid, ix in kept.items()}

def select(rows, strategy, counts=None, match_by="total", keep_frac=None, seed=0, scores=None):
    """Selection strategy -> {problem_id: indices of the samples to train on}.
    A filter (none, exec, ...) keeps the samples it picks from each problem.
    learned keeps the top-scoring samples (see top_scored); soft keeps everything (it weights instead)."""
    if strategy == "learned":
        return top_scored(rows, scores, counts, match_by)
    if strategy == "soft":
        return {r["problem_id"]: list(range(len(r["raw"]))) for r in rows}
    return _select(rows, strategy, counts, match_by, keep_frac, seed)

def _select(rows, strategy, counts=None, match_by="total", keep_frac=None, seed=0):
    """Selection for the filters and random.
    random ignores sample content and keeps a uniform random subset, sized to match the samples
    another run trained on at the same step (counts, per problem):
      match_by total:   as many samples as that run used in all, drawn from all samples,
                        so the amount of data matches but not which problems
      match_by problem: from each problem, as many samples as that run used from it, drawn
                        from that problem's samples, so the problem mix matches as well
    or, with keep_frac, a fixed fraction of all samples."""
    if strategy != "random":
        return {r["problem_id"]: FILTERS[strategy](r) for r in rows}
    rng = random.Random(seed)
    if match_by == "problem" and keep_frac is None:
        return {r["problem_id"]: sorted(rng.sample(range(len(r["raw"])), counts[r["problem_id"]]))
                for r in rows}
    everything = [(r["problem_id"], i) for r in rows for i in range(len(r["raw"]))]
    k = round(keep_frac * len(everything)) if keep_frac is not None else sum(counts.values())
    kept = {r["problem_id"]: [] for r in rows}
    for j in sorted(rng.sample(range(len(everything)), k)):
        kept[everything[j][0]].append(everything[j][1])
    return kept

if args.strategy == "learned":
    assert args.keep_frac is None, "--keep_frac only applies to --strategy random"
    assert args.match, "--strategy learned needs --match <adapter or exec pool to match>"
    args.match_by = args.match_by or "total"
elif args.strategy != "random":
    assert args.match is args.match_by is args.keep_frac is None, \
        "--match, --match_by and --keep_frac only apply to --strategy random or learned"
elif args.keep_frac is not None:
    assert args.match is args.match_by is None, "use either --keep_frac or --match/--match_by"
    assert 0 < args.keep_frac <= 1, "--keep_frac must be in (0, 1]"
else:
    assert args.match, "--strategy random needs --match <adapter to match> or --keep_frac"
    args.match_by = args.match_by or "total"
rows = [json.loads(l) for l in open(args.pool)]
counts = None
if args.match:
    counts = reference_counts(args.match)
    mine = {r["problem_id"]: len(r["raw"]) for r in rows}
    assert counts.keys() == mine.keys(), f"{args.match} was trained on a different set of problems"
    assert all(counts[p] <= mine[p] for p in mine), f"{args.match} kept more samples than this pool has"
scores = None
if args.strategy in SCORED:
    args.scores = args.scores or args.pool.replace(".jsonl", "_scores.json")
    scores = {int(pid): s for pid, s in json.load(open(args.scores))["scores"].items()}
    assert scores.keys() == {r["problem_id"] for r in rows}, f"{args.scores} is for a different pool"
selection = select(rows, args.strategy, counts, args.match_by, args.keep_frac, args.seed, scores)
# (prompt, completion, loss weight); the weight is 1 for every strategy except soft
pairs = [(r["prompt"], r["raw"][i], scores[r["problem_id"]][i] if args.strategy == "soft" else 1.0)
         for r in rows for i in selection[r["problem_id"]]]
label = (f"soft (total weight {sum(w for *_, w in pairs):.1f})" if args.strategy == "soft" else
         f"{args.strategy} (matching {args.match} by {args.match_by})" if args.match else
         f"random (keep {args.keep_frac})" if args.keep_frac is not None else args.strategy)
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

soft = args.strategy == "soft"
ds = Dataset.from_list([dict(encode(p, c), **({"weight": w} if soft else {})) for p, c, w in pairs])
pad = DataCollatorForSeq2Seq(tok, padding=True)

def collate_weighted(feats):
    w = torch.tensor([f.pop("weight") for f in feats], dtype=torch.float32)
    return dict(pad(feats), weight=w)

class WeightedTrainer(Trainer):
    """soft: token-level cross-entropy with every token of a sample scaled by that sample's score.
    It divides by the same token count the model's own loss divides by, not by the sum of the
    weights, so low-scored samples really count for less. With all weights 1 it equals the
    standard loss."""
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        w = inputs.pop("weight")
        labels = inputs.pop("labels")
        out = model(**inputs)
        logits = out.logits[:, :-1].float()
        tgt = labels[:, 1:]
        tok_loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
            ignore_index=-100, reduction="none").view(tgt.shape)
        mask = (tgt != -100).float()
        denom = num_items_in_batch if num_items_in_batch is not None else mask.sum()
        loss = (tok_loss * mask * w[:, None].to(tok_loss)).sum() / denom
        return (loss, out) if return_outputs else loss

model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
if args.resume_from:                                 # rank and targets come from the saved adapter
    model = PeftModel.from_pretrained(model, args.resume_from, is_trainable=True)
else:
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()
if args.grad_ckpt:
    model.config.use_cache = False                   # the KV cache isn't used in training

targs = TrainingArguments(
    gradient_checkpointing=args.grad_ckpt, gradient_checkpointing_kwargs={"use_reentrant": False},
    output_dir=args.out, num_train_epochs=args.epochs, learning_rate=args.lr,
    per_device_train_batch_size=args.bs, gradient_accumulation_steps=args.grad_accum,
    lr_scheduler_type="cosine", warmup_steps=10, bf16=True, logging_steps=10,
    save_strategy="no", report_to="none", seed=args.seed, remove_unused_columns=False)
# the other strategies keep the stock Trainer and collator their earlier runs used
(WeightedTrainer if soft else Trainer)(
    model=model, args=targs, train_dataset=ds,
    data_collator=collate_weighted if soft else pad).train()

model.save_pretrained(args.out)                      # adapter weights only (tens of MB)
# which samples were trained on, so a random run can match this one's sizes later
json.dump(selection, open(f"{args.out}/selection.json", "w"))
# written last: run_loop.py treats this file as "training finished"
json.dump(dict(vars(args), examples=len(pairs)), open(f"{args.out}/train_config.json", "w"), indent=2)
