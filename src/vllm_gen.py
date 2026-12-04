# src/vllm_gen.py  -- vLLM sampling, shared by make_pool.py and eval.py
# needs the vLLM conda env (vLLM pins its own torch), not the plain transformers env
import os
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from prompts import MODEL

def load_engine(lora=False):
    return LLM(MODEL, dtype="bfloat16", max_model_len=4096,
               gpu_memory_utilization=0.85,          # lower this if startup runs out of memory
               enable_lora=lora, max_lora_rank=16)   # must be >= --rank in train_lora.py

def generate(llm, prompts, n, adapter=None, seed=0, lora_id=1):
    """prompts -> n completions per prompt. Pass all prompts at once; vLLM batches internally.
    lora_id must differ per adapter within one engine: vLLM caches adapters by id, not path."""
    # GEN_TEMP=1.1 for the higher-temperature runs (same variable as the diversity10 branch)
    params = SamplingParams(n=n, temperature=float(os.environ.get("GEN_TEMP", "0.8")),
                            top_p=0.95, max_tokens=512, seed=seed)
    msgs = [[{"role": "user", "content": p}] for p in prompts]
    lora = LoRARequest(f"adapter{lora_id}", lora_id, os.path.abspath(adapter)) if adapter else None
    outs = llm.chat(msgs, params, lora_request=lora)
    return [[c.text for c in o.outputs] for o in outs]
