from datasets import load_dataset
from transformers import AutoTokenizer

load_dataset("google-research-datasets/mbpp", "full")
load_dataset("openai/openai_humaneval")
AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")
print("ok")