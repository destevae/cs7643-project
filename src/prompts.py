# src/prompts.py
MODEL = "meta-llama/Llama-3.2-3B-Instruct"

def mbpp_prompt(ex):
    tests = "\n".join(ex["test_list"])
    return (f"You are an expert Python programmer. Task: {ex['text']}\n"
            f"Your code should pass these tests:\n{tests}\n"
            "Return only the Python code in a ```python block.")

def humaneval_prompt(ex):
    return ("Complete the following Python function. Return the complete function "
            "(including the signature) in a ```python block.\n\n"
            f"```python\n{ex['prompt']}\n```")