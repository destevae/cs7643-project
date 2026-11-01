from datasets import load_dataset
from sandbox import run_tests

N = 20  # small slice first

mbpp = load_dataset("google-research-datasets/mbpp", "full")["train"]
ok = 0
for ex in mbpp.select(range(N)):
    tests = ex["test_setup_code"] + "\n" + "\n".join(ex["test_list"])
    ok += run_tests(ex["code"], tests)
print(f"MBPP: {ok}/{N} reference solutions pass")

heval = load_dataset("openai/openai_humaneval")["test"]
ok = 0
for ex in heval.select(range(N)):
    solution = ex["prompt"] + ex["canonical_solution"]
    tests = ex["test"] + f"\ncheck({ex['entry_point']})"
    ok += run_tests(solution, tests)
print(f"HumanEval: {ok}/{N} reference solutions pass")