import subprocess, tempfile, os, sys

def run_tests(solution: str, test_code: str, timeout: int = 10) -> bool:
    program = solution + "\n\n" + test_code + "\n"
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "prog.py")
        with open(path, "w") as f:
            f.write(program)
        try:
            r = subprocess.run([sys.executable, path], cwd=d,
                               capture_output=True, timeout=timeout)
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False