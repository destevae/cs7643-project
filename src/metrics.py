import numpy as np

def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator: n samples drawn, c of them correct."""
    if n - c < k:
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))

def mean_pass_at_k(results: dict, k: int) -> float:
    """results: {problem_id: [True, False, ...]} -> mean pass@k over problems."""
    vals = [pass_at_k(len(r), sum(r), k) for r in results.values() if len(r) >= k]
    return float(np.mean(vals))