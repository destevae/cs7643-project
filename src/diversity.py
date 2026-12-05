# src/diversity.py -- identifier-normalized AST distance and diversity-based selection (stdlib only)
import ast
from itertools import combinations
import warnings
warnings.filterwarnings("ignore", category=SyntaxWarning)

try:
    from rapidfuzz.distance import Levenshtein
    def _lev(a, b): return Levenshtein.distance(a, b)
except ImportError:                                   # pure-python fallback
    def _lev(a, b):
        """Levenshtein distance by Hyyro's bit-parallel algorithm: one pass over b, using a's
        positions as bits of a Python int, so it's fast enough to score every run without rapidfuzz."""
        if not a: return len(b)
        if not b: return len(a)
        peq = {}
        for i, c in enumerate(a):
            peq[c] = peq.get(c, 0) | (1 << i)
        mask, hi = (1 << len(a)) - 1, 1 << (len(a) - 1)
        pv, mv, score = mask, 0, len(a)
        for c in b:
            eq = peq.get(c, 0)
            xv = eq | mv
            xh = (((eq & pv) + pv) ^ pv) | eq
            ph = mv | (~(xh | pv) & mask)
            mh = pv & xh
            if ph & hi: score += 1
            elif mh & hi: score -= 1
            ph = ((ph << 1) | 1) & mask
            mh = (mh << 1) & mask
            pv = mh | (~(xv | ph) & mask)
            mv = ph & xv
        return score

def _preorder(node):
    yield node
    for c in ast.iter_child_nodes(node):
        yield from _preorder(c)

def _strip_docstrings(tree):
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            b = n.body
            if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) \
                    and isinstance(b[0].value.value, str):
                n.body = b[1:] or [ast.Pass()]

def struct_seq(code):
    """Code -> list of tokens (pre-order node types), or None if it doesn't parse.
    Names bound in the code (functions, args, assigned variables) become v0, v1, ... in order of
    first use; builtins and imported names keep their real name, so len(x) != foo(x)."""
    try:
        tree = ast.parse(code)
        _strip_docstrings(tree)
        nodes = list(_preorder(tree))
    except (SyntaxError, ValueError, RecursionError):
        return None
    ren = {}
    for n in nodes:
        name = (n.name if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                else n.arg if isinstance(n, ast.arg)
                else n.id if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) else None)
        if name is not None and name not in ren:
            ren[name] = f"v{len(ren)}"
    seq = []
    for n in nodes:
        if isinstance(n, ast.expr_context):
            continue
        t = type(n).__name__
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): t += ":" + ren[n.name]
        elif isinstance(n, ast.arg):       t += ":" + ren[n.arg]
        elif isinstance(n, ast.Name):      t += ":" + ren.get(n.id, n.id)
        elif isinstance(n, ast.Attribute): t += ":" + n.attr       # .append vs .sort matters
        elif isinstance(n, ast.Constant):  t += ":" + type(n.value).__name__
        seq.append(t)
    return seq or None

def dist(a, b):
    """Normalized edit distance: 0 = identical structure, 1 = completely different."""
    m = max(len(a), len(b))
    return _lev(a, b) / m if m else 0.0

def diverse_indices(codes, m=2):
    """Indices of the m samples that are most structurally different from each other.
    Start with the farthest pair, then repeatedly add the sample whose smallest distance to the
    chosen set is largest. Samples that don't parse only fill in if fewer than m parse."""
    assert m >= 2
    seqs = [struct_seq(c) for c in codes]
    ok = [i for i, s in enumerate(seqs) if s]
    bad = [i for i in range(len(codes)) if i not in ok]
    if len(ok) <= m:
        return sorted(ok + bad[:m - len(ok)])
    D = {p: dist(seqs[p[0]], seqs[p[1]]) for p in combinations(ok, 2)}   # keys are (i, j), i < j
    d = lambda a, b: D[(min(a, b), max(a, b))]
    chosen = list(max(D, key=D.get))                  # ties go to the lowest indices
    while len(chosen) < m:
        rest = [k for k in ok if k not in chosen]
        chosen.append(max(rest, key=lambda k: min(d(k, c) for c in chosen)))
    return sorted(chosen)

def diverse_passing_indices(codes, passed, m=2):
    """Execution filter, then diversity: of the samples that pass their tests, drop structural
    duplicates (keeping the first), then keep the m most structurally different ones.
    Keeps fewer than m when fewer distinct passing samples exist, and none if none pass."""
    ok, seen = [], set()
    for i, p in enumerate(passed):
        if not p:
            continue
        key = tuple(struct_seq(codes[i]) or [codes[i]])   # unparseable: compare the raw text
        if key not in seen:
            seen.add(key)
            ok.append(i)
    if len(ok) <= m:
        return ok
    return [ok[k] for k in diverse_indices([codes[i] for i in ok], m)]

def diversity_stats(codes):
    """For the evaluation metric: mean pairwise distance among parseable samples, and whether
    all of them are structurally identical (for the collapse rate)."""
    seqs = [s for s in map(struct_seq, codes) if s]
    ds = [dist(a, b) for a, b in combinations(seqs, 2)]
    return {"mean_dist": sum(ds) / len(ds) if ds else None,
            "all_identical": bool(ds) and max(ds) == 0.0, "parsed": len(seqs)}