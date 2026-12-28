#!/usr/bin/env python3
"""Skyscrapers: fastest exact solver.

Precompute, per N (4..7), every permutation with its visibility counts
from both ends. Per puzzle, filter permutations by each row's clue
pair and by each column's clue pair. DFS rows top-down maintaining,
per column, a bitset of column permutations still compatible with the
rows placed so far (AND-filtered by row/height masks); empty bitset
prunes. Unique solution guaranteed. Stdlib only.
"""
import os
import sys
from itertools import permutations


def _vis(seq):
    v = 0
    m = 0
    for x in seq:
        if x > m:
            v += 1
            m = x
    return v


_perm_cache = {}
_cand_cache = {}
_colmask_cache = {}
_cmask_cache = {}


def _perms(n):
    if n not in _perm_cache:
        out = {}
        by_a = {}
        by_b = {}
        for p in permutations(range(1, n + 1)):
            va = vb = 0; ma = mb = 0
            for x in p:
                if x > ma: va += 1; ma = x
            for x in reversed(p):
                if x > mb: vb += 1; mb = x
            out.setdefault((va, vb), []).append(p)
            by_a.setdefault(va, []).append(p)
            by_b.setdefault(vb, []).append(p)
        _perm_cache[n] = (out, by_a, by_b)
    return _perm_cache[n]


def _cands(cached, a, b):
    """Permutations whose forward visibility == a (or any if a == 0)
    and backward visibility == b (or any if b == 0)."""
    key = (id(cached), a, b)
    if key in _cand_cache:
        return _cand_cache[key]
    perm_by_clue, by_a, by_b = cached
    if a and b:
        res = list(perm_by_clue.get((a, b), ()))
    elif a:
        res = list(by_a.get(a, ()))
    elif b:
        res = list(by_b.get(b, ()))
    else:
        res = [p for v in perm_by_clue.values() for p in v]
    _cand_cache[key] = res
    return res


def _pcm_get(n, p, _d=_cmask_cache):
    d = _d.get(n)
    if d is None:
        d = _d[n] = {}
    v = d.get(p)
    if v is None:
        cs = [c*(n+1) for c in range(n)]
        v = sum(1 << (cs[c]+p[c]) for c in range(n))
        d[p] = v
    return v

def solve_puzzle(n, top, bottom, left, right):
    perm_by_clue = _perms(n)
    row_cands = [_cands(perm_by_clue, left[r], right[r]) for r in range(n)]
    if any(not c for c in row_cands):
        return None
    col_cands = [_cands(perm_by_clue, top[c], bottom[c]) for c in range(n)]
    if any(not c for c in col_cands):
        return None
    # col_masks[c][r][h] = bitmask of col_cands[c] indices with value h
    # at row r. 0-indexed h-1.
    col_masks = []
    for c in range(n):
        key = (n, top[c], bottom[c])
        masks = _colmask_cache.get(key)
        if masks is None:
            masks = [[0] * (n + 1) for _ in range(n)]
            for idx, p in enumerate(col_cands[c]):
                bit = 1 << idx
                for r in range(n):
                    masks[r][p[r]] |= bit
            _colmask_cache[key] = masks
        col_masks.append(masks)
    col_bits = [(1 << len(col_cands[c])) - 1 for c in range(n)]
    used_box = [0]  # bit (c*(n+1)+value) set iff that value used in column c
    grid = [None] * n
    # Most-constrained rows first; column bitset filtering is per-row,
    # so any placement order stays correct.
    order = sorted(range(n), key=lambda r: len(row_cands[r]))
    sys.setrecursionlimit(10000)

    _cs = [c * (n + 1) for c in range(n)]
    _rng = range(n)
    row_flat = [[(p, _pcm_get(n, p)) for p in row_cands[r]] for r in range(n)]
    def dfs(oi, _cm=col_masks, _ub=used_box, _cb=col_bits, _rc=row_cands, _ord=order, _cs=_cs, _rng=_rng, _n=n, _gr=grid, _rf=row_flat):
        if oi == n:
            return True
        r = _ord[oi]
        nbs = [0] * _n; olds = [0] * _n
        _ub0 = _ub[0]
        for p, cmask in _rf[r]:
            if _ub0 & cmask:
                continue
            ok = True
            k = 0
            for c in _rng:
                nb = _cb[c] & _cm[c][r][p[c]]
                if not nb:
                    ok = False
                    break
                nbs[c] = nb; olds[c] = _cb[c]; k += 1
            if not ok:
                continue
            for c in _rng:
                _cb[c] = nbs[c]
            _ub[0] |= cmask
            _gr[r] = p
            if dfs(oi + 1):
                return True
            for c in _rng:
                _cb[c] = olds[c]
            _ub[0] ^= cmask
            _gr[r] = None
        return False

    if dfs(0):
        return [list(row) for row in grid]
    return None


def solve_text(data):
    lines = data.split('\n')
    pos = 0
    while pos < len(lines) and not lines[pos].strip():
        pos += 1
    if pos >= len(lines):
        return ''
    t = int(lines[pos].strip())
    pos += 1
    out = []
    for _ in range(t):
        while pos < len(lines) and not lines[pos].strip():
            pos += 1
        n = int(lines[pos].strip())
        pos += 1
        # Clue lines are given top, right, bottom, left (0 = no clue).
        top = [int(x) for x in lines[pos].split()]
        pos += 1
        right = [int(x) for x in lines[pos].split()]
        pos += 1
        bottom = [int(x) for x in lines[pos].split()]
        pos += 1
        left = [int(x) for x in lines[pos].split()]
        pos += 1
        sol = solve_puzzle(n, top, bottom, left, right)
        if sol is None:
            out.extend([' '.join('0' for _ in range(n))] * n)
        else:
            out.extend(' '.join(str(x) for x in row) for row in sol)
    return '\n'.join(out) + ('\n' if out else '')


def main():
    in_dir = os.environ.get('MAKEFUN_INPUT_DIR') or '/input'
    out_dir = os.environ.get('MAKEFUN_OUTPUT_DIR') or '/output'
    if os.path.isdir(in_dir):
        for name in sorted(x for x in os.listdir(in_dir) if x.endswith('.in')):
            with open(os.path.join(in_dir, name), 'rb') as fh:
                data = fh.read().decode()
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, name[:-3] + '.out'), 'w') as fh:
                fh.write(solve_text(data))
        return
    sys.stdout.write(solve_text(sys.stdin.read()))


if __name__ == '__main__':
    main()
