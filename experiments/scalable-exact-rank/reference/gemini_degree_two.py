"""Archived Gemini prototype for adelica sparse-rank research (refs #120).

The Python below is from the user-supplied follow-up, not a production solver.
Known limitations: initial inputs bypass the bit cap; a field-zero entry can
hide a duplicate; invalid fields are not rejected; fallback and memory-error
brackets do not use a transactional residual checkpoint. The cycle shortcut
discussed in the accompanying analysis is not implemented here.

The original reference tests are retained. They do not establish budget
correctness. Do not use this prototype as an independent correctness oracle.
"""

from collections import deque
from fractions import Fraction
import math

def reduce_entries(entries, field):
    """Canonical coordinate validation + field reduction."""
    out = {}
    mod = 2 if field == 'F2' else 3
    for r, c, v in entries:
        if (r, c) in out:
            raise ValueError(f"Duplicate coordinate: {(r, c)}")
        val = Fraction(v) if field == 'Q' else (int(v) % mod)
        if val != 0:
            out[(r, c)] = val
    return out

def _frac_bits(x):
    if x == 0:
        return 0
    return max(abs(x.numerator).bit_length(), abs(x.denominator).bit_length())

def dense_ref_rank(entries, field):
    """Independent dense Fraction/modular Gaussian elimination."""
    mat = reduce_entries(entries, field)
    if not mat:
        return 0
    rs = sorted({r for r, _ in mat})
    cs = sorted({c for _, c in mat})
    rmap, cmap = {r: i for i, r in enumerate(rs)}, {c: j for j, c in enumerate(cs)}
    m, n = len(rs), len(cs)
    mod = 2 if field == 'F2' else 3
    zero = Fraction(0) if field == 'Q' else 0
    A = [[zero] * n for _ in range(m)]
    for (r, c), v in mat.items():
        A[rmap[r]][cmap[c]] = v
    rank = 0
    for col in range(n):
        piv = next((i for i in range(rank, m) if A[i][col] != 0), None)
        if piv is None:
            continue
        A[rank], A[piv] = A[piv], A[rank]
        inv = (Fraction(1, 1) / A[rank][col]) if field == 'Q' else A[rank][col]
        for j in range(col, n):
            A[rank][j] = (A[rank][j] * inv) if field == 'Q' else (A[rank][j] * inv) % mod
        for i in range(rank + 1, m):
            if A[i][col] != 0:
                f = A[i][col]
                for j in range(col, n):
                    val = A[i][j] - f * A[rank][j]
                    A[i][j] = val if field == 'Q' else val % mod
        rank += 1
    return rank

def bounded_sparse_rank(entries, field, k_max=None, max_touches=10_000, max_bits=1024, max_fallback_ops=50_000):
    """Transactional deterministic exact sparse rank.
       Returns (status, rank_or_None, certified_bracket, stats)."""
    try:
        mat = reduce_entries(entries, field)
    except ValueError as e:
        return ('INVALID_INPUT', None, None, {'error': str(e)})

    row_adj, col_adj = {}, {}
    peak_bits = 0
    for (r, c), v in mat.items():
        row_adj.setdefault(r, {})[c] = v
        col_adj.setdefault(c, {})[r] = v
        if field == 'Q':
            peak_bits = max(peak_bits, _frac_bits(v))

    mod = 2 if field == 'F2' else 3
    rank = 0
    touches = 0
    q_pops = 0
    fallback_ops = 0

    def bracket():
        return (rank, rank + min(len(row_adj), len(col_adj)))

    def stats():
        return {'touches': touches, 'q_pops': q_pops, 'peak_bits': peak_bits,
                'fallback_ops': fallback_ops, 'res_edges': sum(len(d) for d in row_adj.values())}

    def drop(r, c):
        if r in row_adj:
            row_adj[r].pop(c, None)
            if not row_adj[r]:
                del row_adj[r]
        if c in col_adj:
            col_adj[c].pop(r, None)
            if not col_adj[c]:
                del col_adj[c]

    q1 = deque([('R', r) for r in sorted(row_adj) if len(row_adj[r]) == 1] +
               [('C', c) for c in sorted(col_adj) if len(col_adj[c]) == 1])
    q2 = deque([('R', r) for r in sorted(row_adj) if len(row_adj[r]) == 2] +
               [('C', c) for c in sorted(col_adj) if len(col_adj[c]) == 2])
    in_q1, in_q2 = set(q1), set(q2)

    def enqueue(kind, idx):
        deg = len(row_adj.get(idx, ())) if kind == 'R' else len(col_adj.get(idx, ()))
        if deg == 1 and (kind, idx) not in in_q1:
            in_q1.add((kind, idx)); q1.append((kind, idx))
        elif deg == 2 and (kind, idx) not in in_q2:
            in_q2.add((kind, idx)); q2.append((kind, idx))

    try:
        while q1 or q2:
            # Phase 1: degree-1 peel (stale-safe)
            if q1:
                kind, idx = q1.popleft(); in_q1.discard((kind, idx)); q_pops += 1
                if kind == 'R':
                    d = row_adj.get(idx)
                    if not d or len(d) != 1:
                        continue
                    c = next(iter(d))
                    nbrs = list(col_adj.get(c, ()))
                    for r2 in nbrs:
                        drop(r2, c)
                        if r2 in row_adj:
                            enqueue('R', r2)
                    rank += 1
                else:
                    d = col_adj.get(idx)
                    if not d or len(d) != 1:
                        continue
                    r = next(iter(d))
                    nbrs = list(row_adj.get(r, ()))
                    for c2 in nbrs:
                        drop(r, c2)
                        if c2 in col_adj:
                            enqueue('C', c2)
                    rank += 1
                continue

            # Phase 2/3: degree-2 pivot (transactional, smaller live degree)
            kind, idx = q2.popleft(); in_q2.discard((kind, idx)); q_pops += 1
            if kind == 'R':
                dmap = row_adj.get(idx)
                if not dmap or len(dmap) != 2:
                    continue
                c, d = sorted(dmap.keys())
                if len(col_adj[d]) < len(col_adj[c]):
                    c, d = d, c
                k = len(col_adj[c]) - 1
                if k_max is not None and k > k_max:
                    continue
                if touches + k > max_touches:
                    return ('BUDGET_EXHAUSTED', None, bracket(), stats())
                a, ard = dmap[c], dmap[d]
                inv_a = (Fraction(1, 1) / a) if field == 'Q' else a
                proposed = []
                temp_peak = peak_bits
                for i in sorted(col_adj[c]):
                    if i == idx:
                        continue
                    aic = col_adj[c][i]
                    old = row_adj.get(i, {}).get(d, Fraction(0) if field == 'Q' else 0)
                    if field == 'Q':
                        prod_bits = _frac_bits(aic) + _frac_bits(ard) + _frac_bits(a)
                        if prod_bits + _frac_bits(old) + 1 > max_bits * 4:
                            return ('ARITH_OVERFLOW', None, bracket(), stats())
                        nv = old - aic * ard * inv_a
                        bl = _frac_bits(nv)
                        if bl > max_bits:
                            return ('ARITH_OVERFLOW', None, bracket(), stats())
                        temp_peak = max(temp_peak, bl)
                    else:
                        nv = (old - aic * ard * inv_a) % mod
                    proposed.append((i, nv))
                # Atomic commit
                touches += k; peak_bits = temp_peak
                others = [i for i, _ in proposed]
                drop(idx, c); drop(idx, d)
                for i in others:
                    drop(i, c)
                for i, nv in proposed:
                    if nv == 0:
                        drop(i, d)
                    else:
                        row_adj.setdefault(i, {})[d] = nv
                        col_adj.setdefault(d, {})[i] = nv
                    if i in row_adj:
                        enqueue('R', i)
                if d in col_adj:
                    enqueue('C', d)
                rank += 1
            else:
                dmap = col_adj.get(idx)
                if not dmap or len(dmap) != 2:
                    continue
                r, s = sorted(dmap.keys())
                if len(row_adj[s]) < len(row_adj[r]):
                    r, s = s, r
                k = len(row_adj[r]) - 1
                if k_max is not None and k > k_max:
                    continue
                if touches + k > max_touches:
                    return ('BUDGET_EXHAUSTED', None, bracket(), stats())
                a, as_ = dmap[r], dmap[s]
                inv_a = (Fraction(1, 1) / a) if field == 'Q' else a
                proposed = []
                temp_peak = peak_bits
                for j in sorted(row_adj[r]):
                    if j == idx:
                        continue
                    arj = row_adj[r][j]
                    old = col_adj.get(j, {}).get(s, Fraction(0) if field == 'Q' else 0)
                    if field == 'Q':
                        prod_bits = _frac_bits(as_) + _frac_bits(arj) + _frac_bits(a)
                        if prod_bits + _frac_bits(old) + 1 > max_bits * 4:
                            return ('ARITH_OVERFLOW', None, bracket(), stats())
                        nv = old - as_ * arj * inv_a
                        bl = _frac_bits(nv)
                        if bl > max_bits:
                            return ('ARITH_OVERFLOW', None, bracket(), stats())
                        temp_peak = max(temp_peak, bl)
                    else:
                        nv = (old - as_ * arj * inv_a) % mod
                    proposed.append((j, nv))
                touches += k; peak_bits = temp_peak
                others = [j for j, _ in proposed]
                drop(r, idx); drop(s, idx)
                for j in others:
                    drop(r, j)
                for j, nv in proposed:
                    if nv == 0:
                        drop(s, j)
                    else:
                        row_adj.setdefault(s, {})[j] = nv
                        col_adj.setdefault(j, {})[s] = nv
                    if j in col_adj:
                        enqueue('C', j)
                if s in row_adj:
                    enqueue('R', s)
                rank += 1

        # Phase 4: Budgeted exact fallback accepting arbitrary Fractions
        rows = {r: dict(d) for r, d in row_adj.items()}
        while rows:
            r0 = min(rows)
            row = rows.pop(r0)
            if not row:
                continue
            c0 = min(row)
            piv = row[c0]
            inv = (Fraction(1, 1) / piv) if field == 'Q' else piv
            norm = {}
            for c, v in row.items():
                fallback_ops += 1
                if fallback_ops > max_fallback_ops:
                    return ('BUDGET_EXHAUSTED', None, bracket(), stats())
                nv = (v * inv) if field == 'Q' else (v * inv) % mod
                if field == 'Q':
                    bl = _frac_bits(nv)
                    if bl > max_bits:
                        return ('ARITH_OVERFLOW', None, bracket(), stats())
                    peak_bits = max(peak_bits, bl)
                norm[c] = nv
            rank += 1
            for r in list(rows):
                if c0 in rows[r]:
                    f = rows[r][c0]
                    for c, nv in norm.items():
                        fallback_ops += 1
                        if fallback_ops > max_fallback_ops:
                            return ('BUDGET_EXHAUSTED', None, bracket(), stats())
                        val = (rows[r].get(c, Fraction(0) if field == 'Q' else 0) - f * nv)
                        if field == 'Q':
                            bl = _frac_bits(val)
                            if bl > max_bits:
                                return ('ARITH_OVERFLOW', None, bracket(), stats())
                            peak_bits = max(peak_bits, bl)
                        else:
                            val %= mod
                        if val == 0:
                            rows[r].pop(c, None)
                        else:
                            rows[r][c] = val
                    if not rows[r]:
                        del rows[r]
        return ('RANK', rank, (rank, rank), stats())
    except MemoryError:
        return ('MEMORY_ERROR', None, bracket(), stats())

def run_fixtures():
    fixtures = [
        # 1. Bug 1: Q non-integral residual (1/2), det=-1, rank 4
        ('bug_frac_4x4', [(0,0,2),(0,1,1),(1,0,1),(1,1,1),(1,2,1),(1,3,1),
                          (2,1,1),(2,2,2),(2,3,1),(3,1,1),(3,2,1),(3,3,2)], {'Q': 4}),
        # 2. Rect leaf fixture
        ('rect_leaf', [(0,0,1),(0,1,1),(0,2,1),(1,0,1),(1,1,1)], {'Q':2,'F2':2,'F3':2}),
        # 3. Chorded 3x3
        ('chorded_3x3', [(0,0,1),(0,1,1),(1,1,1),(1,2,1),(2,0,1),(2,1,1),(2,2,1)], {'Q':3,'F2':3,'F3':3}),
        # 4. Disconnection after cancellation (beta: 1 -> 0)
        ('disc_cancel', [(0,0,1),(0,1,1),(1,0,1),(1,1,1),(1,2,1),(2,1,1),(2,3,1)], {'Q':3,'F2':3,'F3':3}),
        # 5. K_{3,3} min-degree-3 core with (0,0)=-1
        ('k33_core', [(r,c, -1 if r==c==0 else 1) for r in range(3) for c in range(3)], {'Q':2,'F2':1,'F3':2}),
    ]
    for name, mat, expected in fixtures:
        for field, exp in expected.items():
            ref = dense_ref_rank(mat, field)
            status, got, br, _ = bounded_sparse_rank(mat, field)
            assert ref == exp and status == 'RANK' and got == exp and br == (exp, exp), (name, field, ref, status, got, br)

    # Bug 2: transactional abort on 3-bit cap; bracket must remain (0, 2)
    f_abort = [(0,0,1),(0,1,1),(1,0,-1),(1,1,7)]
    st, got, br, _ = bounded_sparse_rank(f_abort, 'Q', max_bits=3)
    assert st == 'ARITH_OVERFLOW' and got is None and br == (0, 2), (st, got, br)


if __name__ == "__main__":
    run_fixtures()
