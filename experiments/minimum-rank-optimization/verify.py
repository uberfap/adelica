#!/usr/bin/env python3
"""Bounded exact-integer experiment for full-block sums of placed products."""

from argparse import ArgumentParser
from collections import defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction
from heapq import heappop, heappush
from itertools import combinations, product
from math import prod
from platform import machine, python_version, system
from random import Random
from statistics import median
from time import perf_counter


class LimitError(ValueError):
    """The experiment's caps prevent returning a result."""


@dataclass
class Budget:
    remaining: int = 2_000_000

    def charge(self, cost=1):
        if self.remaining < cost:
            raise LimitError("work budget exhausted")
        self.remaining -= cost


def split(side, support):
    return bool(side & support and support & ~side)


def masks(n):
    # One side per proper unoriented cut: site zero lies on the returned side.
    return range(1, (1 << n) - 1, 2)


def rank(terms, side):
    return sum(m * prod(d for s, d in factors if split(side, s))
               for m, factors in terms)


def checked_terms(n, terms):
    """Bound the experiment, including the bit width of every capacity."""
    if type(n) is not int or not 2 <= n <= 12 or not 1 <= len(terms) <= 24:
        raise LimitError("expected 2..12 sites and 1..24 terms")
    result = []
    for multiplicity, factors in terms:
        if len(factors) > 24:
            raise LimitError("at most 24 factors per term")
        if type(multiplicity) is not int or not 1 <= multiplicity <= 2**64:
            raise ValueError("invalid positive multiplicity")
        grouped = defaultdict(lambda: 1)
        for support, dimension in factors:
            if type(support) is not int or not 1 <= support < 1 << n:
                raise ValueError("invalid support mask")
            if type(dimension) is not int or not 1 <= dimension <= 2**64:
                raise ValueError("invalid dimension")
            if support.bit_count() >= 2 and dimension > 1:
                grouped[support] *= dimension
        result.append((multiplicity, sorted(grouped.items())))
    return result


def coefficients(terms, left, right, budget, intersection=True):
    """Factor mandatory splits out; aggregate remaining monomials by meet."""
    constant, total = 0, defaultdict(int)
    for m, factors in terms:
        coeff = defaultdict(int)
        for support, dimension in factors:
            budget.charge(1 + (len(coeff) if intersection else 0))
            if support & left and support & right:
                m *= dimension
                continue
            # The snapshot is essential: each factor occurs once.
            prior = tuple(coeff.items()) if intersection else ()
            coeff[support] += dimension - 1
            for other, value in prior:
                meet = other & support
                if meet.bit_count() >= 2:
                    coeff[meet] += value * (dimension - 1)
        constant += m
        budget.charge(len(coeff))
        for support, value in coeff.items():
            total[support] += m * value
    return constant, dict(total)


def score(constant, coeff, side):
    return constant + sum(w for e, w in coeff.items() if split(side, e))


def terminal_cut(n, coeff, left, right, budget):
    """Lawler split-node reduction and exact-integer Edmonds-Karp."""
    assert left and right and not left & right
    source, sink = n + 2 * len(coeff), n + 2 * len(coeff) + 1
    graph = [[] for _ in range(sink + 1)]
    inf = 1 + sum(coeff.values())  # A feasible site cut costs at most inf - 1.

    def add(a, b, cap):
        budget.charge()
        graph[a].append([b, len(graph[b]), cap])
        graph[b].append([a, len(graph[a]) - 1, 0])

    for i, (support, weight) in enumerate(sorted(coeff.items())):
        entry, exit = n + 2*i, n + 2*i + 1
        add(entry, exit, weight)
        for site in range(n):
            if support >> site & 1:
                add(site, entry, inf)
                add(exit, site, inf)
    for site in range(n):
        if left >> site & 1:
            add(source, site, inf)
        if right >> site & 1:
            add(site, sink, inf)

    flow = 0
    while True:
        links = [None] * len(graph)
        links[source] = (source, -1)
        pending = deque([source])
        while pending and links[sink] is None:
            v = pending.popleft()
            budget.charge(len(graph[v]))
            for i, (w, _, cap) in enumerate(graph[v]):
                if cap and links[w] is None:
                    links[w] = (v, i)
                    pending.append(w)
        if links[sink] is None:
            side = sum(1 << i for i in range(n) if links[i] is not None)
            assert side & left == left and not side & right
            assert score(0, coeff, side) == flow
            return flow, side

        path = []
        w = sink
        while w != source:
            v, i = links[w]
            path.append((v, i))
            w = v
        amount = min(graph[v][i][2] for v, i in path)
        budget.charge(2 * len(path))
        for v, i in path:
            w, inverse, _ = graph[v][i]
            graph[v][i][2] -= amount
            graph[w][inverse][2] += amount
        flow += amount


def bottleneck(n, weights):
    """Largest threshold at which the pair graph is connected."""
    components = [{i} for i in range(n)]
    for (i, j), weight in sorted(weights.items(), key=lambda p: (-p[1], p[0])):
        a = next(c for c in components if i in c)
        b = next(c for c in components if j in c)
        if a is not b:
            a.update(b)
            components.remove(b)
            if len(components) == 1:
                return weight
    raise AssertionError("incomplete pair graph")


def pair_bracket(n, terms, budget, intersection=True):
    terms = checked_terms(n, terms)
    pair_values = {}
    actual = []
    for i, j in combinations(range(n), 2):
        left, right = 1 << i, 1 << j
        constant, weights = coefficients(terms, left, right, budget, intersection)
        value, witness = terminal_cut(n, weights, left, right, budget)
        pair_values[i, j] = constant + value
        actual.append((rank(terms, witness), witness))
    upper, witness = min(actual)
    return bottleneck(n, pair_values), upper, witness, pair_values


def refine_bracket(n, raw, budget, node_cap=100):
    """Refine a completed pair bracket; preserve bounds at an interrupted node."""
    if type(node_cap) is not int or not 0 <= node_cap <= 5_000:
        raise LimitError("invalid node cap")
    lower, upper, witness, _ = pair_bracket(n, raw, budget)
    if lower == upper:
        return lower, upper, witness, 0
    terms = checked_terms(n, raw)
    # Site zero is left. Split initial families by the smallest right-site.
    queue = [(lower, (1 << j) - 1, 1 << j) for j in range(1, n)]
    explored = 0
    while queue and queue[0][0] < upper and explored < node_cap:
        inherited, left, right = heappop(queue)
        try:
            budget.charge()
            constant, weights = coefficients(terms, left, right, budget)
            value, actual_side = terminal_cut(n, weights, left, right, budget)
        except LimitError:
            heappush(queue, (inherited, left, right))
            break
        explored += 1
        candidate = rank(terms, actual_side)
        if candidate < upper:
            upper, witness = candidate, actual_side
        lb = max(inherited, constant + value)
        if lb < upper:
            free = ((1 << n) - 1) & ~(left | right)
            assert free  # With every site fixed, every splitting factor is forced.
            bit = free & -free
            heappush(queue, (lb, left | bit, right))
            heappush(queue, (lb, left, right | bit))
    return min(upper, queue[0][0] if queue else upper), upper, witness, explored


def dense_oracle(n, terms, side):
    """Materialize 0/1 entries from index assignments; eliminate over Q."""
    offsets, entries = [0] * n, set()
    for m, factors in terms:
        dims = [prod(d for support, d in factors if support >> i & 1)
                for i in range(n)]
        for _ in range(m):
            for letters in product(*(range(d) for _, d in factors)):
                index = [0] * n
                for (support, d), letter in zip(factors, letters):
                    for i in range(n):
                        if support >> i & 1:
                            index[i] = index[i] * d + letter
                entries.add(tuple(index[i] + offsets[i] for i in range(n)))
            offsets = [a + b for a, b in zip(offsets, dims)]
    columns, rows = {}, {}
    for entry in sorted(entries):
        row = tuple(x for i, x in enumerate(entry) if side >> i & 1)
        column = tuple(x for i, x in enumerate(entry) if not side >> i & 1)
        col = columns.setdefault(column, len(columns))
        rows.setdefault(row, {})[col] = Fraction(1)
    pivots = {}
    for values in rows.values():
        while values:
            col = min(values)
            if col not in pivots:
                pivots[col] = values
                break
            basis = pivots[col]
            scale = values[col] / basis[col]
            for k, v in basis.items():
                change = values.get(k, 0) - scale * v
                if change:
                    values[k] = change
                else:
                    values.pop(k, None)
    return len(pivots)


def inclusion_chain(es):
    return all(a & b in (a, b) for (a, _), (b, _) in combinations(es, 2))


def verify():
    # A,B,C,D are bits 0,1,2,3. Test every distinct flattening by dense Q rank.
    fixture = [(1, [(3, 2), (5, 2), (7, 2)]),
               (1, [(10, 2), (12, 2), (14, 2)])]
    actual = [dense_oracle(4, fixture, s) for s in masks(4)]
    assert actual == [9, 8, 8, 9, 16, 8, 8]
    a, b, witness, table = pair_bracket(4, fixture, Budget())
    assert (a, b, rank(fixture, witness)) == (8, 8, 8)
    assert list(table.values()) == [8, 8, 7, 8, 8, 8]
    assert pair_bracket(4, fixture, Budget(), False)[0] == 7
    assert min(score(*coefficients(fixture, 0, 0, Budget()), s)
               for s in masks(4)) == 7

    # Six complete-graph stars: pair conditioning still has unbounded ratio.
    for d in (6, 8, 31, 2**20, 2**64):
        n = 6
        stars = [(1, [((1 << i) | (1 << j), d) for j in range(n) if i != j])
                 for i in range(n)]
        optimum = min(rank(stars, side) for side in masks(n))
        bracket = pair_bracket(n, stars, Budget())
        assert optimum == 6*d**3
        assert bracket[0] == 4*d**2 + 2*d
        assert bracket[0] < optimum <= bracket[1]
        lower, upper, witness, nodes = refine_bracket(n, stars, Budget())
        assert lower == optimum == upper == rank(stars, witness) and nodes > 0
        early = refine_bracket(n, stars, Budget(), node_cap=0)
        exact_pair_work = Budget()
        pair_bracket(n, stars, exact_pair_work)
        limited = refine_bracket(n, stars, Budget(2_000_000 - exact_pair_work.remaining))
        assert early == limited == (*bracket[:3], 0)

    rng = Random(727_076)
    seen, closed, gains, dense = 0, 0, 0, 0
    for _ in range(240):
        n = rng.randrange(2, 8)
        raw = [(rng.randrange(1, 5), [(rng.randrange(1, 1 << n), rng.randrange(1, 8))
                                      for _ in range(rng.randrange(0, 10))])
               for _ in range(rng.randrange(1, 5))]
        terms = checked_terms(n, raw)
        lower, upper, witness, table = pair_bracket(n, raw, Budget())
        global_surrogate = coefficients(terms, 0, 0, Budget())
        exact = {s: rank(terms, s) for s in masks(n)}
        assert lower <= min(exact.values()) <= upper == rank(terms, witness)
        linear = pair_bracket(n, raw, Budget(), False)[0]
        assert lower >= linear
        gains += lower > linear
        closed += lower == upper
        for side, expected in exact.items():
            assert expected == rank(raw, side)
            value = score(*global_surrogate, side)
            assert value <= expected
            all_split_have_split_intersection = True
            for _, factors in terms:
                common = (1 << n) - 1
                active = False
                for support, _ in factors:
                    if split(side, support):
                        active = True
                        common &= support
                all_split_have_split_intersection &= not active or split(side, common)
            assert (value == expected) == all_split_have_split_intersection
            if all(inclusion_chain(es) for _, es in terms):
                assert value == expected
        for i, j in combinations(range(n), 2):
            left, right = 1 << i, 1 << j
            surrogate = coefficients(terms, left, right, Budget())
            vals = []
            for side, expected in exact.items():
                if split(side, left | right):
                    value = score(*surrogate, side)
                    assert score(*global_surrogate, side) <= value <= expected
                    vals.append(value)
                    seen += 1
            assert table[i, j] == min(vals)
        enumerated = min(max(v for (i, j), v in table.items()
                             if split(s, (1 << i) | (1 << j)))
                         for s in masks(n))
        assert lower == enumerated
        if n <= 4 and len(raw) <= 2 and all(len(es) <= 4 for _, es in raw):
            for side, expected in exact.items():
                assert dense_oracle(n, raw, side) == expected
                dense += 1
    for n, ts, budget in [(13, fixture, Budget()), (4, fixture, Budget(0))]:
        try:
            pair_bracket(n, ts, budget)
        except LimitError:
            pass
        else:
            raise AssertionError("expected an explicit limit error")
    print(f"240 seeded cases; {seen} conditional cut checks; {dense+7} dense rank checks")
    print(f"intersection brackets closed: {closed}; strict gains over conditional linear: {gains}")


def laminar_candidates(n, family):
    """One child cut per internal node; reject crossing support pairs."""
    if type(n) is not int or not 2 <= n <= 12:
        raise LimitError("expected 2..12 sites")
    full = (1 << n) - 1
    family = set(family)
    if any(type(s) is not int or not 1 <= s <= full for s in family):
        raise ValueError("invalid hierarchy support")
    if any(a & b not in (0, a, b) for a, b in combinations(family, 2)):
        raise ValueError("supports are not jointly laminar")
    clusters = sorted(family | {full} | {1 << i for i in range(n)})
    children = {}
    for cluster in clusters:
        if cluster != full:
            parent = min((p for p in clusters if p != cluster and p & cluster == cluster),
                         key=int.bit_count)
            children.setdefault(parent, cluster)
    return list(children.values())


def dag_rank(nodes, side):
    """An independent evaluation of rank recurrences for small DAG fixtures."""
    out = []
    for support, op, args in nodes:
        if op == "unit":
            value = 1
        elif op == "diagonal":
            value = args if split(side, support) else 1
        elif op == "lift":
            value = out[args]
        elif op == "product":
            value = prod(out[i] for i in args)
        elif op == "power":
            index, exponent = args
            value = out[index] ** exponent
        elif op == "sum":
            value = sum(m * out[i] for m, i in args) if split(side, support) else 1
        else:
            raise AssertionError(op)
        out.append(value)
    return out[-1]


def verify_laminar():
    rng = Random(87_099)
    for _ in range(120):
        n = rng.randrange(2, 9)
        full = (1 << n) - 1
        pool = [1 << i for i in range(n)]
        hierarchy = list(pool)
        while len(pool) > 1:
            a = pool.pop(rng.randrange(len(pool)))
            b = pool.pop(rng.randrange(len(pool)))
            pool.append(a | b)
            hierarchy.append(a | b)
        terms = [(rng.randrange(1, 4), [(s, rng.randrange(2, 6))
                                        for s in rng.sample(hierarchy, rng.randrange(len(hierarchy)))])
                 for _ in range(rng.randrange(1, 6))]
        candidates = laminar_candidates(n, [s for _, es in terms for s, _ in es])
        assert len(candidates) <= n - 1
        assert min(rank(terms, s) for s in candidates) == min(rank(terms, s) for s in masks(n))

        # Build nodes bottom-up, including reusable lifted children, nested
        # counted sums and powers. No expanded tensor or flow is required.
        nodes = [(support, "diagonal", rng.randrange(2, 5)) for support in hierarchy]
        for support in hierarchy:
            eligible = [i for i, (child, _, _) in enumerate(nodes) if child & support == child]
            choices = [rng.choice(eligible) for _ in range(2)]
            handles = []
            for index in choices:
                if nodes[index][0] != support:
                    nodes.append((support, "lift", index))
                    index = len(nodes) - 1
                handles.append(index)
            nodes.append((support, "sum", [(rng.randrange(1, 4), i) for i in handles]))
            nodes.append((support, "product", [len(nodes) - 1, *handles]))
            nodes.append((support, "power", (len(nodes) - 1, rng.randrange(1, 4))))
        assert nodes[-1][0] == full
        relevant = [p for p, op, _ in nodes if op in ("diagonal", "sum")]
        candidates = laminar_candidates(n, relevant)
        assert min(dag_rank(nodes, s) for s in candidates) == min(dag_rank(nodes, s) for s in masks(n))
    try:
        laminar_candidates(3, [0b011, 0b110])
    except ValueError:
        pass
    else:
        raise AssertionError("non-laminar inputs must be rejected")
    print("120 laminar block sums and 120 nested DAGs matched every-cut minima")


def benchmark():
    print(python_version(), machine(), system())
    for n in (6, 8, 10, 12):
        d = 32
        stars = [(1, [((1 << i) | (1 << j), d) for j in range(n) if i != j])
                 for i in range(n)]
        experiments = [
            ("exhaustive", lambda: min(rank(stars, side) for side in masks(n))),
            ("pair", lambda: pair_bracket(n, stars, Budget())[:2]),
            ("refinement", lambda: refine_bracket(n, stars, Budget(), node_cap=500)),
        ]
        for label, fn in experiments:
            elapsed = []
            for _ in range(7):
                start = perf_counter()
                result = fn()
                elapsed.append(perf_counter() - start)
            print(f"{n} sites {label}: {median(elapsed)*1000:.2f} ms, {result}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="store_true", help="time the complete-star adversary")
    args = parser.parse_args()
    start = perf_counter()
    verify()
    verify_laminar()
    print(f"verification seconds: {perf_counter() - start:.3f}")
    if args.bench:
        benchmark()
