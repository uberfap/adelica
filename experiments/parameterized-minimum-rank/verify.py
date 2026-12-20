#!/usr/bin/env python3
"""Research-only bounded search on the checked structured nonzero grammar."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from random import Random
from statistics import median
from sys import argv
from time import perf_counter


class NoDeletionSet(ValueError):
    """The full crossing graph has no cover within the requested size."""


class Exhausted(RuntimeError):
    """A search/arithmetic limit was hit; no minimum is returned."""


@dataclass(frozen=True)
class Limits:
    sites: int = 1024
    nodes: int = 10_000
    edges: int = 20_000
    supports: int = 1000
    graph_pairs: int = 500_000
    cover_nodes: int = 50_000
    pin_states: int = 200_000
    rank_calls: int = 200_000
    rank_bits: int = 8192
    work: int = 10_000_000


@dataclass
class Stats:
    pairs: int = 0
    cover_nodes: int = 0
    pin_states: int = 0
    bounds: int = 0
    candidates: int = 0
    pin_duplicates: int = 0
    candidate_duplicates: int = 0
    prunes: int = 0
    contradictions: int = 0
    work: int = 0


class Budget:
    def __init__(self, limits):
        self.limits, self.stats = limits, Stats()

    def charge(self, name, cap, amount=1):
        value = getattr(self.stats, name) + amount
        if value > getattr(self.limits, cap):
            raise Exhausted(cap)
        setattr(self.stats, name, value)

    def pay(self, amount=1):
        self.charge("work", "work", amount)

    def check(self, cap, value):
        if value > getattr(self.limits, cap):
            raise Exhausted(cap)

    def rank_call(self, lower):
        self.check("rank_calls", self.stats.bounds + self.stats.candidates + 1)
        if lower:
            self.stats.bounds += 1
        else:
            self.stats.candidates += 1


@dataclass(frozen=True)
class Node:
    kind: str
    scope: int
    children: tuple = ()
    counts: tuple = ()
    value: int = 1


def bits(mask):
    while mask:
        b = mask & -mask
        yield b
        mask ^= b


def indices(mask):
    return (b.bit_length() - 1 for b in bits(mask))


def split(support, mask):
    return bool(support & mask and support & ~mask)


def checked_plan(n, nodes, budget):
    if n < 2:
        raise ValueError("the root needs a proper anchored cut")
    budget.check("sites", n)
    budget.check("nodes", len(nodes))
    universe = (1 << n) - 1
    if not nodes or nodes[-1].scope != universe:
        raise ValueError("the last node must have the complete root scope")
    edges = 0
    for i, node in enumerate(nodes):
        count = len(node.children)
        edges += count
        budget.check("edges", edges)
        budget.pay(1 + count)
        if not (0 < node.scope <= universe):
            raise ValueError("node scope")
        if node.kind not in ("unit", "diag", "lift", "prod", "power", "sum"):
            raise ValueError("node kind")
        if node.kind in ("unit", "diag") and count:
            raise ValueError("leaf arity")
        if node.kind in ("lift", "power") and count != 1:
            raise ValueError("unary arity")
        if node.kind == "sum":
            if not count or len(node.counts) != count or any(c < 1 for c in node.counts):
                raise ValueError("positive block multiplicity and matching arity")
            for c in node.counts:
                budget.check("rank_bits", c.bit_length())
        elif node.counts:
            raise ValueError("non-block counts")
        if node.kind in ("diag", "power"):
            if node.value < 1:
                raise ValueError("positive dimension or power")
            budget.check("rank_bits", node.value.bit_length())
        for j in node.children:
            if not (0 <= j < i):
                raise ValueError("children must precede parents")
            previous = nodes[j].scope
            if previous & ~node.scope or (node.kind in ("sum", "power") and previous != node.scope):
                raise ValueError("child placement")
    reachable = {len(nodes) - 1}
    effective = set()
    for i in range(len(nodes) - 1, -1, -1):
        if i not in reachable:
            continue
        node = nodes[i]
        budget.pay(1 + len(node.children))
        reachable.update(node.children)
        if node.scope.bit_count() > 1 and (
            (node.kind == "diag" and node.value > 1) or
            (node.kind == "sum" and (len(node.children) > 1 or node.counts[0] > 1))
        ):
            effective.add(node.scope)
            budget.check("supports", len(effective))
    order = [i for i in range(len(nodes)) if i in reachable]
    return universe, order, tuple(sorted(effective))


def mul(x, y, b):
    b.pay()
    if x == 1 or y == 1:
        return max(x, y)
    b.check("rank_bits", x.bit_length() + y.bit_length() - 1)
    z = x * y
    b.check("rank_bits", z.bit_length())
    return z


def power(x, k, b):
    if x == 1:
        return 1
    # Bit lengths bound the result before constructing an over-limit square.
    b.check("rank_bits", (x.bit_length() - 1) * k + 1)
    y = 1
    while k:
        b.pay()
        if k & 1:
            y = mul(x, y, b)
        k >>= 1
        if k:
            x = mul(x, x, b)
    return y


def score_flags(nodes, order, flags, b, *, lower):
    """Exact monotone recurrence on synthetic or realizable effective flags."""
    b.rank_call(lower)
    values = {}
    for i in order:
        node = nodes[i]
        b.pay()
        val = 1
        if node.kind == "diag":
            if node.scope in flags:
                val = node.value
        elif node.kind == "lift":
            val = values[node.children[0]]
        elif node.kind == "prod":
            for j in node.children:
                val = mul(val, values[j], b)
        elif node.kind == "power":
            val = power(values[node.children[0]], node.value, b)
        elif node.kind == "sum":
            if len(node.children) == 1 and node.counts[0] == 1:
                val = values[node.children[0]]
            elif node.scope in flags:
                val = 0
                for j, k in zip(node.children, node.counts):
                    b.pay()
                    val += mul(values[j], k, b)
                    b.check("rank_bits", val.bit_length())
        values[i] = val
    return values[order[-1]]


def lookup_components(m, edges, b):
    parent = list(range(m))

    def root(x):
        while parent[x] != x:
            b.pay()
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, c in edges:
        b.pay()
        parent[root(c)] = root(a)
    out = {}
    for edge in edges:
        b.pay()
        out.setdefault(root(edge[0]), []).append(edge)
    return out.values()


def disconnected_minimum(universe, effective, b):
    # Union sites of each effective support using a star, not all its pairs.
    parent = list(range(universe.bit_length()))

    def root(x):
        while parent[x] != x:
            b.pay()
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for mask in effective:
        x, *rest = indices(mask)
        b.pay(1 + len(rest))
        for y in rest:
            parent[root(y)] = root(x)
    components = {}
    for site in indices(universe):
        b.pay()
        r = root(site)
        components[r] = components.get(r, 0) | (1 << site)
    return min((m for m in components.values() if not m & 1), default=None)


def minimum_cover(effective, maximum, b):
    if not 0 <= maximum <= b.limits.supports:
        raise ValueError("invalid deletion cutoff")
    b.check("supports", len(effective))
    edges = []
    for i, j in combinations(range(len(effective)), 2):
        b.charge("pairs", "graph_pairs")
        b.pay()
        x, y = effective[i], effective[j]
        if x & y and x & ~y and y & ~x:
            edges.append((i, j))

    def matching_lower(graph):
        used = set()
        count = 0
        for x, y in graph:
            b.pay()
            if x not in used and y not in used:
                used.update((x, y))
                count += 1
        return count

    def without(graph, vertices):
        b.pay(len(graph))
        return [(x, y) for x, y in graph if x not in vertices and y not in vertices]

    def search(graph, cap):
        # Explicit stack bounds implementation recursion depth independently.
        todo = [(graph, frozenset(), cap)]
        while todo:
            residual, chosen, remaining = todo.pop()
            b.charge("cover_nodes", "cover_nodes")
            if not residual:
                return chosen
            if remaining <= 0 or matching_lower(residual) > remaining:
                continue
            neighbors = {}
            for x, y in residual:
                b.pay()
                neighbors.setdefault(x, set()).add(y)
                neighbors.setdefault(y, set()).add(x)
            u = min(neighbors, key=lambda x: (-len(neighbors[x]), x))
            adjacent = neighbors[u]
            degree = len(adjacent)
            if degree == 1:
                return chosen.union(x for x, _ in residual)
            keep = frozenset((u,))
            if degree <= remaining:
                # Any cover excluding u must include all its neighbors.
                todo.append((without(residual, adjacent), chosen | adjacent,
                             remaining - degree))
            todo.append((without(residual, keep), chosen | keep, remaining - 1))
        return None

    deleted = set()
    for graph in lookup_components(len(effective), edges, b):
        lower = matching_lower(graph)
        for k in range(lower, maximum - len(deleted) + 1):
            found = search(graph, k)
            if found is not None:
                deleted.update(found)
                break
        else:
            raise NoDeletionSet("no crossing-graph vertex cover within cutoff")
    return tuple(effective[i] for i in sorted(deleted))


class Hierarchy:
    def __init__(self, universe, retained, b):
        clusters = set(retained) | set(bits(universe)) | {universe}
        b.pay(len(clusters) * max(1, len(clusters).bit_length()))
        self.desc = sorted(clusters, key=lambda m: (-m.bit_count(), m))
        self.children = {m: [] for m in self.desc}
        owner = dict.fromkeys(bits(universe), universe)
        for m in self.desc[1:]:
            b.pay(m.bit_count() + 1)
            parents = {owner[v] for v in bits(m)}
            if len(parents) != 1:
                raise AssertionError("deletion certificate left a crossing")
            self.children[parents.pop()].append(m)
            owner.update(dict.fromkeys(bits(m), m))

    def cuts(self, zero, one, b):
        if one:
            result = 0
            for m in self.desc:
                b.pay()
                if m & one and not m & (zero | result):
                    result |= m
            yield result
        else:
            for kids in self.children.values():
                b.pay(1 + len(kids))
                m = min((child for child in kids if not child & zero), default=None)
                if m is not None:
                    yield m


@dataclass(frozen=True)
class Result:
    rank: int
    mask: int
    deletion: tuple | None
    stats: Stats


def solve(n, nodes, deletion_limit, *, limits=Limits(), prune=True):
    b = Budget(limits)
    if not 0 <= deletion_limit <= limits.supports:
        raise ValueError("invalid deletion cutoff")
    universe, order, effective = checked_plan(n, nodes, b)
    trivial = disconnected_minimum(universe, effective, b)
    if trivial is not None:
        # None means it was unnecessary to find a deletion set.
        return Result(1, trivial, None, b.stats)
    deleted = minimum_cover(effective, deletion_limit, b)
    kept = set(effective) - set(deleted)
    h = Hierarchy(universe, kept, b)
    exceptional = tuple(sorted(deleted, key=lambda m: (not m & 1, -m.bit_count(), m)))
    best = None
    todo, seen = [(0, 1, 0)], set()
    seen_cuts, bounds = set(), {}
    while todo:
        depth, zero, one = state = todo.pop()
        b.charge("pin_states", "pin_states")
        b.pay()
        if state in seen:
            b.stats.pin_duplicates += 1
            continue
        seen.add(state)
        if prune and best is not None:
            b.pay(len(effective))
            forced = frozenset(m for m in effective if m & zero and m & one)
            if forced not in bounds:
                bounds[forced] = score_flags(nodes, order, forced, b, lower=True) if forced else 1
            # Connected incidence implies rank at least two on every proper cut.
            if (max(2, bounds[forced]), one) >= best:
                b.stats.prunes += 1
                continue
        if depth == len(exceptional):
            for cut in h.cuts(zero, one, b):
                if cut in seen_cuts:
                    b.stats.candidate_duplicates += 1
                    continue
                seen_cuts.add(cut)
                b.pay(len(effective))
                flags = frozenset(m for m in effective if split(m, cut))
                rank = score_flags(nodes, order, flags, b, lower=False)
                if best is None or (rank, cut) < best:
                    best = (rank, cut)
            continue
        m = exceptional[depth]
        successors = {(depth + 1, zero, one)}
        for z, o in ((zero | m, one), (zero, one | m)):
            if z & o:
                b.stats.contradictions += 1
            else:
                nxt = (depth + 1, z, o)
                if nxt in successors:
                    b.stats.pin_duplicates += 1
                successors.add(nxt)
        # Reversed sort makes DFS try smaller mandatory masks first.
        todo.extend(sorted(successors, key=lambda p: (p[2], p[1]), reverse=True))
    if best is None:
        raise AssertionError("consistent input has at least one proper cut")
    return Result(*best, deleted, b.stats)


def literal_rank(nodes, cut):
    # Independent recursive actual-cut semantics, no flags, cover or pruning.
    @lru_cache(maxsize=None)
    def visit(i):
        x = nodes[i]
        if x.kind == "unit":
            return 1
        part = x.scope & cut
        if not part or part == x.scope:
            return 1
        if x.kind == "diag":
            return x.value
        if x.kind == "lift":
            return visit(x.children[0])
        if x.kind == "power":
            return visit(x.children[0]) ** x.value
        if x.kind == "sum":
            return sum(c * visit(j) for c, j in zip(x.counts, x.children))
        assert x.kind == "prod"
        ans = 1
        for j in x.children:
            ans *= visit(j)
        return ans

    return visit(len(nodes) - 1)


def exhaustive(n, nodes):
    return min((literal_rank(nodes, mask), mask) for mask in range(2, 1 << n, 2))


def cover_oracle(family):
    crossing = [(x, y) for x, y in combinations(family, 2)
                if 0 < (x & y) < x and (x & y) < y]
    for k in range(len(family) + 1):
        for chosen in combinations(family, k):
            if all(x in chosen or y in chosen for x, y in crossing):
                return k
    raise AssertionError("finite graph is coverable")


def check_covers():
    cases = 0
    for n in range(2, 5):
        supports = tuple(m for m in range(1, (1 << n) - 1) if m.bit_count() > 1)
        for flags in range(1 << len(supports)):
            family = tuple(m for i, m in enumerate(supports) if flags & (1 << i))
            expect = cover_oracle(family)
            got = minimum_cover(family, expect, Budget(Limits()))
            assert len(got) == expect and cover_oracle(tuple(m for m in family if m not in got)) == 0
            if expect:
                try:
                    minimum_cover(family, expect - 1, Budget(Limits()))
                except NoDeletionSet:
                    pass
                else:
                    raise AssertionError("invalid deletion certificate")
            cases += 1
    print(f"Crossing-cover oracle: {cases:,} exhaustive support families, including cutoff rejection")


def mixed_dag(n, k, seed):
    rng = Random(seed)
    universe = (1 << n) - 1
    # Prefix chain gives a known retained family; up to k extra crossing scopes.
    scopes = tuple(sorted({(1 << j) - 1 for j in range(2, n + 1)} |
                          {rng.randrange(1, universe) for _ in range(k)}))
    nodes = [Node("unit", universe)]
    for m in scopes:
        nodes.append(Node("diag", m, value=rng.randrange(1, 5)))

    def put(x):
        nodes.append(x)
        return len(nodes) - 1

    def force_scope(i, m):
        return i if nodes[i].scope == m else put(Node("lift", m, (i,)))

    for _ in range(13):
        m = rng.choice(scopes)
        eligible = [i for i, x in enumerate(nodes) if not x.scope & ~m]
        i = rng.choice(eligible)
        op = rng.randrange(4)
        if op == 0:
            put(Node("prod", m, tuple(rng.choices(eligible, k=rng.randrange(1, 4)))))
        elif op == 1:
            put(Node("power", m, (force_scope(i, m),), value=rng.randrange(1, 4)))
        elif op == 2:
            put(Node("lift", m, (i,)))
        else:
            kids = tuple(force_scope(j, m) for j in rng.choices(eligible, k=rng.randrange(1, 4)))
            put(Node("sum", m, kids, tuple(rng.randrange(1, 3) for _ in kids)))
    put(Node("prod", universe, tuple(rng.choices(range(len(nodes)), k=5)) + (len(nodes) - 1,)))
    return nodes


def controls():
    counts = masks = crossed = pruned = 0
    for n in range(3, 10):
        for k in range(4):
            for j in range(22):
                dag = mixed_dag(n, k, 42741 + 1000 * n + 100 * k + j)
                expected = exhaustive(n, dag)
                result = solve(n, dag, k)
                plain = solve(n, dag, k, prune=False)
                assert (result.rank, result.mask) == (plain.rank, plain.mask) == expected
                if result.deletion is not None:
                    crossed += bool(result.deletion)
                    d = len(result.deletion)
                    assert result.stats.candidates <= (n - 1) * 2**d + 3**d - 2**d
                pruned += result.stats.prunes
                counts += 1
                masks += (1 << (n - 1)) - 1

    # Wide-mask disconnected canonical choice; neutral/dead scopes are ignored.
    n = 140
    u = (1 << n) - 1
    outside = (1 << 132) | (1 << 139)
    wanted = outside ^ u
    nodes = [Node("diag", wanted, value=2), Node("diag", outside, value=3),
             Node("diag", u, value=1), Node("diag", u, value=19),  # unreachable
             Node("prod", u, (0, 1, 2))]
    res = solve(n, nodes, 0)
    assert (res.rank, res.mask, res.deletion, res.stats.candidates) == (1, outside, None, 0)

    small = [Node("diag", 7, value=2), Node("diag", 3, value=2),
             Node("diag", 6, value=2), Node("prod", 7, (0, 1, 2))]
    try:
        solve(3, small, 0)
    except NoDeletionSet:
        pass
    else:
        raise AssertionError("crossing cutoff not detected")
    for cap, rules in [
        ("graph_pairs", Limits(graph_pairs=0)), ("cover_nodes", Limits(cover_nodes=0)),
        ("pin_states", Limits(pin_states=0)), ("rank_calls", Limits(rank_calls=0)),
        ("rank_bits", Limits(rank_bits=2)), ("sites", Limits(sites=2)),
        ("nodes", Limits(nodes=3)), ("edges", Limits(edges=2)), ("work", Limits(work=0))
    ]:
        try:
            solve(3, small, 1, limits=rules)
        except Exhausted as ex:
            assert str(ex) == cap, (cap, str(ex))
        else:
            raise AssertionError((cap, "budget bypassed"))
    print(f"DAG oracle: {counts} fixtures / {masks:,} exhaustive masks; "
          f"{crossed} needed deletions, {pruned:,} certified prunes; wide and exhaustion controls pass")


def gadget_product(n, k):
    u = (1 << n) - 1
    scopes = {u}
    for j in range(k):
        a = 1 << (4 * j)
        scopes.update((15 * a, 3 * a, 6 * a))
    for j in range(4 * k, n - 1, 2):
        scopes.add(3 << j)
    factors = [Node("diag", a, value=2) for a in sorted(scopes)]
    return factors + [Node("prod", u, tuple(range(len(factors))))]


def benchmark():
    print("Medians of 3; end-to-end search includes crossing graph and cover, same exact query:")
    for n, k in ((12, 0), (12, 2), (16, 2), (16, 3), (18, 4)):
        nodes = gadget_product(n, k)
        passed = []
        for method in (lambda: solve(n, nodes, k), lambda: solve(n, nodes, k, prune=False),
                       lambda: exhaustive(n, nodes)):
            samples = []
            for _ in range(3):
                start = perf_counter()
                res = method()
                samples.append(1000 * (perf_counter() - start))
            passed.append((res, median(samples)))
        (p, t), (q, v), (out, w) = passed
        assert (p.rank, p.mask) == (q.rank, q.mask) == out
        assert len(p.deletion) == k
        s, a = p.stats, q.stats
        print(f"n={n} k={k}: {t:.2f}/{v:.2f}/{w:.2f} ms pruned/plain/exhaustive; "
              f"{s.candidates}+{s.bounds}/{a.candidates}/{(1 << (n-1))-1:,} "
              f"scores (candidates+bounds/plain/exhaustive); "
              f"{s.cover_nodes} cover nodes, {s.prunes} prunes")


if __name__ == "__main__":
    check_covers()
    controls()
    if "--bench" in argv:
        benchmark()
