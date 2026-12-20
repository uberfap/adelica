#!/usr/bin/env python3
"""Independent exact controls for the almost-laminar research note.

Bit masks and small exhaustive instances are intentional; this is not a
production implementation, and arbitrary explicit tensors are out of scope.
"""
from functools import lru_cache
from itertools import combinations, product
from random import Random
from statistics import median
from sys import argv
from time import perf_counter


def sites(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def split(support, cut):
    return bool(support & cut and support & ~cut)


def crossing(a, b):
    return bool(a & b and a & ~b and b & ~a)


class Hierarchy:
    def __init__(self, universe, supports):
        self.universe = universe
        self.desc = sorted(set(supports) | set(sites(universe)) | {universe},
                           key=lambda m: (-m.bit_count(), m))
        owner = dict.fromkeys(sites(universe), universe)
        self.children = {m: [] for m in self.desc}
        for mask in self.desc[1:]:
            parents = {owner[v] for v in sites(mask)}
            if len(parents) != 1:
                raise ValueError("the retained supports are not laminar")
            self.children[parents.pop()].append(mask)
            owner.update(dict.fromkeys(sites(mask), mask))

    def candidates(self, zero, one):
        anchor = self.universe & -self.universe
        if not (zero & anchor) or (zero | one) & ~self.universe:
            raise ValueError("invalid pinned sites")
        if zero & one:
            return []
        if one:
            result = 0
            for mask in self.desc:
                if mask & one and not mask & (zero | result):
                    result |= mask
            assert one & result == one
            return [result]
        return [min(ok) for kids in self.children.values()
                if (ok := [child for child in kids if not child & zero])]


def deletion_cover(supports, limit):
    edges = tuple((a, b) for a, b in combinations(sorted(supports), 2)
                  if crossing(a, b))

    def find(remaining, k):
        if not remaining:
            return ()
        if not k:
            return None
        for support in remaining[0]:
            chosen = find(tuple(edge for edge in remaining if support not in edge), k - 1)
            if chosen is not None:
                return (support,) + chosen
        return None

    for k in range(min(limit, len(supports)) + 1):
        chosen = find(edges, k)
        if chosen is not None:
            return chosen
    return None


def forced(states, exceptional, anchor):
    zero, one = anchor, 0
    for support, state in zip(exceptional, states):
        if state == 0:
            zero |= support
        elif state == 1:
            one |= support
    return zero, one


def pin_first(hierarchy, zero, one, best_value, score):
    """Repair plateau objectives using one forced-one representative per test."""
    for bit in reversed(tuple(sites(hierarchy.universe & ~(zero | one)))):
        candidate = hierarchy.candidates(zero | bit, one)[0]
        if score(candidate) == best_value:
            zero |= bit
        else:
            one |= bit
    return one


def first_minimum(universe, effective, exceptional, score, *, plateau=False):
    if not set(exceptional) <= set(effective) or len(set(exceptional)) != len(exceptional):
        raise ValueError("exceptional sets must be a distinct subset of supports")
    hierarchy = Hierarchy(universe, set(effective) - set(exceptional))
    best = None
    evaluations = 0

    def counted(cut):
        nonlocal evaluations
        evaluations += 1
        return score(cut)

    for states in product((0, 1, 2), repeat=len(exceptional)):
        zero, one = forced(states, exceptional, universe & -universe)
        for mask in hierarchy.candidates(zero, one):
            r = counted(mask)
            if plateau and one:
                mask = pin_first(hierarchy, zero, one, r, counted)
            candidate = (r, mask)
            if best is None or candidate < best:
                best = candidate
    return best, evaluations


def proper_cuts(universe):
    anchor = universe & -universe
    rest = universe ^ anchor
    cut = rest
    while cut:
        yield cut
        cut = (cut - 1) & rest


def check_family(universe, full, exceptional):
    h = Hierarchy(universe, set(full) - set(exceptional))
    encoded = {mask: sum(1 << i for i, support in enumerate(full)
                         if split(support, mask))
               for mask in proper_cuts(universe)}
    anchor = universe & -universe
    for cut, active in encoded.items():
        states = [2 if split(e, cut) else int(bool(e & cut)) for e in exceptional]
        zero, one = forced(states, exceptional, anchor)
        candidates = h.candidates(zero, one)
        assert any(not (encoded[c] & ~active) and
                   (encoded[c] != active or c <= cut)
                   for c in candidates), (universe, full, exceptional, cut)
    return len(encoded)


def random_hierarchy(vertices, rng):
    if len(vertices) < 2:
        return set()
    order = list(vertices)
    rng.shuffle(order)
    j = rng.randrange(1, len(order))
    return {sum(order)} | random_hierarchy(order[:j], rng) | random_hierarchy(order[j:], rng)


def families():
    exhaustive_count = exhaustive_cuts = 0
    for n in range(2, 5):
        universe = (1 << n) - 1
        proper_supports = [x for x in range(1, universe) if x.bit_count() >= 2]
        for bits in range(1 << len(proper_supports)):
            full = tuple(x for j, x in enumerate(proper_supports) if (bits >> j) & 1)
            exceptional = deletion_cover(full, len(full))
            exhaustive_cuts += check_family(universe, full, exceptional)
            exhaustive_count += 1
    assert (exhaustive_count, exhaustive_cuts) == (1033, 7193)
    print(f"Exhaustive: {exhaustive_count:,} support families; {exhaustive_cuts:,} cuts")

    rng = Random(426517)
    sampled_count = sampled_cuts = 0
    for n in range(5, 11):
        universe = (1 << n) - 1
        for j in range(500):
            natural = random_hierarchy(tuple(sites(universe)), rng)
            base = {m for m in sorted(natural) if rng.getrandbits(1)}
            exceptional = set(rng.randrange(1, universe) for _ in range(j % 7))
            exceptional = {m for m in exceptional - base if m.bit_count() >= 2}
            full = tuple(sorted(base | exceptional))
            sampled_cuts += check_family(universe, full, tuple(sorted(exceptional)))
            sampled_count += 1
    assert (sampled_count, sampled_cuts) == (3000, 501000)
    print(f"Seeded: {sampled_count:,} support families; {sampled_cuts:,} cuts")


def nested_dag(universe, scopes, rng):
    # Each record is (operation, placement, data); children precede parents.
    nodes = [('unit', universe, 0)]
    for scope in scopes:
        nodes.append(('diag', scope, rng.randrange(1, 4)))

    def add(op, m, data):
        nodes.append((op, m, data))
        return len(nodes) - 1

    def lift(i, m):
        return i if nodes[i][1] == m else add('lift', m, i)

    for _ in range(14):
        m = rng.choice(scopes)
        eligible = [i for i, node in enumerate(nodes) if not node[1] & ~m]
        if not eligible:
            add('unit', m, 0)
            continue
        i = rng.choice(eligible)
        choice = rng.randrange(5)
        if choice == 0:
            add('product', m, tuple(rng.choices(eligible, k=rng.randrange(1, 4))))
        elif choice == 1:
            add('power', m, (lift(i, m), rng.randrange(1, 4)))
        elif choice == 2:
            add('lift', m, i)
        else:
            add('sum', m, tuple((lift(j, m), rng.randrange(1, 3))
                                for j in rng.choices(eligible, k=rng.randrange(1, 4))))
    root = add('product', universe, tuple(rng.choices(range(len(nodes)), k=4))
               + (len(nodes)-1,))

    def children(op, data):
        if op == 'lift':
            return (data,)
        if op == 'product':
            return data
        if op == 'power':
            return (data[0],)
        if op == 'sum':
            return tuple(i for i, _ in data)
        return ()

    reachable = {root}
    for i in range(root, -1, -1):
        if i in reachable:
            op, _, data = nodes[i]
            reachable.update(children(op, data))
    effective = set()
    for i in reachable:
        op, m, data = nodes[i]
        if m.bit_count() >= 2 and ((op == 'diag' and data > 1)
                                   or (op == 'sum' and (len(data) > 1 or data[0][1] > 1))):
            effective.add(m)

    @lru_cache(maxsize=None)
    def score(cut):
        # Intentionally use the recursive full semantics, not split-vector arithmetic.
        @lru_cache(maxsize=None)
        def visit(i):
            op, m, d = nodes[i]
            if op == 'unit':
                return 1
            if op == 'diag':
                return d if split(m, cut) else 1
            if op == 'lift':
                return visit(d)
            if op == 'product':
                ans = 1
                for child in d:
                    ans *= visit(child)
                return ans
            if op == 'power':
                return visit(d[0]) ** d[1]
            assert op == 'sum'
            return sum(c * visit(child) for child, c in d) if split(m, cut) else 1
        return visit(root)

    return effective, score


def dag_checks():
    rng = Random(3910103)
    expected_crossing = ties = dominance_pairs = checks = 0
    for n in range(3, 9):
        universe = (1 << n) - 1
        cuts = tuple(proper_cuts(universe))
        for _ in range(80):
            hierarchy = random_hierarchy(tuple(sites(universe)), rng)
            exceptional = {rng.randrange(1, universe) for _ in range(3)}
            all_scopes = tuple(sorted(hierarchy | exceptional))
            effective, score = nested_dag(universe, all_scopes, rng)
            delete = deletion_cover(effective, 3)
            assert delete is not None
            expected_crossing += bool(delete)
            actual, calls = first_minimum(universe, effective, delete, score)
            expected = min((score(s), s) for s in cuts)
            assert actual == expected, (universe, effective, delete, expected, actual)
            k = len(delete)
            assert calls <= (n - 1) * 2**k + 3**k - 2**k
            ties += sum(score(s) == expected[0] for s in cuts) > 1
            saved = dict((s, frozenset(a for a in effective if split(a, s))) for s in cuts)
            for x, y in zip(cuts, rng.sample(cuts, len(cuts))):
                a, b = saved[x], saved[y]
                if a <= b:
                    assert score(x) <= score(y) and (a == b or score(x) < score(y))
                    dominance_pairs += 1
            checks += len(cuts)
    assert expected_crossing > 0 and ties > 0
    print(f"Nested DAGs: 480 cases / {checks:,} exhaustive masks; "
          f"{expected_crossing} crossed cases, {ties} tied cases, "
          f"{dominance_pairs:,} comparable split-vector controls")


def neutral_regression():
    # The neutral included support is {1,3}; only {1,2} is rank-effective.
    universe, neutral, actual = 15, 10, 6

    def score(cut):
        return 2 if split(actual, cut) else 1

    best = min((score(s), s) for s in proper_cuts(universe))
    wrong, _ = first_minimum(universe, {neutral, actual}, (actual,), score)
    proper, _ = first_minimum(universe, {actual}, (), score)
    fallback, _ = first_minimum(universe, {neutral, actual}, (actual,), score,
                                plateau=True)
    assert best == proper == fallback == (1, 6)
    assert wrong == (1, 8)
    for n in range(3, 8):
        u = (1 << n) - 1
        r = Random(511 + n)
        for _ in range(35):
            hierarchy = random_hierarchy(tuple(sites(u)), r)
            exceptions = {r.randrange(1, u) for _ in range(3)} - hierarchy
            sets = sorted(hierarchy | exceptions)
            weights = [r.randrange(4) for a in sets]
            # Deliberate plateaus: zero weights plus a coarse nondecreasing score.
            def coarse(s):
                return sum(w for a, w in zip(sets, weights) if split(a, s)) // 3
            found, _ = first_minimum(u, sets, tuple(sorted(exceptions)), coarse, plateau=True)
            assert found == min((coarse(s), s) for s in proper_cuts(u))
    print("Neutral counterexample, normalization, and 175 monotone plateau controls")


def benchmark():
    print("Toy exact oracle: product of independent binary diagonals, "
          "given deletion set, median of three repeats")
    for n in (12, 16, 18):
        universe = (1 << n) - 1
        hierarchy = random_hierarchy(tuple(sites(universe)), Random(777 + n))
        exceptions = ((1 << (n - 1)) | 3, 0b110110, (1 << (n - 2)) | 0b110000)
        assert not hierarchy.intersection(exceptions)
        full = tuple(sorted(hierarchy | set(exceptions)))

        def score(cut):
            return 1 << sum(split(s, cut) for s in full)

        def sample(f):
            t = perf_counter()
            result = f()
            return result, perf_counter() - t

        candidate = [sample(lambda: first_minimum(universe, full, exceptions, score))
                     for _ in range(3)]
        exhaustive = [sample(lambda: min((score(s), s) for s in proper_cuts(universe)))
                      for _ in range(3)]
        assert all(found[0] == exhaustive[0][0] for found, _ in candidate)
        print(f"n={n}: {candidate[0][0][1]} vs {(1 << (n - 1)) - 1:,} evaluations; "
              f"{median(t for _, t in candidate) * 1e3:.2f} vs "
              f"{median(t for _, t in exhaustive) * 1e3:.2f} ms")


if __name__ == '__main__':
    start = perf_counter()
    families()
    dag_checks()
    neutral_regression()
    print(f"All checks passed in {perf_counter() - start:.2f} s")
    if '--bench' in argv:
        benchmark()
