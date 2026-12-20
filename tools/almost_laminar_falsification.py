#!/usr/bin/env python3
"""Independent almost-laminar dominance audit; not a production solver.

Effective support sets come only from the ordinary structured nonzero rank
model: diagonals of cardinality >1 and block sums with total copies >1.
Sizes here permit exhaustive checks. No time-complexity inference is drawn
from the controls.
"""

from itertools import combinations
from random import Random


def split(cluster, cut):
    return bool(cluster & cut and cluster & ~cut)


def crossing(a, b):
    return bool(a & b and a & ~b and b & ~a)


def split_set(family, cut):
    return {f for f in family if split(f, cut)}


def hierarchy(n, laminar):
    root = (1 << n) - 1
    clusters = sorted({root, *laminar, *(1 << i for i in range(n))},
                      key=lambda m: (m.bit_count(), m))
    children = {c: [] for c in clusters}
    for c in clusters[:-1]:
        parent = next(h for h in clusters if h != c and not c & ~h)
        children[parent].append(c)
    return clusters, children


def choices_for(n, h, forced_zero, forced_one):
    clusters, children = h
    if forced_zero & forced_one:
        return []
    if forced_one:
        can = 0
        # Big-to-small covers O once per maximal permitted cluster.
        for c in reversed(clusters):
            if c & forced_one and not c & forced_zero and not c & can:
                can |= c
        assert can & forced_one == forced_one
        assert not can & forced_zero
        return [can]
    return [
        min(options)
        for group in children.values()
        if (options := [c for c in group if not c & forced_zero])
    ]


def assignment(cut, exceptions):
    zero, one = 1, 0
    for s in exceptions:
        if s & cut == s:
            one |= s
        elif not s & cut:
            zero |= s
    return zero, one


def calibrate_families(n):
    legal = [m for m in range(1, (1 << n) - 1) if m.bit_count() >= 2]
    all_families = [
        [s for i, s in enumerate(legal) if mask & (1 << i)]
        for mask in range(1 << len(legal))
    ]
    for family in all_families:
        for i in range(len(family), -1, -1):
            kept = next(
                (f for f in combinations(family, i)
                 if all(not crossing(a, b) for a, b in combinations(f, 2))),
                None,
            )
            if kept is not None:
                break
        yield kept, [s for s in family if s not in kept]


def random_laminar(n, rng):
    queue = [1 << i for i in range(n)]
    out = []
    while len(queue) > 1:
        rng.shuffle(queue)
        size = rng.randint(2, min(len(queue), 5))
        s = sum(queue[:size])
        out.append(s)
        queue = queue[size:] + [s]
    return out


class Dag:
    def __init__(self):
        self.nodes = []

    def node(self, support, terms=(), op="unit", dimension=1):
        self.nodes.append((support, terms, op, dimension))
        return len(self.nodes) - 1

    def effective(self):
        return {
            support
            for support, terms, op, d in self.nodes
            if (op == "diag" and d > 1)
            or (op == "sum" and sum(mult for _, mult in terms) > 1)
        }

    def rank(self, cut):
        evaluated = []
        for support, terms, op, d in self.nodes:
            if op == "diag":
                r = d if split(support, cut) else 1
            elif op == "sum":
                r = (
                    sum(evaluated[child] * m for child, m in terms)
                    if split(support, cut) else 1
                )
            elif op == "product":
                r = 1
                for child, m in terms:
                    r *= evaluated[child] ** m
            else:
                r = 1
            evaluated.append(r)
        return evaluated[-1]


def draw_dag(root, supports, rng):
    dag = Dag()
    # Visiting support sets bottom-up makes every selected child lie in its
    # parent's declared placement; empty candidate groups use a unit.
    for s in sorted(supports, key=lambda x: (x.bit_count(), x)):
        if rng.randrange(3) == 0:
            candidates = [
                i for i, (h, *_row) in enumerate(dag.nodes) if not h & ~s
            ]
            if not candidates:
                candidates = [dag.node(s)]
            p = rng.choice(candidates)
            c = rng.choice(candidates)
            dag.node(s, [(p, rng.randint(1, 3)), (c, 1)], "sum")
        else:
            dag.node(s, op="diag", dimension=rng.randint(2, 4))
        # Explicit neutral inputs (possibly shared) cannot create effective
        # support progress by themselves.
        dag.node(s, op="diag", dimension=1)
        dag.node(s, [(len(dag.nodes)-1, 1)], "sum")
    dag.node(root, [(i, 1) for i in range(len(dag.nodes))], "product")
    return dag


def audit(n, laminar, exceptions, rng):
    h = hierarchy(n, laminar)
    family = set(laminar) | set(exceptions)
    dag = draw_dag((1 << n) - 1, family, rng)
    assert dag.effective() == family
    ties = strict_cases = 0
    ranks = {s: dag.rank(s) for s in range(2, 1 << n, 2)}
    for s, rank in ranks.items():
        z, o = assignment(s, exceptions)
        can = choices_for(n, h, z, o)
        assert can and len(can) <= n - 1
        ns = split_set(family, s)
        certified = []
        for c in can:
            assert c in ranks
            if not split_set(family, c) <= ns:
                continue
            assert ranks[c] <= rank
            if c <= s or ranks[c] < rank:
                certified.append(c)
            if c & ~s and o:
                # Any added bit in case A must un-split an actual effective
                # cluster, so equality cannot explain a larger mask.
                assert split_set(family, c) < ns and ranks[c] < rank
                strict_cases += 1
        assert certified, (n, family, exceptions, s, can)
        if any(c == s or (c <= s and ranks[c] == rank) for c in certified):
            ties += 1
    return len(ranks), ties, strict_cases


def neutral_counterexample():
    # Physical sites A,B,C,D = bit indices 0,1,2,3; A is fixed zero.
    # Only BC contributes a binary index. BD is a cardinality-one diagonal:
    # treating it as effective corrupts the best tie, even after considering
    # every ternary assignment.
    n = 4
    exceptional, neutral = 0b0110, 0b1010
    dag = Dag()
    e = dag.node(exceptional, op="diag", dimension=2)
    d = dag.node(neutral, op="diag", dimension=1)
    dag.node(0b1111, [(e, 1), (d, 1)], "product")
    h = hierarchy(n, [neutral])
    all_candidates = set(
        choices_for(n, h, 1 | exceptional, 0)
        + choices_for(n, h, 1, exceptional)
        + choices_for(n, h, 1, 0)
    )
    correct = min((dag.rank(c), c >> 1) for c in range(2, 1 << n, 2))
    broken = min((dag.rank(c), c >> 1) for c in all_candidates)
    assert correct == (1, 3)
    assert broken == (1, 4)
    return correct, broken


def main():
    rng = Random(0x0402_1011)
    total = [0, 0, 0]
    count = 0
    for n in range(2, 5):
        for kept, exceptions in calibrate_families(n):
            total = [a + b for a, b in zip(total, audit(n, kept, exceptions, rng))]
            count += 1
    assert count == 1033
    print(f"exhaustive support families, n=2..4: {count}, {total[0]} cuts")
    more = [0, 0, 0]
    for n in range(5, 11):
        for _ in range(150):
            lam = random_laminar(n, rng)[:-1]
            extra = sorted({
                rng.randrange(1, (1 << n) - 1) for _ in range(rng.randrange(1, 5))
            } - set(lam))
            extra = [s for s in extra if s.bit_count() > 1]
            more = [a + b for a, b in zip(more, audit(n, lam, extra, rng))]
    actual, faulty = neutral_counterexample()
    print(f"900 mixed laminar/crossing DAGs: {more[0]} cuts")
    print(f"{total[1]+more[1]} equal-rank canonical controls, "
          f"{total[2]+more[2]} larger-mask/strict-rank controls")
    print(f"neutral-indicator counterexample: true {actual}, faulty {faulty}")


if __name__ == "__main__":
    main()
