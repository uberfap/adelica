#!/usr/bin/env python3
"""Bounded integer checks for the structured minimum cut-rank note."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
from math import prod
from random import Random
from unittest import TestCase, main


def cuts(n):
    assert 2 <= n <= 8  # bounded fixture verification, not a cut optimizer
    return range(1, 1 << (n - 1))


def spl(support, side):
    return bool(support & side and support & ~side)


def all_pairs(n):
    return tuple((1 << u, 1 << v) for u, v in combinations(range(n), 2))


def sep(pair, side):
    return bool(pair[0] & side) != bool(pair[1] & side)


def rank(product, side):
    return prod(d for e, d in product if spl(e, side))


def total(terms, side):
    return sum(count * rank(factors, side) for count, factors in terms)


def regroup(factors):
    values = {}
    for support, dimension in factors:
        if support.bit_count() >= 2 and dimension > 1:
            values[support] = values.get(support, 1) * dimension
    return tuple(sorted(values.items(), key=lambda item: item[0].bit_count()))


def chain_increment(chain, side):
    return sum((d - 1) * prod(large_d for _, large_d in chain[i + 1:])
               for i, (support, d) in enumerate(chain) if spl(support, side))


def grouped_linear(terms, side):
    return sum(m * (1 + sum(d - 1 for e, d in regroup(fs) if spl(e, side)))
               for m, fs in terms)


def raw_pair(terms, pair):
    uv = pair[0] | pair[1]
    return sum(m * prod(d for e, d in fs if e & uv == uv) for m, fs in terms)


def separate_optima(terms, selected):
    return sum(m * min(rank(fs, cut) for cut in selected) for m, fs in terms)


def conditional_excess(base, exponent_terms, selected):
    columns = [
        tuple(sum(k for e, k in factors if spl(e, cut)) for _, factors in exponent_terms)
        for cut in selected
    ]
    a = tuple(min(values) for values in zip(*columns, strict=True))
    weights = tuple(m * base ** hi for (m, _), hi in zip(exponent_terms, a, strict=True))
    excess = [sum(w * (x - low) for w, x, low in zip(weights, col, a, strict=True))
              for col in columns]
    minimum = min(excess)
    true = min(sum(m * base ** x for (m, _), x in zip(exponent_terms, col, strict=True))
               for col in columns)
    attained = any(k == minimum and all(x - low <= 1 for x, low in zip(col, a, strict=True))
                   for col, k in zip(columns, excess, strict=True))
    common = any(col == a for col in columns)
    return sum(weights), sum(weights) + (base - 1) * minimum, true, attained, common


def cut_bottleneck(weights, n):
    return min(max(w for uv, w in weights.items() if sep(uv, side)) for side in cuts(n))


def maximum_tables_four(weights):
    """Enumerate K4's tiny 3-edge subsets, keeping all max-weight trees."""
    assert len(weights) == 6
    best, output = -1, []
    for edges in combinations(weights, 3):
        if any(not any(sep(edge, side) for edge in edges) for side in cuts(4)):
            continue
        this = sum(weights[e] for e in edges)
        if this > best:
            best, output = this, [edges]
        elif this == best:
            output.append(edges)
    return output


@dataclass(frozen=True)
class Node:
    kind: str
    sites: int
    edges: tuple = ()
    counts: tuple = ()


def exact_node_ranks(nodes, side):
    values = []
    for node in nodes:
        if not spl(node.sites, side) or node.kind == "unit":
            value = 1
        elif node.kind == "copy":
            value, = node.counts
        elif node.kind == "sum":
            value = sum(m * values[j] for m, j in zip(node.counts, node.edges, strict=True))
        elif node.kind == "lift":
            value = values[node.edges[0]]
        elif node.kind == "power":
            value = values[node.edges[0]] ** node.counts[0]
        elif node.kind == "product":
            value = prod(values[j] for j in node.edges)
        else:
            raise AssertionError(node)
        values.append(value)
    return values


def recursive_pairs(nodes, uv):
    values = []
    for node in nodes:
        if (node.sites & uv) != uv or node.kind == "unit":
            weight = 1
        elif node.kind == "copy":
            weight, = node.counts
        elif node.kind == "sum":
            weight = sum(m * values[j] for m, j in zip(node.counts, node.edges, strict=True))
        elif node.kind == "lift":
            weight = values[node.edges[0]]
        elif node.kind == "power":
            weight = values[node.edges[0]] ** node.counts[0]
        elif node.kind == "product":
            weight = prod(values[j] for j in node.edges)
        else:
            raise AssertionError(node)
        values.append(weight)
    return values


def dense_two_term(side):
    """Explicit tiny 0/1 entries for (AB2 x AC4) + (AB2 x BC4)."""
    entries = []
    for block in (0, 1):
        for a in range(2):
            for b in range(4):
                site = ((a, b), (a,), (b,)) if block == 0 else ((a,), (a, b), (b,))
                entries.append(tuple((block, *local) for local in site))
    left = [i for i in range(3) if side & (1 << i)]
    right = [i for i in range(3) if not side & (1 << i)]
    rows, cols, pairs = {}, {}, []
    for index in entries:
        x = tuple(index[i] for i in left)
        y = tuple(index[i] for i in right)
        pairs.append((rows.setdefault(x, len(rows)), cols.setdefault(y, len(cols))))
    matrix = [[Fraction(0) for _ in cols] for _ in rows]
    for i, j in pairs:
        matrix[i][j] = Fraction(1)
    pivot = 0
    for j in cols.values():
        k = next((i for i in range(pivot, len(rows)) if matrix[i][j]), None)
        if k is None:
            continue
        matrix[pivot], matrix[k] = matrix[k], matrix[pivot]
        for i in range(pivot + 1, len(rows)):
            ratio = matrix[i][j] / matrix[pivot][j]
            matrix[i] = [a - ratio * b for a, b in zip(matrix[i], matrix[pivot], strict=True)]
        pivot += 1
    return pivot


class Verify(TestCase):
    def test_support_chains_and_supplied_chain_groupings(self):
        rng = Random(23190)
        for _ in range(120):
            n = rng.randrange(3, 7)
            g = []
            for _ in range(2):
                order = rng.sample(range(n), n)
                groups = []
                for size in range(2, n + 1):
                    support = sum(1 << i for i in order[:size])
                    groups.append((support, rng.randrange(1, 6)))
                    if rng.randrange(3) == 0:
                        groups.append((support, rng.randrange(1, 6)))
                g.append(regroup(groups))
            for side in cuts(n):
                y = [chain_increment(chain, side) for chain in g]
                for chain, v in zip(g, y, strict=True):
                    self.assertEqual(rank(chain, side), 1 + v)
                truth = rank(g[0] + g[1], side)
                linear = 1 + sum(y)
                self.assertGreaterEqual(truth, linear)
                self.assertEqual(truth == linear, min(y) == 0)
        terms = [(1, ((e, 2), (7, 2))) for e in (3, 5, 6)]
        self.assertEqual([total(terms, s) for s in cuts(3)], [10, 10, 10])
        self.assertEqual([grouped_linear(terms, s) for s in cuts(3)], [8, 8, 8])
        for s in cuts(3):
            self.assertEqual(sum(m * (1 + chain_increment(f, s)) for m, f in terms), 10)
        self.assertEqual([rank(((3, 2), (6, 3)), s) for s in (1, 4, 5, 0)], [2, 3, 6, 1])

    def test_recursive_certificates_and_all_maximum_trees_on_four_sites(self):
        rng = Random(802340)
        edge_pairs = all_pairs(4)
        for _ in range(80):
            d = tuple(rng.randrange(1, 5) for _ in range(4))
            sites = (5, 3, 10, 12)
            nodes = tuple(Node("copy", e, counts=(x,)) for e, x in zip(sites, d, strict=True))
            nodes += (
                Node("lift", 7, (0,)),
                Node("lift", 7, (1,)),
                Node("sum", 7, (4, 5, 5), (1, 2, 3)),
                Node("power", 7, (6,), (rng.randrange(1, 4),)),
                Node("unit", 8),
                Node("product", 15, (2, 7, 6, 8)),
                Node("lift", 15, (3,)),
                Node("sum", 15, (9, 10), (2, 3)),
            )
            p = {pair: recursive_pairs(nodes, pair[0] | pair[1]) for pair in edge_pairs}
            for cut in cuts(4):
                r = exact_node_ranks(nodes, cut)
                for pair in edge_pairs:
                    if sep(pair, cut):
                        self.assertTrue(all(b <= rank for b, rank in zip(p[pair], r, strict=True)))
            weights = {uv: p[uv][-1] for uv in edge_pairs}
            lower = cut_bottleneck(weights, 4)
            self.assertLessEqual(lower, min(exact_node_ranks(nodes, c)[-1] for c in cuts(4)))
            for tree in maximum_tables_four(weights):
                self.assertEqual(min(weights[e] for e in tree), lower)
        for _ in range(100):
            weights = {p: rng.choice((1, 2, 2, 3, 7)) for p in edge_pairs}
            for tree in maximum_tables_four(weights):
                self.assertEqual(min(weights[e] for e in tree), cut_bottleneck(weights, 4))

    def test_minimal_conditional_mismatch_and_dense_rank(self):
        for d in range(2, 6):
            for e in range(d + 1, 16):
                terms = [(1, ((3, d), (5, e))), (1, ((3, d), (6, e)))]
                self.assertEqual([total(terms, c) for c in cuts(3)], [d * (e + 1)] * 2 + [2 * e])
                w = {pair: separate_optima(terms, [c for c in cuts(3) if sep(pair, c)])
                     for pair in all_pairs(3)}
                self.assertEqual(list(w.values()), [2 * d, e + d, e + d])
                self.assertEqual(cut_bottleneck(w, 3), e + d)
        self.assertEqual([dense_two_term(c) for c in cuts(3)], [10, 10, 8])
        terms = [(1, ((3, 1), (5, 2))), (1, ((3, 1), (6, 2)))]
        w = {pair: conditional_excess(2, terms, [c for c in cuts(3) if sep(pair, c)])[1]
             for pair in all_pairs(3)}
        self.assertEqual(list(w.values()), [8, 8, 8])

    def test_integer_excess_and_exactness_conditions_on_small_products(self):
        rng = Random(455221)
        for _ in range(100):
            n = rng.randrange(3, 6)
            b = rng.randrange(2, 6)
            terms = [(rng.randrange(1, 5), tuple((rng.randrange(1, 1 << n), rng.randrange(1, 5))
                                                for _ in range(rng.randrange(1, 5))))
                     for _ in range(rng.randrange(2, 5))]
            for pair in all_pairs(n):
                selected = [s for s in cuts(n) if sep(pair, s)]
                lower, improved, exact, witness, common = conditional_excess(b, terms, selected)
                self.assertLessEqual(lower, improved)
                self.assertLessEqual(improved, exact)
                self.assertEqual(improved == lower, common)
                self.assertEqual(improved == exact, witness)

    def test_incomparable_and_exact_families(self):
        for k in range(1, 6):
            n = 3 + k
            guards = tuple((2 | (1 << i), 1 << (k + 1)) for i in range(3, n))
            left = guards + tuple((3 | (1 << i), 2) for i in range(3, n))
            right = guards + tuple((6 | (1 << i), 2) for i in range(3, n))
            terms = [(1, left), (1, right)]
            weights = {pair: raw_pair(terms, pair) for pair in all_pairs(n)}
            bound = (1 << k) + 1
            self.assertEqual(separate_optima(terms, cuts(n)), 2)
            self.assertEqual(min(grouped_linear(terms, s) for s in cuts(n)), k + 2)
            self.assertEqual(min(total(terms, s) for s in cuts(n)), bound)
            self.assertEqual(cut_bottleneck(weights, n), bound)
            self.assertEqual(weights[1, 2], bound)
            self.assertEqual(weights[2, 4], bound)
            for i in range(3, n):
                self.assertEqual(weights[2, 1 << i], 1 << (k + 3))

        for k in range(1, 5):
            d = 2 ** k
            stars = [(3, 5), (3, 6), (5, 6)]
            terms = [(1, tuple((e, d) for e in edges)) for edges in stars]
            self.assertEqual(separate_optima(terms, cuts(3)), 3 * d)
            self.assertEqual(min(grouped_linear(terms, s) for s in cuts(3)), 4 * d - 1)
            raw = {pair: raw_pair(terms, pair) for pair in all_pairs(3)}
            self.assertEqual(cut_bottleneck(raw, 3), 2 * d + 1)
            for pair in all_pairs(3):
                selected = [s for s in cuts(3) if sep(pair, s)]
                self.assertEqual(separate_optima(terms, selected), 3 * d)
                for base, exp, expectation in ((d, 1, d * d + 2 * d), (2, k, d * (3 + k))):
                    z = [(1, tuple((e, exp) for e in edges)) for edges in stars]
                    self.assertEqual(conditional_excess(base, z, selected)[1], expectation)
                self.assertEqual(min(total(terms, s) for s in selected), d * d + 2 * d)


if __name__ == "__main__":
    main(verbosity=2)
