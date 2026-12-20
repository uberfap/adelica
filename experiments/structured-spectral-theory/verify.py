#!/usr/bin/env python3
"""Independent small oracles for the cut-information hierarchy."""

from dataclasses import dataclass
from decimal import Decimal as D, getcontext
from fractions import Fraction
from itertools import combinations
from random import Random
from unittest import TestCase, main

getcontext().prec = 90
ZERO, ONE, TWO = D(0), D(1), D(2)
LN2 = TWO.ln()
TOL = D("1e-76")


@dataclass(frozen=True)
class Node:
    kind: str
    sites: frozenset
    children: tuple = ()
    counts: tuple = ()
    support: frozenset = frozenset()
    dimension: int = 1


def leaf(sites, support=None, dimension=1):
    return Node("leaf", frozenset(sites),
                support=frozenset(sites if support is None else support),
                dimension=dimension)


def op(kind, sites, children, counts=()):
    return Node(kind, frozenset(sites), tuple(children), tuple(counts))


def splits(sites, cut):
    return bool(sites & cut and sites - cut)


def log2(x):
    return D(x).ln() / LN2


def exp2(x):
    return (x * LN2).exp()


def rank(nodes, root, cut):
    """Exact integer ranks, independent of the entropy score evaluator."""
    values = []
    for node in nodes[:root + 1]:
        child = [values[j] for j in node.children]
        if not splits(node.sites, cut):
            z = 1
        elif node.kind == "leaf":
            z = node.dimension if splits(node.support, cut) else 1
        elif node.kind == "sum":
            z = sum(m * x for m, x in zip(node.counts, child, strict=True))
        elif node.kind == "lift":
            (z,) = child
        elif node.kind == "power":
            z = child[0] ** node.counts[0]
        elif node.kind == "product":
            z = 1
            for x in child:
                z *= x
        else:
            raise AssertionError(node.kind)
        values.append(z)
    return values[root]


def linear(node, child):
    if node.kind == "lift":
        return child[0]
    if node.kind == "power":
        return node.counts[0] * child[0]
    if node.kind == "product":
        return sum(child, ZERO)
    raise AssertionError(node.kind)


def solve(nodes, cuts, cell):
    """Return conditional values, active masses and canonical Gibbs policies."""
    h, a, policies = [], [], {}
    for i, node in enumerate(nodes):
        active = [cuts[c] for c in cell if splits(node.sites, cuts[c][0])]
        mass = sum((weight for _, weight in active), ZERO)
        a.append(mass)
        child = [h[j] for j in node.children]
        if node.kind == "leaf":
            value = log2(node.dimension) * sum(
                (weight for cut, weight in active if splits(node.support, cut)), ZERO
            )
        elif node.kind == "sum":
            weights = [
                m * exp2(x / mass) if mass else D(m)
                for m, x in zip(node.counts, child, strict=True)
            ]
            denominator = sum(weights)
            policies[i] = tuple(x / denominator for x in weights)
            value = mass * log2(denominator) if mass else ZERO
        else:
            value = linear(node, child)
        h.append(value)
    return h, a, policies


def fixed_on_cuts(nodes, cuts, cell, policies):
    """Pointwise evaluation first; integrate only after reaching the root."""
    result = ZERO
    for c in cell:
        cut, weight = cuts[c]
        h = []
        for i, node in enumerate(nodes):
            child = [h[j] for j in node.children]
            if not splits(node.sites, cut):
                value = ZERO
            elif node.kind == "leaf":
                value = log2(node.dimension) if splits(node.support, cut) else ZERO
            elif node.kind == "sum":
                value = sum(
                    (p * (x + log2(D(m) / p)) for p, x, m in
                     zip(policies[i], child, node.counts, strict=True) if p),
                    ZERO,
                )
            else:
                value = linear(node, child)
            h.append(value)
        result += weight * h[-1]
    return result


def witnesses(nodes, coarse, fine, fine_a):
    """Accumulate each local reverse KL using occurrence-weighted reach."""
    reach = [ZERO] * (len(nodes) - 1) + [ONE]
    losses = [ZERO] * len(nodes)
    for i in reversed(range(len(nodes))):
        node = nodes[i]
        if node.kind == "sum":
            weights = coarse[i]
            if fine_a[i]:
                kl = sum((p * log2(p / q) for p, q in
                          zip(weights, fine[i], strict=True) if p), ZERO)
                losses[i] = reach[i] * fine_a[i] * kl
        elif node.kind == "power":
            weights = node.counts
        else:
            weights = (1,) * len(node.children)
        for child, weight in zip(node.children, weights, strict=True):
            reach[child] += reach[i] * weight
    return reach, losses


def collinear(*masses):
    return [(frozenset(range(i + 1)), D(mass)) for i, mass in enumerate(masses)]


def dense_matrix_rank(entries, cut):
    """Exact Gaussian elimination on the tiny sparse tensor's flattening."""
    arity = len(next(iter(entries)))
    left = sorted(cut)
    right = sorted(set(range(arity)) - cut)
    rows, cols, values = {}, {}, {}
    for index, value in entries.items():
        p = tuple(index[i] for i in left)
        q = tuple(index[i] for i in right)
        row = rows.setdefault(p, len(rows))
        col = cols.setdefault(q, len(cols))
        values[row, col] = Fraction(value)
    matrix = [[values.get((i, j), Fraction(0)) for j in range(len(cols))]
              for i in range(len(rows))]
    pivot = 0
    for j in range(len(cols)):
        k = next((i for i in range(pivot, len(rows)) if matrix[i][j]), None)
        if k is None:
            continue
        matrix[k], matrix[pivot] = matrix[pivot], matrix[k]
        for i in range(pivot + 1, len(rows)):
            ratio = matrix[i][j] / matrix[pivot][j]
            matrix[i] = [x - ratio * y for x, y in
                         zip(matrix[i], matrix[pivot], strict=True)]
        pivot += 1
    return pivot


def subsets(sites):
    sites = sorted(sites)
    return [frozenset(x) for k in range(len(sites) + 1)
            for x in combinations(sites, k)]


def structured_case(rng):
    # The first block is small and sometimes inactive. Its value appears as
    # a shared child of independent product/power paths and again at the root.
    a, b, s = range(3), range(1, 5), range(5)
    nodes = [
        leaf(a, (0, 1), rng.randrange(1, 9)),
        leaf(a, (1, 2), rng.randrange(1, 9)),
        op("sum", a, (0, 1), (rng.randrange(1, 6), rng.randrange(1, 6))),
        leaf(b, (3, 4), rng.randrange(1, 9)),
        op("product", s, (2, 3)),
        op("lift", s, (2,)),
        op("power", s, (5,), (rng.randrange(1, 5),)),
        op("product", s, (4, 6, 4)),
        op("sum", s, (5, 7, 5), (1, 2, 4)),
    ]
    return nodes, collinear(*(rng.randrange(1, 8) for _ in range(4)))


class Verify(TestCase):
    def close(self, a, b):
        self.assertLessEqual(abs(a - b), TOL * max(ONE, abs(a), abs(b)),
                             msg=f"{a} versus {b}")

    def test_strict_three_level_hierarchy_and_dense_ranks(self):
        sites = range(4)
        nodes = [leaf(sites, (0, 1), 2), leaf(sites, (2, 3), 2),
                 op("sum", sites, (0, 1), (1, 1))]
        cuts = collinear(1, 2, 3)
        scores = [solve(nodes, cuts, cell)[0][-1] for cell in ((0, 1, 2), (0, 1), (2,))]
        low, middle = scores[0], scores[1] + scores[2]
        entries = {}
        for group in range(2):
            for bit in range(2):
                tup = (bit, bit, 0, 0) if group == 0 else (0, 0, bit, bit)
                entries[tuple((group, i) for i in tup)] = 1
        ranks = [dense_matrix_rank(entries, c) for c, _ in cuts]
        self.assertEqual(ranks, [3, 2, 3])
        self.assertEqual(ranks, [rank(nodes, 2, c) for c, _ in cuts])
        high = sum(mu * log2(r) for (_, mu), r in zip(cuts, ranks, strict=True))
        self.close(low, 6 * log2(exp2(ONE / 6) + exp2(ONE / 2)))
        self.close(middle, 3 * log2(exp2(ONE / 3) + ONE) + 3 * log2(3))
        self.close(high, 4 * log2(3) + 2)
        self.assertLess(low, middle)
        self.assertLess(middle, high)

    def test_binary_cut_entropy_is_not_a_gain_bound(self):
        sites = range(3)
        cuts = collinear(1, 1)
        for k in (5, 12, 31):
            d = 2 ** k
            nodes = [leaf(sites, (0, 1), d), leaf(sites, (1, 2), d),
                     op("sum", sites, (0, 1), (1, 1))]
            h, _, _ = solve(nodes, cuts, (0, 1))
            self.close(h[-1], D(k + 2))
            gain = sum(weight * log2(rank(nodes, 2, c)) for c, weight in cuts) - h[-1]
            self.assertGreater(gain, D(k - 2))
            self.assertGreater(gain, TWO)

    def test_inactive_cut_is_a_wildcard_not_a_third_policy(self):
        inner = range(3)
        nodes = [leaf(inner, (0, 1), 2), leaf(inner, (1, 2), 2),
                 op("sum", inner, (0, 1), (1, 1)), op("lift", range(4), (2,))]
        cuts = collinear(1, 2, 1)
        full = solve(nodes, cuts, (0, 1, 2))[0][-1]
        cut_value = 3 * log2(3)
        self.assertLess(full, cut_value)
        for partition in (((0, 2), (1,)), ((0,), (1, 2))):
            self.close(sum(solve(nodes, cuts, cell)[0][-1] for cell in partition),
                       cut_value)
        h, a, _ = solve(nodes, cuts, (2,))
        self.assertEqual(a[2:], [ZERO, ONE])
        self.assertEqual(h[2:], [ZERO, ZERO])
        self.assertEqual(rank(nodes, 3, cuts[2][0]), 1)

    def test_refinements_and_fixed_policy_loss_on_shared_dags(self):
        rng = Random(20261220)
        for _ in range(80):
            nodes, cuts = structured_case(rng)
            all_cuts = tuple(range(4))
            cut_scores = [weight * log2(rank(nodes, len(nodes) - 1, c))
                          for c, weight in cuts]
            h, _, p = solve(nodes, cuts, all_cuts)
            arbitrary = {i: tuple(D(k) / sum(w) for k in w)
                         for i, node in enumerate(nodes) if node.kind == "sum"
                         for w in [[rng.randrange(0, 8) for _ in node.children]] if sum(w)}
            arbitrary = p | arbitrary
            reach, losses = witnesses(nodes, arbitrary, p, solve(nodes, cuts, all_cuts)[1])
            self.close(h[-1] - fixed_on_cuts(nodes, cuts, all_cuts, arbitrary), sum(losses))
            self.close(reach[2], arbitrary[8][0] + arbitrary[8][2]
                       + arbitrary[8][1] * (2 + nodes[6].counts[0]))
            order = list(all_cuts)
            rng.shuffle(order)
            partitions = ((all_cuts,), (order[:2], order[2:]),
                          ((order[0],), (order[1],), tuple(order[2:])),
                          tuple((c,) for c in all_cuts))
            for coarse, fine in zip(partitions, partitions[1:]):
                gain, regret = ZERO, ZERO
                for cell in coarse:
                    coarse_h, _, coarse_p = solve(nodes, cuts, cell)
                    gain -= coarse_h[-1]
                    for subcell in (x for x in fine if set(x) <= set(cell)):
                        fine_h, fine_a, fine_p = solve(nodes, cuts, subcell)
                        gain += fine_h[-1]
                        _, delta = witnesses(nodes, coarse_p, fine_p, fine_a)
                        self.assertTrue(all(x >= -TOL for x in delta))
                        regret += sum(delta)
                self.close(gain, regret)
                self.assertGreaterEqual(gain, -TOL)
            for c, cut_score in enumerate(cut_scores):
                cut_h, cut_a, cut_p = solve(nodes, cuts, (c,))
                self.close(cut_h[-1], cut_score)
                _, delta = witnesses(nodes, p, cut_p, cut_a)
                self.close(cut_score - fixed_on_cuts(nodes, cuts, (c,), p), sum(delta))

    def test_common_scale_polynomial_and_global_reverse_kl(self):
        sites = range(3)
        nodes = [leaf(sites, (0, 1), 2), leaf(sites, (1, 2), 3),
                 op("sum", sites, (0, 1), (2, 3)),
                 op("power", sites, (2,), (2,)),
                 leaf(sites),
                 op("product", sites, (0, 1)),
                 op("sum", sites, (4, 5), (1, 1)),
                 op("product", sites, (3, 6))]
        cuts = collinear(1, 2)
        a = sum(weight for _, weight in cuts)
        h, _, _ = solve(nodes, cuts, (0, 1))
        polys = [(2, 0, 4), (1, 1, 12), (0, 2, 9), (3, 1, 4), (2, 2, 12), (1, 3, 9)]
        pairs = [(2, 1), (1, 3)]
        gx, gy = exp2(ONE / a), exp2(2 * log2(3) / a)
        p = [m * gx**i * gy**j for i, j, m in polys]
        total = sum(p)
        self.close(total, (2 * gx + 3 * gy)**2 * (1 + gx * gy))
        self.close(h[-1], a * log2(total))
        p = [u / total for u in p]
        cut_value, regret = ZERO, ZERO
        for (c, weight), (x, y) in zip(cuts, pairs, strict=True):
            measures = [m * x**i * y**j for i, j, m in polys]
            r = sum(measures)
            self.assertEqual(r, (2 * x + 3 * y)**2 * (1 + x * y))
            self.assertEqual(r, rank(nodes, len(nodes) - 1, c))
            cut_value += weight * log2(r)
            regret += weight * sum(u * log2(u / (D(w) / r))
                                   for u, w in zip(p, measures, strict=True))
        self.close(cut_value - h[-1], regret)

    def test_zero_rank_integral_when_no_cut_is_active(self):
        nodes = [leaf((0,), dimension=4), op("sum", (0,), (0,), (9,))]
        h, a, p = solve(nodes, [], ())
        self.assertEqual((h, a), ([ZERO, ZERO], [ZERO, ZERO]))
        self.assertEqual(p[1], (ONE,))
        nodes.append(op("lift", (0, 1), (1,)))
        raw_cut = frozenset((0,))
        h, a, _ = solve(nodes, [(raw_cut, ONE)], (0,))
        self.assertEqual(h, [ZERO, ZERO, ZERO])
        self.assertEqual(a, [ZERO, ZERO, ONE])
        self.assertEqual(rank(nodes, 2, raw_cut), 1)

    def test_signed_sparse_cut_weight_inverse(self):
        rng = Random(61922)
        for n in range(2, 7):
            sites = frozenset(range(n))
            all_sets = subsets(sites)
            cuts = [c for c in all_sets if 0 in c and c != sites]
            for _ in range(20):
                original = {c: Fraction(rng.randrange(-3, 4), rng.randrange(1, 5))
                            for c in cuts}
                s = {i: sum(w for c, w in original.items() if splits(i, c))
                     for i in all_sets}
                for c in cuts:
                    reconstructed = sum(
                        (-1)**(len(c) - len(b)) * (s[sites] - s[sites - b])
                        for b in subsets(c)
                    )
                    self.assertEqual(reconstructed, original[c])


if __name__ == "__main__":
    main(verbosity=2)
