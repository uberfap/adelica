#!/usr/bin/env python3
"""Independent finite checks for docs/research/quantitative-cut-gaps.md."""

import itertools
import math
import random
from decimal import Decimal as D, localcontext


ZERO, ONE = D(0), D(1)


def log2(x):
    return D(x).ln() / D(2).ln()


def exp2(x):
    return (D(2).ln() * x).exp()


def dot(xs, ys):
    return sum((x * y for x, y in zip(xs, ys, strict=True)), ZERO)


def near(x, y, tol=D("1e-62")):
    assert abs(x - y) <= tol, (x, y, tol)


def log_partition(x, counts):
    return log2(sum((D(m) * exp2(e) for e, m in zip(x, counts, strict=True)), ZERO))


def likelihood(x, counts):
    weights = [D(m) * exp2(e) for e, m in zip(x, counts, strict=True)]
    return [w / sum(weights) for w in weights]


def relative_entropy(p, q):
    return sum((a * log2(a / b) for a, b in zip(p, q, strict=True) if a), ZERO)


def local_stats(profiles, counts, law):
    samples = [[log2(r) for r in row] for row in profiles]
    means = [dot(law, col) for col in zip(*samples, strict=True)]
    f_means = log_partition(means, counts)
    p_means = likelihood(means, counts)
    p_samples = [likelihood(x, counts) for x in samples]
    # The rank block sum is an explicit integer, independent of exp/log.
    gap = dot(law, [log2(sum(a * b for a, b in zip(r, counts, strict=True)))
                    for r in profiles]) - f_means
    near(gap, dot(law, [relative_entropy(p_means, p) for p in p_samples]))
    trial = [D(j + 1) / D(sum(range(1, len(counts) + 1))) for j in range(len(counts))]
    near(dot(law, [relative_entropy(trial, p) for p in p_samples]),
         gap + relative_entropy(trial, p_means))

    ranges = [[
        [D(counts[j]) * D(r[j]) / (D(counts[i]) * D(r[i])) for r in profiles]
        for j in range(len(counts)) if i != j
    ] for i in range(len(counts))]
    p_lo = [ONE / (ONE + sum(max(odds) for odds in row)) for row in ranges]
    p_hi = [ONE / (ONE + sum(min(odds) for odds in row)) for row in ranges]
    lower = upper = ZERO
    for i, j in itertools.combinations(range(len(counts)), 2):
        centered = [x[i] - x[j] - means[i] + means[j] for x in samples]
        variance = dot(law, [v * v for v in centered])
        lower += p_lo[i] * p_lo[j] * variance
        upper += min(D("0.25"), p_hi[i] * p_hi[j]) * variance
        for c, e in itertools.combinations(range(len(samples)), 2):
            witness = law[c] * law[e] * (centered[c] - centered[e]) ** 2
            witness *= D(2).ln() * p_lo[i] * p_lo[j] / 2
            assert witness <= gap + D("1e-62")
    lower *= D(2).ln() / 2
    upper *= D(2).ln() / 2
    assert lower <= gap + D("1e-62"), (lower, gap)
    assert gap <= upper + D("1e-62"), (gap, upper)

    ranges2 = []
    for row in samples:
        v = [x - y for x, y in zip(row, means, strict=True)]
        ranges2.append((max(v) - min(v)) ** 2)
    spread_bound = D(2).ln() / 8 * dot(law, ranges2)
    assert gap <= spread_bound + D("1e-62"), (gap, spread_bound)
    exact_proportional = all(
        r[i] * profiles[0][0] == r[0] * profiles[0][i]
        for r in profiles for i in range(len(counts))
    )
    if exact_proportional:
        near(gap, ZERO)
    else:
        assert gap > D("1e-55"), (gap, profiles, counts)
    return gap


def convex_hull(points):
    def turn(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def chain(vertices):
        out = []
        for point in vertices:
            while len(out) >= 2 and turn(*out[-2:], point) <= 0:
                out.pop()
            out.append(point)
        return out

    points = sorted(set(points))
    if len(points) <= 1:
        return points
    return chain(points)[:-1] + chain(reversed(points))[:-1]


def semiperimeter(points):
    hull = convex_hull(points)
    return sum((D((x-u) ** 2 + (y-v) ** 2).sqrt()
                for (x, y), (u, v) in zip(hull, hull[1:] + hull[:1])), ZERO) / 2


def cut_mass(a, b):
    difference = [(x-u, y-v) for (x, y), (u, v) in itertools.product(a, b)]
    return semiperimeter(difference + [(0, 0)]) - semiperimeter(difference)


def midpoint_cut_mass(a, b, steps=1 << 14):
    total = 0.0
    step = math.pi / steps
    for i in range(steps):
        theta = (i + 0.5) * step
        c, s = math.cos(theta), math.sin(theta)
        pa = [x*c + y*s for x, y in a]
        pb = [x*c + y*s for x, y in b]
        total += max(0.0, min(pa) - max(pb), min(pb) - max(pa))
    return total * step / 2


def check_rectangle():
    points = [(0, 0), (3, 0), (3, 4), (0, 4)]
    masses = []
    for mask in range(1, (1 << len(points)) - 1, 2):
        a = [x for i, x in enumerate(points) if mask & (1 << i)]
        b = [x for i, x in enumerate(points) if not mask & (1 << i)]
        value = cut_mass(a, b)
        masses.append(value)
        assert abs(float(value) - midpoint_cut_mass(a, b)) < 2e-7
    assert sorted(masses) == [0, 1, 1, 1, 1, 1, 2]
    near(sum(masses), semiperimeter(points))
    assert cut_mass([(0, 0), (3, 0)], [(1, 0)]) == 0
    assert cut_mass([(0, 0)], [(1, 0), (3, 0)]) == 1
    print("rectangle: all 7 cut masses, support, mass sum, independent angular quadrature")


def rank_in_gap(indices, k):
    return math.prod(d for support, d in indices
                     if any(site <= k for site in support)
                     and any(site > k for site in support))


def endpoint_products(indices, k):
    return (
        math.prod(d for s, d in indices if min(s) == k and max(s) > k),
        math.prod(d for s, d in indices if max(s) == k and min(s) < k),
    )


def check_endpoint_balance(rng):
    for _ in range(200):
        n = rng.randrange(3, 8)
        coll = [[(rng.sample(range(n), rng.randrange(1, n+1)), rng.randrange(1, 11))
                 for _ in range(rng.randrange(1, 10))] for _ in range(2)]
        if rng.randrange(2) == 0:
            # Add the same full-span diagonal to only one child;
            # it scales every nontrivial gap by the same rank.
            coll[1] = coll[0] + [(list(range(n)), 3)]
        profiles = [[rank_in_gap(indices, k) for k in range(n-1)] for indices in coll]
        for k in range(1, n-1):
            for indices, r in zip(coll, profiles, strict=True):
                left, right = endpoint_products(indices, k)
                assert r[k] * right == r[k-1] * left
        ratios_equal = all(profiles[0][k]*profiles[1][0] == profiles[1][k]*profiles[0][0]
                           for k in range(n-1))
        endpoint_checks = []
        for k in range(1, n-1):
            a, b = [endpoint_products(indices, k) for indices in coll]
            endpoint_checks.append(a[0]*b[1] == b[0]*a[1])
        endpoints_equal = all(endpoint_checks)
        assert endpoints_equal == ratios_equal
    print("collinear: 200 exact integer profile/endpoint checks")


def check_local(rng):
    for _ in range(120):
        n = rng.randrange(2, 6)
        k = rng.randrange(1, 5)
        ranks = [[rng.randrange(1, 31) for _ in range(k)] for _ in range(n)]
        if rng.randrange(3) == 0:
            fixed = ranks[0][:]
            ranks = [[r*scale for r in fixed] for scale in range(1, n+1)]
        sizes = [rng.randrange(1, 11) for _ in range(n)]
        law = [D(i) / sum(sizes) for i in sizes]
        counts = [rng.randrange(1, 21) for _ in range(k)]
        local_stats(ranks, counts, law)
    print("block sums: 120 seeded KL, barycenter, interval, and exact proportionality checks")


def check_sharpness():
    law = [D("0.5"), D("0.5")]
    coefficient = D(2).ln() / 8
    for low, high in [(10 ** 6, 10 ** 6 + 1), (2 ** 84, 3 ** 53)]:
        absolute_contrast = abs(log2(high) - log2(low))
        gap = local_stats([(high, low), (low, high)], [1, 1], law)
        ratio = gap / absolute_contrast ** 2
        # The second pair realizes near-match using only binary/ternary factors.
        assert ratio <= coefficient
        assert abs(ratio - coefficient) < D("1e-7"), (ratio, coefficient)
    saturated = local_stats([(2, 1), (1, 2)], [1 << 120, 1], law)
    assert ZERO < saturated < D("1e-30")
    large = local_stats([(2 ** 80, 1), (1, 2 ** 80)], [1, 1], law)
    assert large > 30
    print("binary sharpness: saturated lower bound, unbounded family, and two near-equality witnesses")


def simpson(f, n=256):
    values = [f(D(k) / n) for k in range(n + 1)]
    return (values[0] + values[-1] + 4*sum(values[1:-1:2]) +
            2*sum(values[2:-1:2])) / (3*n)


def check_dag():
    # At (0, 1, 3) the binary wires have scores 1 and 2.
    # Make their sum A; use A twice in a product and compare that
    # product with the product of the original wires in a counted sum.
    law = [D(1)/3, D(2)/3]
    scale = D(3)
    a_score = scale * log_partition([D(1)/scale, D(2)/scale], [1, 1])
    a_gap = scale * log2(3) - a_score
    a_local = scale * local_stats([(2, 1), (1, 2)], [1, 1], law)
    near(a_gap, a_local)
    root_profiles = [(9, 2), (9, 2)]
    root_counts = [2, 3]
    root_local = scale * local_stats(root_profiles, root_counts, law)
    y = [2*a_score/scale, ONE]
    d = [2*a_gap/scale, ZERO]
    score = scale * log_partition(y, root_counts)
    cut_integral = scale * log2(24)
    weight = simpson(lambda t: likelihood([v + t*w for v, w in zip(y, d)], root_counts)[0])
    near(cut_integral - score, root_local + 2*weight*a_local, D("1e-12"))
    assert ZERO < weight < ONE and cut_integral > score
    print("DAG propagation: numeric path-weight check through a reused nonzero-gap child")


def main():
    with localcontext() as ctx:
        ctx.prec = 84
        rng = random.Random(97640)
        check_rectangle()
        check_endpoint_balance(rng)
        check_local(rng)
        check_sharpness()
        check_dag()


if __name__ == "__main__":
    main()
