"""Deterministic high-precision spot checks for docs/research/placement-entropy.md.

Run with Python 3; no package dependencies. The checks are not a proof or a
certified enclosure of binary64 values.
"""
from decimal import Decimal as D, localcontext
import random
import unittest


def log2(x):
    return x.ln() / D(2).ln()


def value(h, t, counts):
    if not t:
        return max(h)
    # Independent reference can form unshifted decimal powers for these sizes.
    return t * log2(sum(D(m) * (D(2).ln() * x / t).exp() for m, x in zip(counts, h)))


def probabilities(h, t, counts):
    masses = [D(m) * (D(2).ln() * x / t).exp() for m, x in zip(counts, h)]
    total = sum(masses)
    return [x / total for x in masses]


def entropy(p, counts):
    return -sum(x * log2(x / D(m)) for x, m in zip(p, counts))


def variance(p, g):
    mean = sum(x * y for x, y in zip(p, g))
    return sum(x * (y - mean) ** 2 for x, y in zip(p, g))


def kl(p, q):
    return sum(x * log2(x / y) for x, y in zip(p, q))


def placement_scale(points):
    """Integer monotone chain followed by 100-digit Euclidean edge lengths."""
    points = sorted(set(points))
    if len(points) < 2:
        return D(0)

    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def chain(order):
        out = []
        for point in order:
            while len(out) >= 2 and orient(out[-2], out[-1], point) <= 0:
                out.pop()
            out.append(point)
        return out[:-1]

    hull = chain(points) + chain(reversed(points))
    edges = zip(hull, hull[1:] + hull[:1])
    return sum(D((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2).sqrt() for a, b in edges) / 2


class PlacementEntropyChecks(unittest.TestCase):
    def setUp(self):
        self.decimal = localcontext()
        self.decimal.__enter__().prec = 100
        self.addCleanup(self.decimal.__exit__, None, None, None)
        self.eps = D("1e-18")
        self.roundoff = D("1e-86")

    def within(self, actual, expected, tolerance=None):
        self.assertLessEqual(abs(actual - expected), tolerance or self.roundoff)

    def centered(self, fun):
        return (fun(self.eps) - fun(-self.eps)) / (2 * self.eps)

    def test_exact_dyadic_block_rank_oracle(self):
        rng = random.Random(47)
        for _ in range(25):
            exponents = [rng.randrange(1800) for _ in range(6)]
            counts = [rng.randrange(1, 1 << 128) for _ in exponents]
            t = D(3)
            h = [t * k for k in exponents]
            exact_rank = sum(m << k for m, k in zip(counts, exponents))
            self.within(value(h, t, counts), t * log2(D(exact_rank)))

    def test_entropy_and_variance_at_a_hand_computed_point(self):
        fun = lambda offset: value([D(0), D(1)], 1 + offset, [2, 1])
        self.within(fun(D(0)), D(2))
        self.within(self.centered(fun), D("1.5"), D("1e-32"))
        curvature = (fun(self.eps) + fun(-self.eps) - 2 * fun(D(0))) / self.eps ** 2
        self.within(curvature, D(2).ln() / 4, D("1e-32"))

    def test_zero_scale_simultaneous_departure_not_just_top_count(self):
        s = D("1e-5")
        # Top groups have weights 2 and 3. Their velocities are 0 and 2,
        # and the temperature velocity is 2: 2 log2(2 + 3*2) = 6.
        h = [D(3), 3 + 2*s, 100*s]
        self.within((value(h, 2*s, [2, 3, 9]) - 3) / s, D(6), D("1e-60"))
        self.assertEqual(value(h, D(0), [2, 3, 9]), 3 + 2*s)

    def test_joint_hessian_kl_gaps_and_finite_remainder(self):
        h0 = [D("0.2"), D("1.8"), D("-0.5")]
        u = [D("0.7"), D("-1.1"), D("0.4")]
        t0, v = D("1.7"), D("0.55")
        m = [2, 7, 11]

        def inputs(s):
            return [x + s*y for x, y in zip(h0, u)], t0 + s*v

        def along(s):
            h, t = inputs(s)
            return value(h, t, m)

        h1, t1 = inputs(D(1))
        p0, p1 = probabilities(h0, t0, m), probabilities(h1, t1, m)
        low = sum(p*x for p, x in zip(p0, u)) + entropy(p0, m) * v
        high = sum(p*x for p, x in zip(p1, u)) + entropy(p1, m) * v
        delta = along(D(1)) - along(D(0))
        self.within(delta - low, t1 * kl(p0, p1))
        self.within(high - delta, t0 * kl(p1, p0))
        hessian = (along(self.eps) + along(-self.eps) - 2*along(D(0))) / self.eps**2
        g = [t0*y - v*x for x, y in zip(h0, u)]
        self.within(hessian, D(2).ln() * variance(p0, g) / t0**3, D("1e-32"))
        remainder = D(2).ln() * (max(g) - min(g))**2 / (8*t0*t0*t1)
        self.assertTrue(0 < delta-low < remainder)

    def test_large_scale_variance_correction(self):
        h, m, t = [D(-4), D(3), D(11)], [2, 5, 7], D("1e12")
        w = [D(x) / sum(m) for x in m]
        mean = sum(x*y for x, y in zip(h, w))
        correction = value(h, t, m) - t * log2(D(sum(m))) - mean
        self.assertTrue(0 < correction <= D(2).ln() * (max(h)-min(h))**2 / (8*t))
        self.within(t*correction, D(2).ln() * variance(w, h) / 2, D("1e-9"))

    def test_displacement_hull_bound_and_sharpness(self):
        rng = random.Random(470)
        for _ in range(100):
            x = [(rng.randrange(-100, 101), rng.randrange(-100, 101)) for _ in range(12)]
            d = [(rng.randrange(-20, 21), rng.randrange(-20, 21)) for _ in x]
            y = [(a+c, b+e) for (a, b), (c, e) in zip(x, d)]
            self.assertLessEqual(
                abs(placement_scale(y) - placement_scale(x)),
                placement_scale(d) + self.roundoff,
            )
        rectangle = [(0, 0), (3, 0), (3, 4), (0, 4)]
        doubled = [(2*x, 2*y) for x, y in rectangle]
        translated = [(x+17, y-12) for x, y in rectangle]
        self.assertEqual(placement_scale(doubled)-placement_scale(rectangle), D(7))
        self.assertEqual(placement_scale(translated), placement_scale(rectangle))

    def test_geometric_circuit_is_a_seminorm_on_labeled_placements(self):
        def height(x):
            inner_scale = placement_scale(x[:3])
            shared = placement_scale(x[:2])
            a = value([shared, D(0)], inner_scale, [2, 3])
            b = placement_scale(x[2:]) * log2(D(5))
            return value([2*a, b], placement_scale(x), [1, 2])

        rng = random.Random(471)
        for _ in range(40):
            x = [(rng.randrange(-9, 10), rng.randrange(-9, 10)) for _ in range(4)]
            d = [(rng.randrange(-5, 6), rng.randrange(-5, 6)) for _ in x]
            y = [(a+c, b+e) for (a, b), (c, e) in zip(x, d)]
            self.assertLessEqual(abs(height(y)-height(x)), height(d) + self.roundoff)
            self.within(height([(-a, -b) for a, b in x]), height(x))
            self.within(height([(2*a, 2*b) for a, b in d])-height(d), height(d))

    def test_nested_padding_uses_outer_tilt(self):
        a = D(3)
        heights = [[D(0), D(1)], [D(2), D(3)]]
        inner_counts, outer_counts = [[2, 1], [1, 5]], [3, 1]
        before = [value(h, b, m) for h, b, m in zip(heights, [D(1), D(2)], inner_counts)]
        after = [value(h, a, m) for h, m in zip(heights, inner_counts)]
        p = probabilities(before, a, outer_counts)
        delta = [y-x for x, y in zip(before, after)]
        increase = value(after, a, outer_counts) - value(before, a, outer_counts)
        tilt = a * log2(sum(q*(D(2).ln()*d/a).exp() for q, d in zip(p, delta)))
        self.within(increase, tilt)
        self.assertTrue(sum(q*d for q, d in zip(p, delta)) < increase < max(delta))
        flat_h = [x for group in heights for x in group]
        flat_m = [n*m for n, group in zip(outer_counts, inner_counts) for m in group]
        self.within(value(after, a, outer_counts), value(flat_h, a, flat_m))

    def test_shared_dag_adjoint_for_height_and_reused_scale(self):
        h, c, t = D("1.25"), D("0.5"), D(2)
        dh, dt = D("0.85"), D("-0.35")

        def root(offset):
            x, scale = h + dh*offset, t + dt*offset
            a = value([x, c], scale, [3, 1])
            return value([a, 4*x], scale, [2, 1])

        inner = probabilities([h, c], t, [3, 1])
        outer = probabilities([value([h, c], t, [3, 1]), 4*h], t, [2, 1])
        leaf_adjoint = outer[0]*inner[0] + 4*outer[1]
        scale_adjoint = entropy(outer, [2, 1]) + outer[0]*entropy(inner, [3, 1])
        self.within(self.centered(root), leaf_adjoint*dh + scale_adjoint*dt, D("1e-32"))


if __name__ == "__main__":
    unittest.main()
