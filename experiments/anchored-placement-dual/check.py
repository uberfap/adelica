"""Isolated exact lower-bound witness checks for anchored placement."""

from dataclasses import dataclass, replace
from fractions import Fraction as Q
import math
import timeit
import unittest


ZERO = (Q(0), Q(0))
EAST = (Q(1), Q(0))
NORTH = (Q(0), Q(1))
WEST = (Q(-1), Q(0))
MAX_ARCS = 128
MAX_NODES = 64
MAX_SITES = 64
MAX_EXPONENT = 2048
MAX_OPERAND_BITS = 512
MAX_ARITHMETIC_BITS = 8192


def fail(message):
    raise ValueError(message)


def add(a, b):
    return (a[0] + b[0], a[1] + b[1])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def scale(c, a):
    return (c * a[0], c * a[1])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def width_arc_force(support, endpoints, labels):
    """Integrate chosen signed unit directions; accept only rational arc data."""
    if not (1 <= len(labels) <= MAX_ARCS and len(endpoints) == len(labels) + 1):
        fail("invalid arc count")
    if endpoints[0] != EAST or endpoints[-1] != WEST:
        fail("arcs must cover the upper semicircle")
    endpoints = tuple(tuple(map(bounded, p)) for p in endpoints)
    for x, y in endpoints:
        if y < 0 or x*x + y*y != 1:
            fail("endpoint is not a rational upper unit direction")
    force = {i: ZERO for i in support}
    for (a, b), (hi, lo) in zip(zip(endpoints, endpoints[1:]), labels):
        cross = a[0] * b[1] - a[1] * b[0]
        if cross < 0 or (cross == 0 and not (a == EAST and b == WEST)):
            fail("endpoints are not strictly ordered")
        if hi not in force or lo not in force:
            fail("chosen label outside support")
        integral = ((b[1] - a[1])/2, (a[0] - b[0])/2)
        force[hi] = tuple(map(bounded, add(force[hi], integral)))
        force[lo] = tuple(map(bounded, sub(force[lo], integral)))
    return force


def bounded(a, bits=MAX_ARITHMETIC_BITS):
    if not isinstance(a, (int, Q)):
        fail("expected exact rational input")
    a = Q(a)
    if max(a.numerator.bit_length(), a.denominator.bit_length()) > bits:
        fail("rational arithmetic budget exceeded")
    return a


def log_lower(argument, bound):
    """Prove 0 <= bound <= log2(argument) via integer comparison."""
    a = bounded(argument, MAX_OPERAND_BITS)
    b = bounded(bound, MAX_OPERAND_BITS)
    if a < 1 or b < 0:
        fail("negative coefficient")
    s, t = b.numerator, b.denominator
    if max(s, t) > MAX_EXPONENT:
        fail("log proof exponent budget exceeded")
    if pow(a.numerator, t) < (pow(a.denominator, t) << s):
        fail("invalid logarithm lower bound")
    return b


@dataclass(frozen=True)
class Node:
    kind: str
    support: tuple
    # Deterministic: (child, coefficient); block: (child, multiplicity).
    edges: tuple = ()
    d: int = 1


@dataclass(frozen=True)
class Local:
    # Block nodes choose a policy. Diagonals have one log bound; blocks one
    # log bound per group. Deterministic/units have no local certificate.
    q: tuple = ()
    lower: tuple = ()
    endpoints: tuple = ()
    labels: tuple = ()


def exact_force(nodes, locals_):
    """Propagate a complete one-root witness in parent-before-child order."""
    if not 1 <= len(nodes) == len(locals_) <= MAX_NODES:
        fail("invalid graph size")
    # The root can declare labels not used by any active term.
    if not 1 <= len(nodes[0].support) <= MAX_SITES:
        fail("site budget exceeded")
    root_support = set(nodes[0].support)
    total = {i: ZERO for i in root_support}
    reach = [Q(1)] + [Q(0)] * (len(nodes) - 1)
    for i, (n, c) in enumerate(zip(nodes, locals_)):
        if not 1 <= len(n.support) <= MAX_SITES or len(set(n.support)) != len(n.support):
            fail("support must contain distinct labels")
        if not set(n.support) <= root_support:
            fail("node label is outside root support")
        budget_edges(n.edges)
        for j, v in n.edges:
            if not isinstance(j, int) or not i < j < len(nodes):
                fail("expected parent-before-child DAG")
            if not isinstance(v, int) or v <= 0:
                fail("nonpositive integral edge coefficient")
            bounded(v, MAX_OPERAND_BITS)
            if not set(nodes[j].support) <= set(n.support):
                fail("child outside node support")
            if n.kind == "block" and set(nodes[j].support) != set(n.support):
                fail("block children require explicit common-placement lifts")
        if n.kind == "det":
            if c != Local() or not n.edges:
                fail("unexpected deterministic witness or empty operation")
            for j, v in n.edges:
                reach[j] = bounded(reach[j] + v * reach[i])
            continue
        if n.kind == "unit":
            if n.edges or c != Local():
                fail("unit cannot have children or force")
            continue
        if n.kind == "diag":
            if n.edges or c.q or len(c.lower) != 1 or not isinstance(n.d, int) or n.d <= 0:
                fail("malformed diagonal witness")
            coef = bounded(reach[i] * log_lower(n.d, c.lower[0]))
        elif n.kind == "block":
            if not n.edges or len(n.edges) != len(c.q) or len(c.q) != len(c.lower):
                fail("invalid block policy length")
            qs = [bounded(x, MAX_OPERAND_BITS) for x in c.q]
            if any(x < 0 for x in qs) or sum(qs) != 1:
                fail("invalid block probability")
            coef = Q(0)
            for (j, m), q, l in zip(n.edges, qs, c.lower):
                if q:
                    w = bounded(reach[i] * q)
                    reach[j] = bounded(reach[j] + w)
                    coef = bounded(coef + w * log_lower(m/q, l))
                elif l != 0:
                    fail("absent groups must have zero log bound")
        else:
            fail("unknown node kind")
        if not c.endpoints and not c.labels:
            continue  # select zero in the support body
        for j, f in width_arc_force(n.support, c.endpoints, c.labels).items():
            total[j] = tuple(map(bounded, add(total[j], scale(coef, f))))
    return total, tuple(reach)


def budget_edges(edges):
    if len(edges) > MAX_NODES:
        fail("edge budget exceeded")


def mixture(qs, forces):
    if not 1 <= len(qs) == len(forces) <= MAX_NODES:
        fail("invalid convex mixture length")
    qs = [bounded(q, MAX_OPERAND_BITS) for q in qs]
    if any(q < 0 for q in qs) or sum(qs) != 1:
        fail("invalid witness mixture weights")
    total = {i: ZERO for i in forces[0]}
    for q, force in zip(qs, forces):
        if force.keys() != total.keys():
            fail("mixture requires the same labels")
        for i in total:
            total[i] = tuple(map(bounded, add(total[i], scale(q, force[i]))))
    return total


def lower(force, anchors, boxes=None):
    """Compute an exact objective; reject unbalanced unbounded coordinates."""
    boxes = {} if boxes is None else boxes
    if not set(anchors) <= force.keys() or not set(boxes) <= force.keys():
        fail("constraint on unknown label")
    if anchors.keys() & boxes.keys():
        fail("label cannot be both fixed and bounded")
    value = Q(0)
    for i, f in force.items():
        if i in anchors:
            x, y = map(bounded, anchors[i])
            value = bounded(value + dot(f, (x, y)))
        elif i in boxes:
            a, b = [tuple(map(bounded, endpoint)) for endpoint in boxes[i]]
            if any(x > y for x, y in zip(a, b)):
                fail("inverted box")
            value = bounded(value + sum(min(g*x, g*y) for g, x, y in zip(f, a, b)))
        elif f != ZERO:
            fail("not balanced at an unbounded free label")
    return value


def axis_witness(u, v):
    """Force transferring +x to v and -x to u on any support containing both."""
    return ((EAST, NORTH, WEST), ((v, u), (u, v)))


ANCHORS = {"A": ZERO, "C": (Q(8), Q(0))}
ALL = tuple("ABC")


def fixture(collision=False, shared=False):
    m0, m1 = (1, 2) if collision else (3, 1)
    l0, l1 = (1, 2) if collision else (2, 2)
    d1 = 2 if collision else 8
    q = (Q(1, 2), Q(1, 2)) if collision else (Q(3, 4), Q(1, 4))
    k = int(shared)
    nodes = (
        Node("block", ALL, ((1+k, m0), (2+k, m1))),
        Node("det", ALL, ((3+k, 1),)),
        Node("det", ALL, ((4+k, 1),)),
        Node("diag", tuple("AB"), d=2),
        Node("diag", tuple("BC"), d=d1),
    )
    cert = (
        Local(q, (Q(l0), Q(l1)), *axis_witness("A", "C")),
        Local(),
        Local(),
        Local(lower=(Q(1),), endpoints=axis_witness("A", "B")[0], labels=axis_witness("A", "B")[1]),
        Local(lower=(Q(1 if collision else 3),), endpoints=axis_witness("B", "C")[0], labels=axis_witness("B", "C")[1]),
    )
    if shared:
        # Abstract positive deterministic linear combination: child^2 child^3.
        return (Node("det", ALL, ((1, 2), (1, 3))), *nodes), (Local(), *cert)
    return nodes, cert


def exact_block_height(scale_, heights, multiplicities):
    """Independent dyadic shortcut for the chosen exact optimum fixtures."""
    top = max(heights)
    args = [(Q(h) - top)/scale_ for h in heights]
    if any(k.denominator != 1 for k in args):
        fail("not an integral shift")
    total = sum(m * Q(2)**int(k) for m, k in zip(multiplicities, args))
    n, d = total.numerator, total.denominator
    if n & (n-1) or d & (d-1):
        fail("sum is not an exact power of two")
    return top + scale_ * (n.bit_length() - d.bit_length())


def numerical_control(x, y, collision=False):
    # For any triangle the perimeter is the sum of its three pairwise
    # distances, also on the collinear limit. This bypasses arc integration.
    a, b = math.hypot(x, y), math.hypot(8-x, y)
    half = (8 + a + b) / 2
    if collision:
        return half * math.log2(math.exp2(a/half) + 2*math.exp2(b/half))
    return half * math.log2(3*math.exp2(a/half) + math.exp2(3*b/half))


def rounded_log_below(argument, denominator=64):
    """Exact downward dyadic log bound used by the fixture generator."""
    a = bounded(argument, MAX_OPERAND_BITS)
    if a < 1:
        fail("log fixture expects argument >= 1")
    if not 1 <= denominator <= MAX_EXPONENT:
        fail("unsupported grid resolution")
    lhs = pow(a.numerator, denominator)
    rhs = pow(a.denominator, denominator)
    lo, hi = 0, MAX_EXPONENT + 1
    if lhs >= rhs << hi:
        fail("log fixture exponent budget exceeded")
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if lhs >= rhs << mid:
            lo = mid
        else:
            hi = mid
    return log_lower(a, Q(lo,denominator))


def two_wire_witness(a, b, m0, m1):
    """Rational lower witness for all small power-of-two two-wire fixtures."""
    if not (1 <= a <= 8 and 1 <= b <= 8 and 1 <= m0 <= 8 and 1 <= m1 <= 8):
        fail("outside controlled two-wire fixture family")
    qa = Q(m0, m0 + m1 * (1 << b))
    qc = Q(m0 * (1 << a), m0 * (1 << a) + m1)
    target = Q(b, a + b)
    if target <= qa:
        location, q = "A", qa
    elif target >= qc:
        location, q = "C", qc
    else:
        location, q = "interior", target
    edges = (
        Node("block", ALL, ((1,m0),(2,m1))),
        Node("det", ALL, ((3,1),)), Node("det", ALL, ((4,1),)),
        Node("diag", tuple("AB"), d=1<<a), Node("diag", tuple("BC"), d=1<<b),
    )
    cert = (
        Local((q,1-q), (rounded_log_below(m0/q),rounded_log_below(m1/(1-q))), *axis_witness("A","C")),
        Local(), Local(),
        Local(lower=(Q(a),), endpoints=axis_witness("A","B")[0], labels=axis_witness("A","B")[1]),
        Local(lower=(Q(b),), endpoints=axis_witness("B","C")[0], labels=axis_witness("B","C")[1]),
    )
    force, _ = exact_force(edges, cert)
    if location != "interior":
        # At a collapsed wire, the scaled unit direction is valid anywhere
        # inside the subgradient unit ball, including a rational fraction.
        shrinking = 3 if location == "A" else 4
        if location == "A":
            factor = (1-q)*b/(q*a)
        else:
            factor = q*a/((1-q)*b)
        short = list(cert)
        short[shrinking] = replace(short[shrinking], endpoints=(), labels=())
        zeroed, _ = exact_force(edges, short)
        force = mixture((factor,1-factor), (force,zeroed))
    return location, q, lower(force, ANCHORS)


class CertificateTests(unittest.TestCase):
    def test_asymmetric_global_optimum(self):
        g, reach = exact_force(*fixture())
        self.assertEqual(g, {"A": (Q(-11, 4), Q(0)), "B": ZERO, "C": (Q(11, 4), Q(0))})
        self.assertEqual(reach, (1, Q(3, 4), Q(1, 4), Q(3, 4), Q(1, 4)))
        direct = exact_block_height(8, (6, 6), (3, 1))
        self.assertEqual(lower(g, ANCHORS), direct)
        self.assertEqual(direct, 22)

    def test_scalar_only_optimum(self):
        g, _ = exact_force(*fixture(collision=True))
        self.assertEqual(lower(g, ANCHORS), exact_block_height(8, (8, 0), (1, 2)))
        self.assertEqual(lower(g, ANCHORS), 16)
        # Collision-free controls approach 16 from above.
        near = [numerical_control(8 - 2**-k, 0, collision=True) for k in range(1, 16)]
        self.assertTrue(all(x > y > 16 for x, y in zip(near, near[1:])))

    def test_shared_reach(self):
        g, reach = exact_force(*fixture(shared=True))
        self.assertEqual(reach[1], 5)
        self.assertEqual(lower(g, ANCHORS), 110)

    def test_rational_arc_refinement(self):
        d = (Q(3, 5),Q(4, 5))
        refined = width_arc_force(("A", "B"), (EAST,d,NORTH,WEST), (("B","A"),("B","A"),("A","B")))
        self.assertEqual(refined, {"A": WEST, "B": EAST})
        whole = width_arc_force(("A", "B"), ((1,0),(-1,0)), (("B","A"),))
        self.assertEqual(whole, {"A": (Q(0),Q(-1)), "B": NORTH})

    def test_reject_bad_arc_data(self):
        with self.assertRaisesRegex(ValueError, "unit direction"):
            width_arc_force(("A","B"), (EAST,(Q(0),Q(2)),WEST), (("B","A"),)*2)
        with self.assertRaisesRegex(ValueError, "strictly ordered"):
            width_arc_force(("A","B"), (EAST,NORTH,(Q(3,5),Q(4,5)),WEST), (("B","A"),)*3)
        with self.assertRaisesRegex(ValueError, "outside support"):
            width_arc_force(("A","B"), (EAST,WEST), (("B","C"),))

    def test_reject_bad_entropy_and_budget(self):
        self.assertEqual(log_lower(Q(3,2), Q(1,2)), Q(1,2))
        with self.assertRaisesRegex(ValueError, "invalid logarithm"):
            log_lower(Q(3,2), Q(2,3))
        with self.assertRaisesRegex(ValueError, "exponent budget"):
            log_lower(Q(2), Q(1, MAX_EXPONENT + 1))
        nodes, cert = fixture()
        with self.assertRaisesRegex(ValueError, "invalid block probability"):
            exact_force(nodes, (replace(cert[0], q=(Q(1,2),Q(1,4))), *cert[1:]))

    def test_residual_penalty_and_exact_mixing(self):
        nodes, cs = fixture()
        full, _ = exact_force(nodes, cs)
        unbalanced, _ = exact_force(nodes, (*cs[:4], Local(lower=(Q(3),))))
        opposite = {i: scale(-1, p) for i, p in unbalanced.items()}
        with self.assertRaisesRegex(ValueError, "not balanced"):
            lower(unbalanced, ANCHORS)
        penalty = lower(unbalanced, ANCHORS, {"B": ((0,-1),(8,1))})
        self.assertEqual(penalty, 16)
        mixed = mixture((Q(1,2),Q(1,4),Q(1,4)), (full,unbalanced,opposite))
        self.assertEqual(lower(mixed, ANCHORS), 11)

    def test_collapse_is_scalar_only_and_grid_control(self):
        self.assertAlmostEqual(numerical_control(6,0), 22)
        self.assertAlmostEqual(numerical_control(8,0,collision=True), 16)
        for x in map(lambda k: k/4, range(-8,41)):
            for y in map(lambda k: k/4, range(-8,9)):
                if (x,y) != (6,0):
                    self.assertGreater(numerical_control(x,y), 22)
                if (x,y) != (8,0):
                    self.assertGreater(numerical_control(x,y,collision=True), 16)


    def test_two_wire_parametric_certificates(self):
        tested = set()
        for a in range(1,4):
            for b in range(1,4):
                for m0 in range(1,5):
                    for m1 in range(1,5):
                        loc, _, bound = two_wire_witness(a,b,m0,m1)
                        tested.add(loc)
                        projected = (b + math.log2(b*m1/(a*m0))) / (a+b)
                        x = max(0, min(1, projected))
                        value = 8 * math.log2(m0 * math.exp2(a*x) + m1 * math.exp2(b*(1-x)))
                        self.assertLessEqual(float(bound), value + 1e-12)
                        self.assertLess(value - float(bound), Q(1,8) + 1e-12)
        self.assertEqual(tested, {"A","C","interior"})


def benchmark():
    for name, options in (("asymmetric", {}), ("collision", {"collision": True}), ("shared", {"shared": True})):
        nodes, cs = fixture(**options)
        callback = lambda: lower(exact_force(nodes, cs)[0], ANCHORS)
        print(f"{name}: {callback()}, best of 3 x 300: {min(timeit.repeat(callback, repeat=3, number=300))*1e6/300:.1f} µs/check")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--bench"]:
        benchmark()
    else:
        unittest.main()
