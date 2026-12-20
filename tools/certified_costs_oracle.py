#!/usr/bin/env python3
"""Independent exact/guarded reference for the certified-cost probe."""

from decimal import Context, Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_EVEN
from fractions import Fraction
from math import isqrt, isfinite
import random
import struct
import subprocess
import sys


def bits(x):
    return struct.pack(">d", x).hex()


def binary(word):
    return struct.unpack(">d", bytes.fromhex(word))[0]


MAX = binary("7fefffffffffffff")
MAX_Q = Fraction(MAX)
MAX_SQ = MAX_Q ** 2
MIN = binary("0000000000000001")
Q_PREC = 4400
Q_GRID = 1 << Q_PREC
CTX = Context(prec=145, rounding=ROUND_HALF_EVEN)
DOWN = Context(prec=145, rounding=ROUND_FLOOR)
UP = Context(prec=145, rounding=ROUND_CEILING)


def qpair(p):
    return tuple(map(Fraction, p))


def squared(a, b):
    return sum((x - y) ** 2 for x, y in zip(qpair(a), qpair(b)))


def exact_hull(points):
    """Jarvis march with rational determinants; not Rust's hull algorithm."""
    points = sorted(set(map(qpair, points)))
    if len(points) < 3:
        return points
    start = points[0]
    current = start
    hull = []
    while True:
        hull.append(current)
        axis = next(p for p in points if p != current)
        for sweep in points:
            u, v = (sweep[0] - current[0], sweep[1] - current[1])
            r, s = (axis[0] - current[0], axis[1] - current[1])
            d = r * v - s * u
            if d < 0 or (d == 0 and u * u + v * v > r * r + s * s):
                axis = sweep
        current = axis
        if current == start:
            return hull
        assert current not in hull


def rational_sqrt_bounds(square):
    # Compare against a rational grid finer than binary64; exact even when
    # a minute second component makes a max-length edge overflow.
    root = isqrt((square.numerator << (2 * Q_PREC)) // square.denominator)
    lo = Fraction(root, Q_GRID)
    hi = lo if lo * lo == square else Fraction(root + 1, Q_GRID)
    return lo, hi


def perimeter_bounds(points):
    hull = exact_hull(points)
    bounds = [rational_sqrt_bounds(squared(hull[i-1], p)) for i, p in enumerate(hull)]
    return tuple(sum(b[j] for b in bounds) / 2 for j in (0, 1))


def guard(which, operand):
    """Decimal ln and exp are correctly rounded to the context precision."""
    func = getattr(CTX, which)
    rounded = func(operand)
    return CTX.next_minus(rounded), CTX.next_plus(rounded)


LN_TWO = guard("ln", Decimal(2))


def log_bounds(n):
    if n & (n - 1) == 0:
        k = Decimal(n.bit_length() - 1)
        return k, k
    lo, hi = guard("ln", Decimal(n))
    return DOWN.divide(lo, LN_TWO[1]), UP.divide(hi, LN_TWO[0])


def dyadic_log_bounds(value):
    ratio = Fraction(value)
    n, d = ratio.numerator, ratio.denominator
    if n & (n - 1) == 0:
        k = Decimal(n.bit_length() - d.bit_length())
        return k, k
    lo, hi = guard("ln", Decimal.from_float(value))
    return DOWN.divide(lo, LN_TWO[1]), UP.divide(hi, LN_TWO[0])


def spectral_bounds(terms):
    heights = [Fraction(h) * k for h, k, _ in terms]
    if all(x == heights[0] for x in heights):
        # Equal signed exponents factor out, covering exact ties even for
        # noninteger heights.
        exact = heights[0]
        lo = DOWN.divide(Decimal(exact.numerator), Decimal(exact.denominator))
        hi = UP.divide(Decimal(exact.numerator), Decimal(exact.denominator))
        a, b = log_bounds(sum(c for _, _, c in terms))
        return DOWN.add(lo, a), UP.add(hi, b)
    if all(h.is_integer() for h, _, _ in terms):
        # Exact diagonal block control with integer normalized exponents.
        return log_bounds(sum(c << (int(h) * k) for h, k, c in terms))
    lo = hi = Decimal(0)
    for h, k, c in terms:
        d = Decimal.from_float(h)
        x = DOWN.multiply(DOWN.multiply(d, Decimal(k)), LN_TWO[0])
        y = UP.multiply(UP.multiply(d, Decimal(k)), LN_TWO[1])
        lo = DOWN.add(lo, DOWN.multiply(Decimal(c), guard("exp", x)[0]))
        hi = UP.add(hi, UP.multiply(Decimal(c), guard("exp", y)[1]))
    a, b = guard("ln", lo)[0], guard("ln", hi)[1]
    return max(Decimal(0), DOWN.divide(a, LN_TWO[1])), UP.divide(b, LN_TWO[0])


def verify_distance(answer, target):
    if target > MAX_SQ:
        assert answer == "ERR Unrepresentable", answer
        return
    lo, hi = map(binary, answer.split())
    assert Fraction(lo) ** 2 <= target <= Fraction(hi) ** 2, (answer, target)
    if lo != hi:
        assert int(bits(hi), 16) - int(bits(lo), 16) == 1, answer


def verify_q(answer, target):
    if target > MAX_Q:
        assert answer == "ERR Unrepresentable", answer
        return
    lo, hi = map(binary, answer.split())
    assert Fraction(lo) <= target <= Fraction(hi), (answer, target)
    if lo != hi:
        assert int(bits(hi), 16) - int(bits(lo), 16) == 1, answer


def verify_bounds(answer, target, convert):
    if target[0] > MAX_Q:
        assert answer in ["ERR Unrepresentable", "ERR UnresolvedUpperBound"], answer
        return
    if answer == "ERR UnresolvedUpperBound":
        # Fixtures marked finite below should not need this escape.
        raise AssertionError(("unexpected unresolved", target))
    lo, hi = map(lambda word: convert(binary(word)), answer.split())
    assert lo <= target[0] <= target[1] <= hi, (answer, target)


def cases():
    rng = random.Random(9715165)
    atoms = [0., -0., MIN, -MIN, 2 * MIN, 1., -2., 2. ** -1022,
             2. ** 100, -2. ** -100, MAX, -MAX, MAX * 0.375]
    four = [((0., 0.), (MAX, MIN)), ((MAX, MAX), (MAX, MIN)),
            ((MAX, 0.), (0., 0.)), ((MIN, MIN), (0., 0.)),
            ((1., 1.), (1., MIN)), ((MAX, MAX), (MAX, MAX))]
    for _ in range(90):
        words = [binary(f"{rng.getrandbits(64):016x}") for _ in range(4)]
        finite = [x if isfinite(x) else 0. for x in words]
        four.append((tuple(finite[:2]), tuple(finite[2:])))
    for _ in range(60):
        four.append((tuple(rng.choices(atoms, k=2)), tuple(rng.choices(atoms, k=2))))
    for a, b in four:
        yield "d " + " ".join(map(bits, a + b)), "distance", squared(a, b)
    for x, y in zip(atoms, reversed(atoms)):
        for mode, value in [("a", Fraction(abs(x)) + Fraction(abs(y))),
                            ("m", Fraction(abs(x)) * Fraction(abs(y)))]:
            yield f"{mode} {bits(abs(x))} {bits(abs(y))}", "arith", value
    for _ in range(72):
        x, y = (abs(probe) if isfinite(probe) else 1. for probe in (
            binary(f"{rng.getrandbits(64):016x}") for _ in range(2)))
        q, r = Fraction(x), Fraction(y)
        yield f"x {bits(x)} {bits(y)}", "arith", max(0, q-r)
        if r:
            yield f"q {bits(x)} {bits(y)}", "arith", q/r
    log_points = [1., 2., 3., 2. ** 100, MAX, binary("3ff0000000000001")]
    log_points += [1. + rng.random() for _ in range(26)]
    for x in log_points:
        yield f"g {bits(x)}", "decimal", dyadic_log_bounds(x)
    counts = [1, 2, 3, 5, 7, (1 << 128) - 1]
    for k in [1, 52, 53, 60, 61, 64, 106, 127]:
        counts += [(1 << k) - 1, 1 << k, (1 << k) + 1]
    counts += [rng.getrandbits(rng.randrange(1, 129)) or 1 for _ in range(80)]
    for count in counts:
        yield f"l {count}", "decimal", log_bounds(count)
    hull_cases = [[(0., 0.)], [(0., 0.), (0., -0.)], [(0., 0.), (3., 0.), (0., 4.)],
                  [(0., 0.), (MIN, 0.), (MIN, MIN), (0., MIN)],
                  [(0., 0.), (MIN, 0.), (0., MIN)],
                  [(0., 0.), (MAX * 0.6, 0.), (MAX * 0.6, MAX * 0.1), (0., MAX * 0.1)],
                  [(-MAX, 0.), (MAX, 0.), (MAX, 1.)]]
    for _ in range(32):
        scale = 2. ** rng.choice([-1022, -500, 0, 500, 992])
        hull_cases.append([(rng.randrange(-9, 10) * scale, rng.randrange(-8, 8) * scale)
                           for _ in range(rng.randrange(2, 11))])
    for hull in hull_cases:
        yield "h " + " ".join(bits(x) for pair in hull for x in pair), "hull", perimeter_bounds(hull)
    block_cases = [
        [(1., 1, 2), (1., 1, 2)],
        [(0., 1, 1), (1., 1, 1)],
        [(0., 1, 1), (1., 128, 1)],
        [(0., 1, (1 << 128) - 1), (1., 256, 1)],
        [(1., 8, (1 << 128) - 1), (0., 4, (1 << 128) - 1)],
        [(1., 1, (1 << 128) - 1), (1., 1, (1 << 128) - 1)],
        [(0.125, 3, 5), (0.25, 4, 7), (0.875, 3, 11)],
    ]
    for _ in range(35):
        block_cases.append([
            (rng.randrange(17) / 16., rng.randrange(1, 24), rng.getrandbits(rng.randrange(1, 129)) or 1)
            for _ in range(rng.randrange(1, 7))
        ])
    for _ in range(50):
        block_cases.append([
            (rng.random(), rng.randrange(1, 430), rng.getrandbits(rng.randrange(1, 129)) or 1)
            for _ in range(rng.randrange(1, 7))
        ])
    for terms in block_cases:
        yield "b " + " ".join(f"{bits(h)} {k} {c}" for h, k, c in terms), "decimal", spectral_bounds(terms)


def main():
    all_cases = list(cases())
    probe = subprocess.run(
        [sys.argv[1]], input="".join(f"{request}\n" for request, _, _ in all_cases),
        text=True, capture_output=True, check=True,
    )
    results = probe.stdout.splitlines()
    assert len(results) == len(all_cases), (len(results), len(all_cases))
    for (request, kind, expected), output in zip(all_cases, results):
        try:
            if kind == "distance":
                verify_distance(output, expected)
            elif kind == "arith":
                verify_q(output, expected)
            elif kind == "hull":
                verify_bounds(output, expected, Fraction)
            else:
                verify_bounds(output, expected, Decimal.from_float)
        except (ValueError, AssertionError) as error:
            raise AssertionError((request, output, expected)) from error
    totals = {kind: sum(item[1] == kind for item in all_cases)
              for kind in ("distance", "arith", "hull", "decimal")}
    print(f"Verified {len(all_cases)} independent exact/guarded cases: {totals}")


if __name__ == "__main__":
    main()
