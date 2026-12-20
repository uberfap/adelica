#!/usr/bin/env python3
"""Independent rational/Decimal oracle for opt-in alpha.3 cost certification.

Usage: python tools/alpha3_certified_probe.py path/to/examples/certified_cost_probe
Uses rational squared distances, brute supporting edges (not monotone hull),
and Decimal logs/roots. All inputs are synthetic stored binary64 values.
"""
from collections import Counter
from decimal import Decimal as D, localcontext
from fractions import Fraction as Q
import itertools
import math
import random
import struct
import subprocess
import sys


def f64(bits):
    return struct.unpack(">d", bits.to_bytes(8, "big"))[0]


def bits(x):
    return struct.pack(">d", x).hex()


def dec(q):
    return D(q.numerator) / D(q.denominator)


def distance_sq(p, q):
    return sum((Q(a) - Q(b)) ** 2 for a, b in zip(p, q, strict=True))


def cross(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def within_endpoints(a, b, p):
    return sum((x - y) * (x - z) for x, y, z in zip(p, a, b, strict=True)) <= 0


def half_perimeter(points):
    ps = sorted(set(tuple(map(Q, p)) for p in points))
    if len(ps) < 2:
        return D(0)
    if all(cross(ps[0], ps[-1], p) == 0 for p in ps):
        return dec(distance_sq(ps[0], ps[-1])).sqrt()
    edges = []
    for a, b in itertools.combinations(ps, 2):
        sides = [cross(a, b, p) for p in ps]
        if min(sides) < 0 < max(sides):
            continue
        if not all(within_endpoints(a, b, p) for p, side in zip(ps, sides, strict=True) if not side):
            continue
        edges.append(dec(distance_sq(a, b)).sqrt())
    assert len(edges) >= 3
    return sum(edges) / 2


def log2(n):
    if n & (n - 1) == 0:
        return D(n.bit_length() - 1)
    return D(n).ln() / D(2).ln()


def cases():
    seed = random.Random(0x640ECC19)
    minp = f64(1)
    maximum = f64(0x7FEF_FFFF_FFFF_FFFF)

    def wild():
        exp = seed.choice((0, 1, 2, 15, 700, 1022, 1023, 1030, 1450, 2045, 2046))
        return f64((seed.randrange(2) << 63) | (exp << 52) | seed.getrandbits(52))

    for p, q in [
        ((-0., 0.), (0., -0.)), ((minp, minp), (0., 0.)),
        ((1., 1.), (1. + 2.**-52, 1. - 2.**-53)),
        ((maximum, 0.), (0., 0.)), ((maximum, minp), (0., 0.)),
        ((maximum, 0.), (-maximum, 0.)),
    ] + [((wild(), wild()), (wild(), wild())) for _ in range(160)]:
        yield ("d " + " ".join(bits(x) for x in (*p, *q)), "d", distance_sq(p, q))

    for pts in [
        [(0., 0.), (3., 0.), (0., 4.)],
        [(0., 0.), (1., 0.), (1., minp), (0., minp)],
        [(0.,0.), (maximum,0.), (0.,minp)],
        [(0., 0.), (maximum, 0.), (-maximum, 0.)],
        [(5., 5.), (5., 5.)],
    ] + [[(float(seed.randrange(-20,21)),float(seed.randrange(-20,21)))
         for _ in range(2+i%8)] for i in range(80)]:
        yield ("h " + " ".join(bits(x) for p in pts for x in p), "h", half_perimeter(pts))

    for _ in range(96):
        x, y = abs(wild()), abs(wild())
        qx, qy = Q(x), Q(y)
        for tag, result in (
            ("a", qx + qy), ("m", qx * qy), ("x", max(Q(0), qx - qy))
        ):
            yield (f"{tag} {bits(x)} {bits(y)}", tag, result)
        if qy:
            yield (f"q {bits(x)} {bits(y)}", "q", qx / qy)

    with localcontext() as ctx:
        ctx.prec = 150
        for x in [1.0, math.nextafter(1., math.inf), 1.5, maximum] + [
            abs(wild()) for _ in range(80)
        ]:
            if x < 1:
                continue
            qx = Q(x)
            numerator, denominator = qx.numerator, qx.denominator
            exact = (numerator & (numerator - 1) == 0)
            reference = (D(numerator.bit_length() - denominator.bit_length()) if exact
                         else dec(qx).ln() / D(2).ln())
            yield (f"g {bits(x)}", "g", reference)

    with localcontext() as ctx:
        ctx.prec = 150
        for n in [1,2,3,7,9,15, 2**128-1] + [(1 << i) + delta for i in range(9,128,13)
             for delta in (-1,0,1)] + [seed.randrange(1,2**128) for _ in range(80)]:
            yield (f"l {n}", "l", log2(n))

    with localcontext() as ctx:
        ctx.prec = 150
        ln2 = D(2).ln()
        for groups in [
            [(0.,1,1),(1.,1,1)],
            [(0.,1,2**127),(2.**-49,1,2**127)],
            [(0.,1,1),(1.,3000,2**127)],
            [(0.,1,2**127),(0.,1,2**127)],
        ] + [[(seed.randrange(33)/32, seed.randrange(1,65),seed.randrange(1,2**100))
             for _ in range(2+i%6)] for i in range(60)]:
            values = [D(m)*(ln2 * D.from_float(x) * D(n)).exp() for x,n,m in groups]
            heights = [Q(x) * n for x, n, _ in groups]
            if all(h.denominator == 1 for h in heights):
                expected = log2(sum(m << int(h) for h, (_, _, m) in zip(heights, groups, strict=True)))
            else:
                expected = sum(values).ln()/ln2
            words = " ".join(f"{bits(x)} {n} {m}" for x,n,m in groups)
            yield ("b " + words, "b", expected)



def main(binary):
    with localcontext() as ctx:
        # Handles even a largest-normal + tiny positive geometric correction.
        ctx.prec = 1_600
        data = tuple(cases())
    output = subprocess.run([binary], check=True, input="\n".join(x[0] for x in data)+"\n",
                            capture_output=True, text=True, timeout=60).stdout.splitlines()
    tested, unresolved = Counter(), Counter()
    max_f = f64(0x7FEF_FFFF_FFFF_FFFF)
    for (query, typ, reference), line in zip(data, output, strict=True):
        tested[typ] += 1
        rational = typ in {"d", "a", "m", "x", "q"}
        max_value = Q(max_f)**2 if typ == "d" else Q(max_f) if rational else D.from_float(max_f)
        if line.startswith("ERR "):
            if line == "ERR Unrepresentable":
                assert reference > max_value, (query, line, reference)
            elif line == "ERR UnresolvedUpperBound" and typ in ("h","b"):
                unresolved[typ] += 1
            else:
                raise AssertionError((query, line))
            continue
        lo, hi = (f64(int(t, 16)) for t in line.split())
        assert 0 <= lo <= hi and math.isfinite(hi), (query, line)
        if typ == "d":
            assert Q(lo)**2 <= reference <= Q(hi)**2, (query, line, reference)
            assert lo == hi or math.nextafter(lo, math.inf) == hi
        elif rational:
            assert Q(lo) <= reference <= Q(hi), (query, line, reference)
            assert lo == hi or math.nextafter(lo, math.inf) == hi
        else:
            lo, hi = (D.from_float(x) for x in (lo,hi))
            assert lo <= reference <= hi, (query, line, reference)
    print("verified " + str(sum(tested.values())) + " isolated probes; counts=" + str(dict(tested))
          + "; unresolved=" + str(dict(unresolved)))


if __name__ == "__main__":
    main(sys.argv[1])
