#!/usr/bin/env python3
"""Regenerate adjacent-float brackets for the narrow alpha.3 certificates."""

import argparse
from decimal import Decimal as D, localcontext
from fractions import Fraction as Q
import math
from pathlib import Path
import struct

from alpha2_decimal_oracle import masses, rank_profile


def bits(x):
    return struct.pack(">d", x).hex()


def bracket(x):
    y = float(x)
    assert math.isfinite(y) and x >= 0
    exact = D.from_float(y)
    if exact == x:
        return bits(y), bits(y)
    if exact < x:
        return bits(y), bits(math.nextafter(y, math.inf))
    return bits(math.nextafter(y, -math.inf)), bits(y)


def cases():
    with localcontext() as ctx:
        ctx.prec = 200
        xy = ((0, 0), (3, 0), (0, 4))
        angle = masses(xy)
        # Exact right-triangle masses are 1,2,3 (fixture alpha2 independently
        # reconstructs them using rational-ordered angular antiderivatives).
        exact_angle = {2: D(2), 4: D(3), 6: D(1)}
        assert all(abs(angle[k] - v) < D('1e-190') for k, v in exact_angle.items())
        ab, ac = {2: 2, 4: 1, 6: 2}, {2: 1, 4: 2, 6: 2}
        yield "equal.h", D(9)
        yield "equal.i", D(9)
        yield "equal.g", D(0)
        for label, rows, counts in (
            ("unit", (ab, ac), (1, 1)),
            ("weighted", (ab, ac), (3, 7)),
            ("huge", (ab, ac), (1, 1 << 127)),
            ("power", ({k: v**5 for k,v in ab.items()}, {k: v**7 for k,v in ac.items()}), (2, 3)),
        ):
            h, i, g, *_ = rank_profile(exact_angle, rows, counts)
            assert abs(i - h - g) < D("1e-185")
            yield label + ".h", h
            yield label + ".i", i
            yield label + ".g", g

        height = D(2) ** -600
        # Cancellation-free form of sqrt(1 + h^2) - 1.
        t = height**2 / ((1 + height**2).sqrt() + 1)
        narrow = masses(((-1, 0), (1, 0), (0, Q(1, 1 << 600))))
        assert abs(narrow[4] / t - 1) < D("1e-180")
        yield "narrow.mass", t
        yield "log.max128", D((1 << 128)-1).ln() / D(2).ln()
        yield "distance.sqrt2_subnormal", D.from_float(float.fromhex("0x0.0000000000001p-1022")) * D(2).sqrt()
        yield "quotient.third", D(1) / 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = "".join(f"{key}\t{lo}\t{hi}\n" for key, x in sorted(cases())
                  for lo, hi in [bracket(x)])
    if args.check:
        path = Path(__file__).resolve().parents[1] / "tests" / "alpha3_verification" / "certified.tsv"
        assert path.read_text(encoding="utf-8") == out, "outward reference changed"
        print(f"verified {len(out.splitlines())} adjacent-float brackets")
    else:
        print(out, end="")


if __name__ == "__main__":
    main()
