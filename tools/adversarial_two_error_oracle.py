#!/usr/bin/env python3
"""Independent reproductions around the valid two-error domain.

These probes make no calls to adelica. The absolute-residual verdicts use
exact rational arithmetic in Q(sqrt(S)); the logarithmic-residual pair
uses stable signs at two high Decimal precisions, not certified intervals.
"""

from decimal import Decimal as D, localcontext
from fractions import Fraction as F
import math
import struct
from typing import NamedTuple


class Case(NamedTuple):
    name: str
    support: int
    b: int
    q: int
    value: float
    logarithmic: bool = False


def from_bits(bits: int) -> float:
    return struct.unpack(">d", bits.to_bytes(8, "big"))[0]


CASES = (
    Case("exact absolute boundary", 225, 0, 1, 5.0),
    Case("immediately below absolute boundary", 9, 0, 1, math.nextafter(1.0, 0.0)),
    Case("strictly over absolute b>0 cutoff", 3, 1, 4, from_bits(0x3FDB624D8D14AB6C)),
    Case("strictly over log2 b>0 cutoff", 2, 1, 2, from_bits(0xBFFDA405F5B7BBE7), True),
    Case("adjacent valid log2 input", 2, 1, 2, from_bits(0xBFFDA405F5B7BBE8), True),
)
EXPECTED = (0, -1, 1, 1, -1)


def sign(x):
    return (x > 0) - (x < 0)


def absolute_sign(case: Case) -> int:
    """Compare (1 + 3 R / sqrt(S))^(b+q) with 2^q, exactly."""
    s = case.support
    u, v = F(1), 3 * F(case.value) / s
    x, y = F(1), F(0)
    for _ in range(case.b + case.q):
        x, y = x * u + s * y * v, x * v + y * u
    target = (1 << case.q) - x
    # Compare y sqrt(S) to target by squaring only nonnegative sides.
    if target < 0:
        return 1
    return sign(s * y * y - target * target)


def decimal_margin(case: Case, precision: int) -> D:
    with localcontext() as ctx:
        ctx.prec = precision
        ln2 = D(2).ln()
        residual = D.from_float(case.value)
        if case.logarithmic:
            residual = (residual * ln2).exp()
        norm = D(case.support).sqrt()
        return (1 + 3 * residual / norm).ln() / ln2 - D(case.q) / D(case.b + case.q)


def main() -> None:
    for case, expected in zip(CASES, EXPECTED, strict=True):
        standard = decimal_margin(case, 120)
        confirmed = decimal_margin(case, 220)
        verdict = sign(confirmed) if case.logarithmic else absolute_sign(case)
        assert verdict == expected
        if expected != 0:
            assert sign(standard) == sign(confirmed) == expected
        margin = "0 (exact algebraic comparison)" if expected == 0 else f"{confirmed:+.30e}"
        print(f"{case.name}: input={case.value.hex()}, alpha+beta-1={margin}")


if __name__ == "__main__":
    main()
