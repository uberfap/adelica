#!/usr/bin/env python3
"""Regenerate/check golden values using Python exact integers and direct CRT."""

import argparse
import itertools
import math
from pathlib import Path


PRIMES = (1000000007, 1000000009, 998244353, 469762049,
          167772161, 754974721, 1224736769)
SIGN = -(2**170 + 912696756598774218)
NUMERATOR = -18446744073709551556
DENOMINATOR = 18446744073709551557
N = (1 << 63) - 1
MATRIX = ((0, N, 0), (N, 0, 0), (0, 0, N))


def direct_crt(residues, primes):
    modulus = math.prod(primes)
    return sum(
        residue * (modulus // p) * pow(modulus // p, -1, p)
        for residue, p in zip(residues, primes)
    ) % modulus


def determinant(matrix):
    n = len(matrix)
    return sum(
        (-1) ** sum(p[i] > p[j] for i in range(n) for j in range(i + 1, n))
        * math.prod(matrix[i][j] for i, j in enumerate(p))
        for p in itertools.permutations(range(n))
    )


def fixture():
    assert all(
        all(p % d != 0 for d in range(2, math.isqrt(p) + 1)) for p in PRIMES
    )
    modulus = math.prod(PRIMES)
    assert modulus > 2**128
    assert 2 * abs(SIGN) < modulus
    assert 2 * ((1 << 64) - 1) ** 2 < modulus
    assert math.gcd(NUMERATOR, DENOMINATOR) == 1
    signed = [SIGN % p for p in PRIMES]
    rational = [NUMERATOR * pow(DENOMINATOR, -1, p) % p for p in PRIMES]
    det = determinant(MATRIX)
    bound = math.prod(sum(abs(x) for x in row) for row in MATRIX)
    assert math.prod(PRIMES[:-1]) <= 2 * bound < modulus
    assert det == -bound and abs(det) > 2**128
    values = (
        ("primes", PRIMES),
        ("modulus", modulus),
        ("signed_value", SIGN),
        ("signed_residues", signed),
        ("signed_representative", direct_crt(signed, PRIMES)),
        ("rational_numerator", NUMERATOR),
        ("rational_denominator", DENOMINATOR),
        ("rational_residues", rational),
        ("rational_representative", direct_crt(rational, PRIMES)),
        ("determinant", det),
        ("det_residues", [det % p for p in PRIMES]),
    )
    return "".join(
        f"{name}={value if isinstance(value, int) else ','.join(map(str, value))}\n"
        for name, value in values
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    file = Path(__file__).resolve().parents[1] / "tests" / "data" / "modular_reconstruction.txt"
    data = fixture()
    if args.check:
        if data != file.read_text(encoding="utf-8"):
            raise SystemExit("modular reconstruction golden fixture differs")
        print("Exact independent modular reconstruction golden fixture passed")
    else:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(data, encoding="utf-8")


if __name__ == "__main__":
    main()
