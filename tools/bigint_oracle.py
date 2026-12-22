"""Generate/check signed exact arithmetic fixtures via Python integers."""

import argparse
from math import gcd
from pathlib import Path
from random import Random


def fixtures():
    """"a b modulus a+b a-b a*b trunc_div rem gcd a%modulus" decimal per row."""
    edge = [
        0, 1, -1, 2**31 - 1, 2**31, 2**32 - 1, 2**32, 2**32 + 1,
        -2**32 - 1, 2**63 - 1, -2**63, 2**64 - 1, 2**64, 2**64 + 1,
        -2**127, 2**127 - 1, 2**128 - 1, 2**128, -2**128,
        2**256 - 1, -(2**256 - 1), 2**257 + 2**129 + 10,
    ]
    values = [(a, b) for a in edge for b in edge if b != 0]
    rng = Random(19744)
    for _ in range(120):
        a = rng.getrandbits(rng.randint(1, 768))
        b = rng.getrandbits(rng.randint(1, 768)) or 1
        values.append((a if rng.getrandbits(1) else -a, b if rng.getrandbits(1) else -b))

    cases = ['# a b modulus add sub mul trunc_div rem gcd nonnegative_mod']
    for i, (a, b) in enumerate(values):
        p = [1, 2, 2**32 - 1, 2**32 + 1, 2**63, 2**64 - 1][i % 6]
        q = abs(a) // abs(b)
        if (a < 0) != (b < 0):
            q = -q
        r = a - q * b
        cases.append(" ".join(map(str, (a, b, p, a + b, a - b, a * b, q, r, gcd(a, b), a % p))))
    return "\n".join(cases) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate the versioned fixture")
    args = parser.parse_args()
    file = Path(__file__).resolve().parents[1] / 'tests' / 'fixtures' / 'bigint_oracle.txt'
    data = fixtures()
    if args.check:
        if file.read_text(encoding="ascii") != data:
            raise SystemExit("signed integer fixtures differ from independent Python arithmetic")
        print(f"verified {len(data.splitlines()) - 1} signed arithmetic cases")
    else:
        file.write_text(data, encoding="ascii", newline="\n")


if __name__ == "__main__":
    main()
