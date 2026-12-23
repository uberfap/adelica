"""Generate/check bounded-rational fixtures independently using Python Fraction."""
import argparse
from fractions import Fraction
from itertools import product
from pathlib import Path
from random import Random


def raw(parts):
    return f"{parts[0]}/{parts[1]}"


def canonical(q):
    return raw((q.numerator, q.denominator))


def fixtures():
    rng = Random(251)
    m = (1 << 127) + 1
    big = (1 << 257) + (1 << 129) + 1
    edge = [
        (0, 1), (0, -big), (1, 1), (-1, 1), (1, -3), (-1, -5),
        (m, 3), (3, m), (-m, m + 2), (m - 1, m + 1),
        (big, -7), (7, big), (big * 9, -27),
    ]
    pairs = list(product(edge, repeat=2))

    def parts(bits):
        n = rng.getrandbits(rng.randint(1, bits))
        d = rng.getrandbits(rng.randint(1, bits)) or 1
        g = rng.randrange(1, 65)
        return n * g * rng.choice([-1, 1]), d * g * rng.choice([-1, 1])

    pairs += [(parts(384), parts(384)) for _ in range(120)]
    # Consecutive Fibonacci ratios share exceptionally long continued
    # fractions. This checks ordering without using cross products.
    f = [0, 1]
    for _ in range(150):
        f.append(f[-1] + f[-2])
    for n in (30, 60, 90, 120, 149):
        pairs.extend([((f[n + 1], f[n]), (f[n], f[n - 1])),
                      ((-f[n + 1], f[n]), (-f[n], f[n - 1]))])

    rows = ["# scalar: s rawA rawB A B sum difference product quotient comparison reciprocal"]
    for a, b in pairs:
        x, y = Fraction(*a), Fraction(*b)
        results = [canonical(q) for q in (x, y, x + y, x - y, x * y)]
        rows.append(" ".join(["s", raw(a), raw(b)] + results + [
            canonical(x / y) if y else "-",
            str((x > y) - (x < y)),
            canonical(1 / x) if x else "-",
        ]))

    rows.append("# tensor: t six raw left coefficients, six raw right coefficients, four expected outputs")
    for _ in range(40):
        left = [parts(144) for _ in range(6)]
        right = [parts(144) for _ in range(6)]
        a, b = list(map(lambda x: Fraction(*x), left)), list(map(lambda x: Fraction(*x), right))
        out = [sum(a[i * 3 + j] * b[j * 2 + k] for j in range(3))
               for i in range(2) for k in range(2)]
        rows.append(" ".join(["t"] + list(map(raw, left + right)) + list(map(canonical, out))))
    return "\n".join(rows) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    file = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "big_rational_oracle.txt"
    data = fixtures()
    if args.check:
        if file.read_text(encoding="ascii") != data:
            raise SystemExit("rational fixtures differ from independent Python Fraction arithmetic")
        print(f"verified {sum(row.startswith('s ') for row in data.splitlines())} scalar pairs and "
              f"{sum(row.startswith('t ') for row in data.splitlines())} tensor contractions")
    else:
        file.write_text(data, encoding="ascii", newline="\n")


if __name__ == "__main__":
    main()
