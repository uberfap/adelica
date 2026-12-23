"""Regenerate rational square fixtures using independent Leibniz and cofactor formulas."""
import argparse
from fractions import Fraction
from itertools import combinations, permutations
from pathlib import Path
from random import Random


def determinant(a):
    n = len(a)
    out = Fraction(0)
    for p in permutations(range(n)):
        sign = (-1)**sum(p[i] > p[j] for i in range(n) for j in range(i+1, n))
        term = Fraction(sign)
        for i, j in enumerate(p):
            term *= a[i][j]
        out += term
    return out


def rank(a):
    n = len(a)
    for r in range(n, 0, -1):
        for rows in combinations(range(n), r):
            for columns in combinations(range(n), r):
                if determinant([[a[i][j] for j in columns] for i in rows]):
                    return r
    return 0


def inverse(a, det):
    n = len(a)
    return [(-1)**(i+j)*determinant([[a[row][column] for column in range(n) if column != i]
                                     for row in range(n) if row != j])/det
            for i in range(n) for j in range(n)]


def token(x):
    return f"{x.numerator}/{x.denominator}"


def fixtures():
    random = Random(257)
    w = 2**257 + 2**193 + 17
    cases = [
        [[Fraction(0)]],
        [[Fraction(-3, w)]],
        [[Fraction(0), Fraction(w, 11)], [Fraction(2, 7), Fraction(3, 5)]],
        [[Fraction(w, 3), Fraction(-w, 7)], [Fraction(w, 3), Fraction(-w, 7)]],
        [[Fraction(0), Fraction(1), Fraction(0)],
         [Fraction(0), Fraction(0), Fraction(1)],
         [Fraction(1, w), Fraction(3, 7), Fraction(2, 5)]],
        [[Fraction(0)]*4 for _ in range(4)],
    ]
    for case in range(74):
        n = random.randint(1, 4)
        width = 90 if case % 5 == 0 else 8
        def value():
            if random.randrange(4) == 0:
                return Fraction(0)
            return Fraction(random.getrandbits(random.randint(1, width))*random.choice([-1, 1]),
                            random.getrandbits(random.randint(1, width)) or 1)
        a = [[value() for _ in range(n)] for _ in range(n)]
        if case % 4 == 0 and n > 1:
            a[-1] = [v*Fraction(-17, 7) for v in a[0]]
        if case % 4 == 1:
            for row in a:
                row[-1] = Fraction(0)
        if case % 7 == 0:
            a[0] = [Fraction(0)]*n
        cases.append(a)
    lines = ["# order | coefficients | exact rank | determinant | cofactor inverse or -"]
    for a in cases:
        n = len(a)
        det = determinant(a)
        r = n if det else rank(a)
        inv = inverse(a, det) if det else []
        if det:
            assert all(sum(a[i][k]*inv[k*n+j] for k in range(n)) == (i == j)
                       for i in range(n) for j in range(n))
        lines.append(" | ".join([str(n), " ".join(token(x) for row in a for x in row),
                                 str(r), token(det), " ".join(token(x) for x in inv) or "-"]))
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    file = Path(__file__).resolve().parents[1]/"tests"/"fixtures"/"big_rational_square_oracle.txt"
    data = fixtures()
    if args.check:
        if file.read_text(encoding="ascii") != data:
            raise SystemExit("square fixtures differ from independent exact determinants/cofactors")
        print(f"verified {len(data.splitlines())-1} rational square matrices by Leibniz/minors/cofactors")
    else:
        file.write_text(data, encoding="ascii", newline="\n")


if __name__ == "__main__":
    main()
