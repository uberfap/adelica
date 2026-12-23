"""Independent exact linear-system fixtures: minors and Cramer's rule, not row reduction."""
import argparse
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from random import Random


def determinant(matrix):
    if not matrix:
        return Fraction(1)
    if len(matrix) == 1:
        return matrix[0][0]
    return sum(
        (-1)**j * value * determinant([r[:j] + r[j+1:] for r in matrix[1:]])
        for j, value in enumerate(matrix[0]) if value
    )


def minor(a, rows, columns):
    return [[a[i][j] for j in columns] for i in rows]


def dot(x, y):
    return sum(v*w for v, w in zip(x, y))


def oracle(a, b):
    m, n = len(a), len(a[0])
    pivots, rows = [], ()
    # Independent greedy vector-matroid basis using nonzero minors.
    for j in range(n):
        candidate = pivots + [j]
        witness = next((r for r in combinations(range(m), len(candidate))
                        if determinant(minor(a, r, candidate))), None)
        if witness is not None:
            pivots, rows = candidate, witness
    d = minor(a, rows, pivots)
    denominator = determinant(d)

    def particular(rhs):
        solution = [Fraction(0)] * n
        for offset, pivot in enumerate(pivots):
            c = [row[:offset] + [rhs[i]] + row[offset+1:]
                 for i, row in zip(rows, d)]
            solution[pivot] = determinant(c) / denominator
        return solution

    p = particular(b)
    if any(dot(row, p) != value for row, value in zip(a, b)):
        return pivots, False, [], []
    free = [j for j in range(n) if j not in pivots]
    kernel = []
    for j in free:
        v = particular([-row[j] for row in a])
        v[j] = Fraction(1)
        assert all(dot(row, v) == 0 for row in a)
        kernel.extend(v)
    return pivots, True, p, kernel


def token(x):
    return f"{x.numerator}/{x.denominator}"


def fixtures():
    random = Random(255)
    w = 2**199 + 2**157 + 19
    cases = [
        ([[Fraction(0), Fraction(2, w)], [Fraction(w, 3), Fraction(5, 7)]],
         [Fraction(1, 3), Fraction(1, 5)]),
        ([[Fraction(1, w), Fraction(1, 3), Fraction(0)],
          [Fraction(2, w), Fraction(2, 3), Fraction(0)]],
         [Fraction(1, w + 2), Fraction(2, w + 2)]),
        ([[Fraction(1, w), Fraction(1, 3), Fraction(0)],
          [Fraction(2, w), Fraction(2, 3), Fraction(0)]],
         [Fraction(1, w), Fraction(3, w)]),
        ([[Fraction(0)]*4 for _ in range(3)], [Fraction(0)]*3),
        ([[Fraction(0)]*3 for _ in range(4)], [Fraction(0)]*3 + [Fraction(1, w)]),
    ]
    for case in range(80):
        m, n = random.randint(1, 4), random.randint(1, 4)
        width = 90 if case % 5 == 0 else 8
        def value():
            if random.randrange(4) == 0:
                return Fraction(0)
            return Fraction(random.getrandbits(random.randint(1, width)) *
                            random.choice([-1, 1]),
                            random.getrandbits(random.randint(1, width)) or 1)
        a = [[value() for _ in range(n)] for _ in range(m)]
        if case % 4 == 0 and m > 1:
            a[-1] = [v * Fraction(-7, 3) for v in a[0]]
        if case % 4 == 1:
            for row in a:
                row[-1] = Fraction(0)
        if case % 7 == 0:
            a[0] = [Fraction(0)] * n
        x = [value() for _ in range(n)]
        b = [dot(row, x) for row in a] if case % 2 == 0 else [value() for _ in range(m)]
        cases.append((a, b))
    lines = ["# rows columns | coefficient entries | right-hand side | pivots (- if none) | C/I | particular or - | kernel or -"]
    for a, b in cases:
        pivots, consistent, p, kernel = oracle(a, b)
        lines.append(" | ".join([
            f"{len(a)} {len(a[0])}",
            " ".join(token(x) for row in a for x in row),
            " ".join(token(Fraction(x)) for x in b),
            " ".join(map(str, pivots)) or "-",
            "C" if consistent else "I",
            " ".join(token(x) for x in p) or "-",
            " ".join(token(x) for x in kernel) or "-",
        ]))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    file = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "big_rational_linear_oracle.txt"
    data = fixtures()
    if args.check:
        if file.read_text(encoding="ascii") != data:
            raise SystemExit("linear-system fixture differs from independent exact minors")
        print(f"verified {len(data.splitlines()) - 1} rational systems by minors and Cramer's rule")
    else:
        file.write_text(data, encoding="ascii", newline="\n")


if __name__ == "__main__":
    main()
