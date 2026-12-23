"""Regenerate exact wide/sparse network fixtures using Python Fraction."""
import argparse
from fractions import Fraction
from pathlib import Path
from random import Random


def raw(parts):
    return f"{parts[0]}/{parts[1]}"


def canonical(q):
    return raw((q.numerator, q.denominator))


def fixtures():
    rng = Random(253)
    m = (1 << 257) + (1 << 129) + 1
    rows = ["# raw A[2,3], B[3,2], C[2,2], expected transposed output[2,2]"]
    # This first chain includes exact cancellation of wide terms and zeros.
    cases = [
        ([(m, 3), (-m, 3), (2, 5), (0, 1), (1, 7), (0, 1)],
         [(3, 1), (0, 1), (3, 1), (0, 1), (5, 2), (0, 1)],
         [(2, 1), (0, 1), (0, 1), (1, 1)]),
    ]

    def parts():
        if rng.randrange(4) == 0:
            return 0, rng.choice([1, -3, 5])
        g = rng.randrange(1, 16)
        n = rng.getrandbits(rng.randint(1, 112)) * g * rng.choice([-1, 1])
        d = (rng.getrandbits(rng.randint(1, 112)) or 1) * g * rng.choice([-1, 1])
        return n, d

    for _ in range(63):
        cases.append(([parts() for _ in range(6)],
                      [parts() for _ in range(6)],
                      [parts() for _ in range(4)]))
    for aa, bb, cc in cases:
        a, b, c = ([Fraction(*v) for v in x] for x in (aa, bb, cc))
        # Written order is li, not il. Independent direct three-way sum.
        expected = [sum(a[i*3+j]*b[j*2+k]*c[k*2+l]
                        for j in range(3) for k in range(2))
                    for l in range(2) for i in range(2)]
        rows.append(" ".join([raw(v) for v in aa+bb+cc] + [canonical(v) for v in expected]))
    return "\n".join(rows) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    file = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "big_rational_network_oracle.txt"
    data = fixtures()
    if args.check:
        if file.read_text(encoding="ascii") != data:
            raise SystemExit("network fixtures differ from independent Fraction arithmetic")
        print(f"verified {len(data.splitlines()) - 1} wide rational tensor networks")
    else:
        file.write_text(data, encoding="ascii", newline="\n")


if __name__ == "__main__":
    main()
