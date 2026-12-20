#!/usr/bin/env python3
"""Independent 150-digit angular and entropy fixtures for the alpha.2 audit.

Angular intervals are ordered with exact Fraction cross products of event
rays. Within each interval the order is an exact rational dot product.
Mass uses analytic integrals and stable endpoint gaps. This is not a
difference-hull classifier or a production quadrature implementation.
"""

from decimal import Decimal as D, localcontext
from fractions import Fraction as Q
from functools import cmp_to_key
from pathlib import Path
import argparse


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def det(a, b):
    return a[0] * b[1] - a[1] * b[0]


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1])


def dec(x):
    return D(x.numerator) / D(x.denominator)


def log2(x):
    return x.ln() / D(2).ln()


def canonical(mask, n):
    return mask ^ ((1 << n) - 1) if mask & 1 else mask


def masses(points):
    """Treat coordinates exactly as passed (ints or Fractions are useful)."""
    points = [tuple(map(Q, p)) for p in points]
    rays = set()
    for i, p in enumerate(points):
        for q in points[:i]:
            dx, dy = sub(p, q)
            a, b = -dy, dx
            if b == 0:
                continue  # both horizontal boundary rays already below
            scale = max(abs(a), abs(b)) * (1 if b > 0 else -1)
            rays.add((a / scale, b / scale))
    order = [(Q(1), Q(0)), *sorted(rays, key=cmp_to_key(
        lambda a, b: -1 if det(a, b) > 0 else 1 if det(a, b) < 0 else 0
    )), (Q(-1), Q(0))]
    result = {}
    for lo, hi in zip(order, order[1:]):
        cross = det(lo, hi)
        assert cross >= 0
        # Any positive linear combination lies in the same open interval.
        # If both endpoints are antipodal, use the upper vertical ray.
        v = tuple(a + b for a, b in zip(lo, hi, strict=True)) if cross else (Q(0), Q(1))
        projected = sorted(range(len(points)), key=lambda i: (dot(points[i], v), i))
        if cross:
            l, h = dec(dot(lo, lo)).sqrt(), dec(dot(hi, hi)).sqrt()
            sine = dec(cross) / (l * h)
            d = dot(lo, hi)
            cosine = dec(d) / (l * h)
            half_tangent = sine / (1 + cosine) if d >= 0 else (1 - cosine) / sine
        prefix = 0
        for left, right in zip(projected, projected[1:]):
            prefix |= 1 << left
            delta = sub(points[right], points[left])
            if not cross:
                mass = dec(delta[1])
            else:
                g0, g1 = dot(delta, lo), dot(delta, hi)
                assert g0 >= 0 and g1 >= 0
                # Integral of the unit direction over the interval is
                # tan(angle/2) times the sum of the two unit endpoints.
                # Summing nonnegative endpoint gaps avoids cancellation.
                mass = half_tangent * (dec(g0) / l + dec(g1) / h) / 2
            assert mass >= 0
            if mass:
                key = canonical(prefix, len(points))
                result[key] = result.get(key, D(0)) + mass
    return result


def rank_profile(angular, rows, counts):
    """Independent Decimal profile: rows are manually enumerated cut ranks."""
    pairs = tuple(sorted(angular.items()))
    total = sum(v for _, v in pairs)
    counts = tuple(map(D, counts))
    h = tuple(sum(w * log2(D(row[mask])) for mask, w in pairs) for row in rows)
    weight = tuple(m * D(2) ** (value / total) for m, value in zip(counts, h, strict=True))
    ratios = tuple(x / sum(weight) for x in weight)
    spectral = total * log2(sum(weight))
    integral = D(0)
    reverse_kl = D(0)
    entropy = -sum(p * log2(p) for p in ratios)
    per_copy_entropy = -sum(p * log2(p / m) for p, m in zip(ratios, counts, strict=True))
    for mask, w in pairs:
        parts = tuple(m * r[mask] for m, r in zip(counts, rows, strict=True))
        cut_rank = sum(parts)
        integral += w * log2(cut_rank)
        reverse_kl += w * sum(p * log2(p / (q / cut_rank))
                              for p, q in zip(ratios, parts, strict=True))
    return spectral, integral, reverse_kl, entropy, per_copy_entropy, ratios[0]


def controls():
    triangle = ((0, 0), (3, 0), (0, 4))
    square = ((0, 0), (2, 0), (2, 2), (0, 2))
    t = Q(1, 1 << 600)
    narrow = ((-1, 0), (1, 0), (0, t))
    twice_max = ((-Q(float.fromhex("0x1.fffffffffffffp1023")), 0),
                 (Q(float.fromhex("0x1.fffffffffffffp1023")), 0))
    data = {}
    for label, points in (
        ("triangle", triangle),
        ("square", square),
        ("narrow", narrow),
        ("twice_max", twice_max),
        ("colocated", ((0, 0), (0, 0), (1, 0))),
        ("near_touch", ((-2, 0), (2, 0), (-1, Q(1, 1 << 52)), (1, Q(1, 1 << 52)))),
        ("touch", ((-2, 0), (2, 0), (-1, 0), (1, 0))),
        ("crossing", ((-2, 0), (2, 0), (0, -1), (0, 1))),
    ):
        for mask, value in masses(points).items():
            data["mass." + label + "." + str(mask)] = value

    angular = masses(triangle)
    assert set(angular) == {2, 4, 6}
    assert [angular[k].quantize(D("1e-134")) for k in (6, 2, 4)] == [1, 2, 3]
    assert "mass.square.10" not in data
    assert "mass.touch.12" not in data and "mass.crossing.12" not in data
    assert 0 < data["mass.near_touch.12"] < D("1e-30")
    assert "mass.colocated.2" not in data  # this would split identical positions
    # Rationalized sqrt(1 + h^2) - 1 avoids losing the near-flat mass.
    height2 = dec(t) ** 2
    expected = height2 / ((1 + height2).sqrt() + 1)
    assert abs(data["mass.narrow.4"] / expected - 1) < D("1e-140")
    assert float(data["mass.narrow.4"]) == 0 and data["mass.narrow.4"] > 0
    assert D.from_float(float.fromhex("0x1.fffffffffffffp1023")) < data["mass.twice_max.2"]

    ab, ac = {2: 2, 4: 1, 6: 2}, {2: 1, 4: 2, 6: 2}
    for label, rows, counts in (
        ("triangle_mixed", (ab, ac), (1, 1)),
        ("triangle_equal", (ab, ab), (1, 1)),
        ("triangle_huge", (ab, ac), (1, 1 << 127)),
        ("triangle_weighted", (ab, ac), (3, 7)),
    ):
        spectral, integral, kl, entropy, per_copy_entropy, probability = rank_profile(angular, rows, counts)
        assert abs(integral - spectral - kl) < D("1e-140")
        if label == "triangle_equal":
            assert abs(kl) < D("1e-140")
            spectral, integral, kl = D(9), D(9), D(0)
        else:
            assert integral > spectral
        for key, value in zip(("spectral", "integral", "gap", "entropy", "per_copy_entropy", "prob_first"),
                              (spectral, integral, kl, entropy, per_copy_entropy, probability), strict=True):
            data["profile." + label + "." + key] = value
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare generated controls with TSV")
    args = parser.parse_args()
    with localcontext() as ctx:
        ctx.prec = 150
        out = "".join(
            f"{key}\t{value:.68e}\n" if value else f"{key}\t0\n"
            for key, value in sorted(controls().items())
        )
    if args.check:
        path = Path(__file__).resolve().parents[1] / "tests" / "alpha2_verification" / "decimal.tsv"
        assert path.read_text(encoding="utf-8") == out, "committed reference data changed"
        print(f"verified {len(out.splitlines())} independent 150-digit fixtures")
    else:
        print(out, end="")


if __name__ == "__main__":
    main()
