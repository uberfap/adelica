#!/usr/bin/env python3
"""Independent Decimal reference for the 3–4–5 placed block-sum controls.

The physical singleton cuts of the two AB/AC wire blocks give rank
profiles (2,2,1) and (2,1,2). Their angular masses are exactly (1,2,3);
pair-length reconstruction gives AB=3, AC=4 and BC=5. This script uses no
adelica code and forms the unshifted high-precision sums directly.
"""

from decimal import Decimal as D, localcontext


MASS = (D(1), D(2), D(3))
RANKS = ((D(2), D(2), D(1)), (D(2), D(1), D(2)))


def log2(x: D) -> D:
    return x.ln() / D(2).ln()


def fixture(count: int, equal=False):
    ranks = RANKS if not equal else (RANKS[0], RANKS[0])
    counts = (D(1), D(count))
    scale = sum(MASS)
    child_cost = tuple(sum(w * log2(r) for w, r in zip(MASS, profile, strict=True))
                       for profile in ranks)
    z = tuple(m * D(2) ** (h / scale) for m, h in zip(counts, child_cost, strict=True))
    global_probability = tuple(x / sum(z) for x in z)
    spectral = scale * log2(sum(z))
    cut_ranks = tuple(sum(m * r for m, r in zip(counts, rr, strict=True))
                      for rr in zip(*ranks, strict=True))
    integrated = sum(w * log2(r) for w, r in zip(MASS, cut_ranks, strict=True))
    reversed_kl = D(0)
    for i, cut_rank in enumerate(cut_ranks):
        local = tuple(m * profile[i] / cut_rank for m, profile in zip(counts, ranks, strict=True))
        reversed_kl += MASS[i] * sum(
            p * log2(p / q) for p, q in zip(global_probability, local, strict=True)
        )
    return spectral, integrated, reversed_kl, cut_ranks


def main():
    with localcontext() as ctx:
        ctx.prec = 150
        spectral, integrated, reverse_kl, ranks = fixture(1)
        assert ranks == (4, 3, 3)
        assert integrated > spectral
        assert abs(integrated - spectral - reverse_kl) < D('1e-140')
        equal, actual, reverse_kl, ranks = fixture(1, equal=True)
        assert ranks == (4, 4, 2)
        assert abs(equal - D(9)) < D('1e-140')
        assert abs(actual - equal) < D('1e-140')
        assert abs(reverse_kl) < D('1e-140')
        print(f"mixed spectral:   {spectral:.45f}")
        print(f"mixed integral:   {integrated:.45f}")
        previous = D(1)
        for k in (0, 24, 64, 127):
            spectral, integrated, reverse_kl, _ = fixture(1 << k)
            gap = integrated - spectral
            assert 0 < gap < previous
            assert abs(gap - reverse_kl) < D('1e-140')
            previous = gap
            print(f"mixed gap with 1:{1 << k} copies: {gap:.24e}")


if __name__ == "__main__":
    main()
