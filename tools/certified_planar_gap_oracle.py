"""Independent rational constants and Decimal examples for certified planar gaps."""
from decimal import Decimal as D, localcontext
from fractions import Fraction
import struct


def ln2_constants() -> None:
    def binary64(bits: int) -> Fraction:
        value = struct.unpack(">d", bits.to_bytes(8, "big"))[0]
        return Fraction(value)

    n = 24
    lower = sum(Fraction(2, (2 * k + 1) * 3 ** (2 * k + 1)) for k in range(n))
    # Drop subsequent denominators after 2n+1; sum the remaining geometric series.
    tail_bound = Fraction(2, (2 * n + 1) * 3 ** (2 * n + 1)) * Fraction(9, 8)
    assert binary64(0x3FE62E42FEFA39EF) < lower
    assert lower + tail_bound < binary64(0x3FE62E42FEFA39F0)


def print_controls() -> None:
    with localcontext() as ctx:
        # Enough digits to resolve the triangle gap from a subnormal input.
        ctx.prec = 760
        one, two, three, six = map(D, (1, 2, 3, 6))
        ln2 = two.ln()
        l2 = lambda x: x.ln() / ln2
        integrated = two + 5 * l2(three)
        spectral = six * l2(two ** (three / six) + two ** (D(4) / six))
        gap = integrated - spectral
        low, high = D(29) * ln2 / 54, D(29) * ln2 / 48
        assert low < gap < high
        sub = two ** -1074
        thin_mass = ((one + sub * sub).sqrt() - one)
        assert 0 < thin_mass < sub / two
        uniformly_tiny = gap * sub
        assert 0 < uniformly_tiny < sub / two
        print(f"triangle integral={integrated:.64g}")
        print(f"triangle spectral={spectral:.64g}")
        print(f"triangle gap={gap:.64g}")
        print(f"thin positive mass={thin_mass:.40g}")
        print(f"underflowed triangle gap={uniformly_tiny:.40g}")


if __name__ == "__main__":
    ln2_constants()
    print_controls()
