"""Independent rational constants and Decimal examples for certified planar gaps."""
from decimal import Decimal as D, localcontext
from fractions import Fraction
import argparse
import re
import struct
import subprocess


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


def controls() -> dict[str, D]:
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
        m = D((1 << 128) - 1)
        unbalanced_integral = l2(2 * m + 2) + 2 * l2(2 * m + 1) + 3 * l2(m + 2)
        unbalanced_spectral = six * l2(m * two ** (three / six) + two ** (D(4) / six))
        unbalanced_gap = unbalanced_integral - unbalanced_spectral
        assert D("5e-39") < unbalanced_gap < D("6e-39")
        return {
            "triangle-integrated": integrated,
            "triangle-spectral": spectral,
            "triangle-gap": gap,
            "positive-thin-mass": thin_mass,
            "underflowed-triangle-gap": uniformly_tiny,
            "unbalanced-gap": unbalanced_gap,
        }


def compare_native(references: dict[str, D]) -> None:
    p = subprocess.run(
        [
            "cargo", "+1.85.0", "test", "--locked", "--offline",
            "--test", "certified_planar_gaps", "--", "--nocapture", "--test-threads=1",
        ],
        capture_output=True,
        text=True,
    )
    print(p.stderr, end="")
    print(p.stdout, end="")
    p.check_returncode()
    probes = re.findall(r"certified-probe (\S+) ([a-f0-9]{16}) ([a-f0-9]{16})", p.stdout)
    assert len(probes) == len(references) == len({name for name, _, _ in probes})
    for name, lower, upper in probes:
        # Converting the endpoint bits through binary64 is exact.
        lo, hi = (D.from_float(struct.unpack(">d", bytes.fromhex(bits))[0]) for bits in (lower, upper))
        expected = references[name]
        assert lo <= expected <= hi, (name, lo, expected, hi)
    print(f"Independently checked {len(probes)} high-precision Decimal values against native endpoint bits.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-rust", action="store_true", help="compare against native Rust 1.85 endpoint bits")
    args = parser.parse_args()
    ln2_constants()
    values = controls()
    for name, value in values.items():
        print(f"{name}={value:.64g}")
    if args.check_rust:
        compare_native(values)
