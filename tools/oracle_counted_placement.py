"""Independent integer oracle for the fractional counted-sum test.

For F = log2(1 + 2**(1/1000)), compare 1 + alpha**(D/1000)
with alpha**(D*endpoint), where alpha is the positive root of z**D - 2.
Monotonicity and a decimal rational bracket for alpha certify each test.
No approximate logarithms or exponential series are used.
"""
from fractions import Fraction
from math import lcm


def ratio_root_bracket(degree, scale):
    lo, hi = scale, 2 * scale
    target = 2 * scale**degree
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if mid**degree <= target:
            lo = mid
        else:
            hi = mid
    return lo, hi


def compares(endpoint, upper):
    degree = lcm(1000, endpoint.denominator)
    a, b = degree // 1000, int(degree * endpoint)
    assert 0 < a < b
    scale = 10**11
    lo, hi = ratio_root_bracket(degree, scale)
    # Divide by alpha**b: both summands are decreasing in alpha.
    p = lo if upper else hi
    scaled = scale**b + p**a * scale ** (b - a)
    return scaled < p**b if upper else scaled > p**b


if __name__ == "__main__":
    assert compares(Fraction(10005, 10000), upper=False)
    assert compares(Fraction(10006, 10000), upper=True)
    print("Both exact integer comparisons passed")
