"""100-digit oracle for the nested movement fixture in expression_sensitivity.rs.

This intentionally evaluates the frozen policy bottom-up and computes regret
by high-precision subtraction, not log-domain reverse reach or local KL.
"""
from decimal import Decimal as D, localcontext


def block(heights, copies, scale):
    masses = [D(m) * (LN2 * h / scale).exp() for h, m in zip(heights, copies)]
    total = sum(masses)
    return scale * total.ln() / LN2, [w / total for w in masses]


def entropy(copies, policy):
    return -sum(p * (p / m).ln() for p, m in zip(policy, copies)) / LN2


def geometry(y):
    return (3 + y + (9 + y * y).sqrt()) / 2


def optimum(a, b, scale):
    inner, p = block([a, b, a], INNER, scale)
    root, q = block([inner, 4 * inner + 2 * b, b], OUTER, scale)
    return root, inner, p, q


def frozen(heights, copies, scale, policy):
    return sum(h * w for h, w in zip(heights, policy)) + scale * entropy(copies, policy)


INNER, OUTER = [2, 3, 5], [3, 1, 7]
with localcontext() as ctx:
    ctx.prec = 100
    LN2 = D(2).ln()
    a, b0, b1 = D(3), D(4), D(8)
    s0, s1 = geometry(b0), geometry(b1)
    h0, _, p, q = optimum(a, b0, s0)
    h1, i1, _, _ = optimum(a, b1, s1)
    inner_frozen = frozen([a, b1, a], INNER, s1, p)
    root_frozen = frozen([inner_frozen, 4 * inner_frozen + 2 * b1, b1], OUTER, s1, q)
    root_local = h1 - frozen([i1, 4 * i1 + 2 * b1, b1], OUTER, s1, q)
    step = D("1e-30")
    scale_slope = (optimum(a, b0, s0 + step)[0] - optimum(a, b0, s0 - step)[0]) / (2 * step)
    b_slope = (optimum(a, b0 + step, s0)[0] - optimum(a, b0 - step, s0)[0]) / (2 * step)
    a_slope = (optimum(a + step, b0, s0)[0] - optimum(a - step, b0, s0)[0]) / (2 * step)
    motion_slope = (optimum(a, b0 + step, geometry(b0 + step))[0]
                    - optimum(a, b0 - step, geometry(b0 - step))[0]) / (2 * step)
    for name, value in {
        "source": h0, "target": h1, "frozen": root_frozen, "regret": h1 - root_frozen,
        "inner_local": i1 - inner_frozen, "root_local": root_local,
        "scale_slope": scale_slope, "a_slope": a_slope, "b_slope": b_slope,
        "motion_slope": motion_slope, "inner_reach": q[0] + 4 * q[1],
    }.items():
        print(f"{name}: {value:.30f}")

    # For equal max counts, multiplying the grouped masses by the same
    # large factor changes the optimum and frozen heights equally.
    d = D(2) ** -48
    counts = [2**128 - 1] * 2
    _, source_tiny_policy = block([D("0.5")] * 2, counts, D(1))
    tiny_energies = [D("0.5") + d, D("0.5") - d]
    tiny_optimum, _ = block(tiny_energies, counts, D(1))
    tiny_frozen = frozen(tiny_energies, counts, D(1), source_tiny_policy)
    print(f"tiny_equal_max_count_regret: {tiny_optimum - tiny_frozen:.30E}")
