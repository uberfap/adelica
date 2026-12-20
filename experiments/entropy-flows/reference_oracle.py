"""Generate the test fixture independently at 100 decimal digits.

The direct potentials here intentionally use unshifted exponentials and
compute the policy loss by subtracting the two high-precision heights.
"""
from decimal import Decimal as D, localcontext


def block(h, t, counts):
    masses = [D(m)*(D(2).ln()*x/t).exp() for m, x in zip(counts, h)]
    z = sum(masses)
    return t*z.ln()/D(2).ln(), [x/z for x in masses]


def entropy(q, counts):
    return -sum(x*(x/D(m)).ln()/D(2).ln() for x, m in zip(q, counts))


def value(h, t3, t5):
    u, p3 = block([h[0], h[1], h[0], h[2]], t3, [2,3,5,9])
    z = 4*u + 2*h[1]
    result, p5 = block([u, z, h[2]], t5, [3,1,7])
    return result, p3, p5


with localcontext() as ctx:
    ctx.prec = 100
    h0 = [D("0.125"), D("1.3"), D("2.7")]
    h1 = [D("0.8"), D("2.1"), D("1.2")]
    t30, t50 = D("0.7"), D("1.25")
    t31, t51 = D("1.1"), D("1.9")
    ref, p3, p5 = value(h0, t30, t50)
    target, _, _ = value(h1, t31, t51)
    free3 = sum(p*x for p, x in zip(p3, [h1[0],h1[1],h1[0],h1[2]]))
    free3 += t31*entropy(p3, [2,3,5,9])
    free4 = 4*free3 + 2*h1[1]
    frozen = sum(p*x for p, x in zip(p5,[free3,free4,h1[2]]))
    frozen += t51*entropy(p5, [3,1,7])
    reach3 = p5[0]+4*p5[1]
    for name, x in [
        ("reference",ref), ("target",target), ("frozen",frozen), ("regret",target-frozen),
        ("reach3",reach3), ("leaf0",reach3*(p3[0]+p3[2])),
        ("scale3",reach3*entropy(p3,[2,3,5,9])), ("scale5",entropy(p5,[3,1,7])),
    ]:
        print(f"{name}: {x}")

    tiny = D(2)**-30
    value_at_tiny, _ = block([D(0), tiny], D(1), [1,1])
    print(f"tiny_regret: {value_at_tiny - (1+tiny/2)}")
