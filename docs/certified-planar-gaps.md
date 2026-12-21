# Certified cut gaps on at most three sites

This deliberately narrow certificate is for a checked tensor-geometry expression
on at most three labeled sites, with a root full-block sum of exactly two
counted terms and no further block sums below it. The children may use
units, shared-index diagonals, lifts, independent products and powers.
The scope does not include arbitrary tensors, nested block sums, or a
geometric certificate for four or more coordinate groups. It does not
reinterpret the existing estimated gap diagnostic as a certificate.

## Exact support and mass enclosures

The planar predicate classifies support on the stored binary64 coordinates,
without a numeric tolerance. At two sites, the only separating cut has
mass equal to the exact distance. At three sites, write a prescribed cut
as singleton `A` versus `B,C`. The hull of cross-side differences is a
segment with endpoints `A-B,A-C`. Adjoin the origin: the resulting triangle
or degenerate triangle has semiperimeter
`(d(A,B)+d(A,C)+d(B,C))/2`, while the segment has semiperimeter
`d(B,C)`. By the Crofton identity [#64][derivation], the mass is
`(d(A,B)+d(A,C)-d(B,C))/2`. This formula extends to repeated coordinates
and collinear points, but the exact predicate, not this subtraction,
decides whether the cut has support.

Every edge distance is enclosed using the original point coordinates.
Half each term before adding. If these enclosures are `[l,u]` and
`[v,w]` for the two nonnegative operands of the final difference, use
directed arithmetic to enclose `[max(0,l-w),max(0,u-v)]`. The true
difference is nonnegative by the triangle inequality. If the exact cut
is strict, a lower endpoint of zero conveys no exact obstruction: the
mass may even be smaller than the smallest positive binary64 number.
No existing estimated mass, rounded point difference, or rounded
semiperimeter is used as an endpoint.

The sum of cut masses `S` equals the semiperimeter of the placement:
in almost every direction the positive ordered projection gaps telescope
to the width, whose half integral is the semiperimeter. On two or three
sites we enclose it directly from the same original distances, avoiding
a poorly resolved denominator from summing thin-gap intervals. Only a
strictly positive lower endpoint can be used as a divisor.

## Integrated rank and the two-term Jensen gap

For cut `c` let `m_c` be its positive mass; `a_c,b_c` are the unweighted
child ranks multiplied by their respective positive copy counts. The
root rank is exactly `a_c+b_c` because both local block sides are
disjoint. The cut integral is
`I = sum_c m_c log2(a_c+b_c)`.

For a child without a block sum, its spectral cost equals its integrated
log rank. This holds for a single shared index because the masses of
cuts crossing its support total the semiperimeter of that support:
in each direction the projection gaps between the support's extrema
form its projection span. Units are zero, lifts preserve the cut rank,
and independent products and powers add and scale both quantities.
Induction over the checked expression proves the child identity.

For `S>0`, put `x_c=log2(a_c/b_c)`,
`w_c=m_c/S`, and `f(x)=log2(1+2^x)`. The root counted sum formula,
subtracting the common second-child term, gives the **global** gap
`D = I - spectral_cost = S * (sum_c w_c f(x_c)-f(sum_c w_c x_c))`.
This identity concerns the supported root only; no inherited gaps have
been omitted. A single-site zero-width case has no positive cuts and
both costs are zero.

The function has `f''(x)=ln(2) p(x)(1-p(x))`, where
`p(x)=2^x/(1+2^x)`. On the interval spanned by the observed odds,
the minimum of `p(1-p)` occurs at one endpoint (it increases up to
zero log odds and then decreases). Thus it equals
`min_c a_c b_c/(a_c+b_c)^2`. The universal upper bound is `1/4`. If interval comparisons verify
all weighted odds are at least one, or all are at most one, the
curvature is monotone across their hull: its maximum is then the
largest observed curvature rather than the universal bound.
Taylor's theorem around the weighted mean and cancellation of the
linear term enclose `D` by these lower and upper curvature coefficients
times `ln(2)/2` and
`V = sum_{i<j} (m_i/S) m_j (x_i-x_j)^2`.
Indeed the unordered pair sum equals `S` times the weighted variance.
Every summand is nonnegative. Evaluating a normalized weight first
avoids forming `m_i m_j` before division. Copy factors cancel exactly
in `x_i-x_j`, but are included in curvature. Curvature can be enclosed
by multiplying `a_c/(a_c+b_c)` by `b_c/(a_c+b_c)` without
subtracting a probability close to one. If this lower bound is not
numerically available, zero is still a valid lower curvature bound.

An absolute contrast can be enclosed using its two clamped
differences in opposite directions and adding. The fixed bounds
`0x3fe62e42fefa39ef` and `0x3fe62e42fefa39f0` for `ln(2)` are
verified by summing the first 24 terms of
`2 atanh(1/3)=2 sum_{k>=0} 3^(-2k-1)/(2k+1)` using rational arithmetic
and adding a positive geometric tail bound. This is not a library log
or exponential assumption.

Equality and a mismatch between cut profiles are decided independently
using exact integer cross-products; fixed positive copy counts cancel
there as well. If the ratios are proportional the mathematical gap is
exactly zero, even when some numeric quantities are unavailable. A
nonproportional witness means mathematical strictness even if the
reported numeric lower endpoint is zero or an enclosure is unavailable.
The spectral-cost enclosure can be obtained from `I-D`, clamped to
nonnegative, because the spectral cost itself is nonnegative.

## Principal control

On `A=(0,0), B=(3,0), C=(0,4)`, the singleton masses `A,B,C` are
`1,2,3`. Binary AB and AC diagonal wires yield counted rank pairs
`(2,2),(2,1),(1,2)`. Then `I = 2+5 log2(3)`, `V=29/6`, and the
curvature bracket is
`[29 ln(2)/54,29 ln(2)/48]`, with a positive lower bound. Independently,
the spectral value is `6 log2(2^(3/6)+2^(4/6))`. The identical AB/AB
control has exact proportionality and zero gap.

## Reproduction

```sh
cargo +1.85.0 test --locked --offline --test certified_planar_gaps
python tools/certified_planar_gap_oracle.py --check-rust
```

The Python checker proves the fixed `ln(2)` constants by rational
arithmetic and independently checks the emitted binary64 endpoints
against 760-digit Decimal controls, including a subnormal gap and a
huge counted imbalance. These numerical cases supplement, rather than
replace, the endpoint arguments above.

[derivation]: https://github.com/uberfap/tensor-geometry/pull/64
