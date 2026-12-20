# Why the bounds hold

Refs #75 and the original experiment, PR #78. This opt-in module encloses
the documented quantities under the stored-coordinate convention. It is not
an arbitrary-tensor evaluator or a formally verified theorem. The mathematical
interval argument is separate from tests of the implementation. The supported costs use the normalized compatible
planar spectral laws in [Arithmetic tensor geometry][ATG] and the same
nonzero, fixed-placement DAG grammar as the published expression API.

[ATG]: https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf

## Dyadic inputs and endpoints

A finite binary64 coordinate has absolute value m 2^(s-1074), with
m < 2^53 and 0 <= s <= 2045. Decode its bits, including subnormals;
there is no intermediate binary64 subtraction or multiplication in the
enclosure arithmetic. Order exact nonnegative targets against candidate
binary64 values, whose bit patterns are increasing. Bisection finds the
greatest finite representable number no larger than the target. An exact tie
gives equal endpoints; otherwise its immediate successor gives the upper
endpoint. If the target exceeds the largest finite value, no finite pair
exists. Endpoint zero is canonical +0.

For distance, expand both squared coordinate differences as signed exact
products, accumulate positive and negative integer terms separately in
units of 2^-2148, and subtract. The geometric distance is compared by
squaring nonnegative candidates in the same integer unit, so no square
root or other libm accuracy assumption is used. Each coordinate in minimum
subnormal units has magnitude less than 2^2098, so a coordinate difference
has magnitude less than 2^2099 and the sum of its two squares is less than
2^4199. Each positive or negative subtotal is also less than 2^4199:
there are four square terms and two doubled cross terms, each bounded
by its term count times 2^4196. A 66-limb, 4,224-bit integer is sufficient.
Addition and clamped subtraction use minimum-subnormal units, multiplication
uses squared units, and multiplication by a positive integer adds two exact
64-bit-chunk products. To compare a positive quotient with a candidate,
multiply the candidate by the denominator in squared units and compare
against the shifted numerator; no rounded division is needed. None of these operations comes closer to the capacity bound.
In a list indexed by at most 64-bit usize, endpoint sums of finite floats
have bit length at most 2162; counted sums with 128-bit counts, 60-bit fixed-point mantissas and 256 extra
binary places have bit length at most 508. All are well within the bound.

For half-perimeter, reuse the production convex hull and its exact orientation
predicate for finite coordinates. The ordinary geometry operations are not
used for distances. Sum the tight outward edge endpoints exactly, then round
once after halving. On a segment use its single endpoint distance; for one
distinct site use zero. An edge longer than f64::MAX is sufficient to prove
the half-perimeter overflows, because the complementary polygon path has
length at least that edge. The converse is not required: the exact sum of
lower endpoints can itself prove overflow. A polygon whose upper endpoint
sum alone overflows produces UnresolvedUpperBound, not an overflow proof.

## Positive integer logarithms

Write n = 2^k s, where k is one less than the bit length and 1 <= s < 2.
Trim the mantissa to adjacent Q60 rational grid points, exactly, using the
leading bits and a discarded-bit check. A power of two returns its exact
integer log. Otherwise let r = (s-1)/(s+1). Monotone endpoint evaluation
encloses r in Q60. The exact value satisfies 0 <= r <= 1/3, and

```text
ln s = 2 * sum_{j=0}^infinity r^(2j+1)/(2j+1).
```

The first 20 terms use nonnegative directed Q60 integer multiply and
division. The omitted positive tail is at most
2*(1/3)^41 / (41*(1-1/9)) < 3^-40 < 2^-60,
so add one Q60 unit to the upper bound. The same proof gives a nonzero
lower bound and upper bound for ln 2. Divide opposing endpoints to enclose
ln s / ln 2, add k exactly and convert the Q60 endpoints outwards.
Each mantissa-scale Q60 factor is at most 2^61; all intermediate products
fit u128. The exponent is separately added in Q60 after division. A
subtracted integer binary scaling exponent is likewise removed before
converting to binary64. The same integer recurrence evaluates a stored dyadic endpoint at or above
one by accounting for the 1074-bit binary scaling before converting the
Q60 interval. No elementary operation calls platform ln/log2.

## Expression algebra and full-block sums

For units, shared diagonals, trivial lifts, grouped products and positive
powers, the real identities are 0, a*log2(d), preservation of child cost,
addition and multiplication by the positive count, respectively. Their
nonnegative interval extensions are monotone. Products accumulate all
child endpoints exactly before outward rounding; powers multiply each
endpoint by the exact u128 integer. Reachability, exact-placement checking,
and site identity come from the production plan. A zero scale or a single
unchanged term has the usual exact interpretation.

For child costs h_i, counts c_i, and positive placement half-perimeter a,
the real cost is H = a log2(sum_i c_i 2^(h_i/a)), not entrywise addition.
Let C = sum_i c_i. Then

```text
H >= min_i(h_i) + a log2 C
H >= h_i + a log2(c_i), for each i
H <= max_i(h_i) + a log2 C.
```

The implementation also tightens these bounds using a 2^-16 exponent grid.
For the upper bound let U=max_i u_i, where u_i is a child upper endpoint,
and let A be the upper endpoint of a. For each child take the largest grid
offset t_i from zero through 256 for which u_i + t_i A <= U, using an
exact dyadic comparison. Then (h_i-U)/a <= -t_i. The mass
M_up = sum_i c_i 2^(-t_i) is at least one (some child attains U) and

```text
H <= U + a log2 M_up <= U + A log2 M_up.
```

For the lower bound let L=max_i l_i and B be the lower endpoint of a.
Use the least grid offset t_i from zero through 256 with l_i+t_i B >= L,
or omit the term if no such offset exists. Retained terms obey
(h_i-L)/a >= -t_i, including the case B=0 (only terms at the anchor are
retained). The mass M_low is at least one and

```text
H >= L + a log2 M_low >= L + B log2 M_low.
```

For an offset t=k+f, with integer k and 0 <= f < 1, factor the weight as
2^-k exp(-f ln 2). The integer shift is exact. Enclose u=f ln 2 in Q60
using the logarithm procedure above. Since 0 <= u < 1, the alternating
power series for exp(-u) has decreasing term magnitudes. The sum through
degree 21 is a lower bound and the sum through degree 20 is an upper bound. Each positive
term is enclosed by directed Q60 multiplication and integer division;
subtract its upper endpoint for a lower partial sum, and subtract its
lower endpoint for an upper partial sum. Intersect the answer with
the interval from one-half through one, which bounds the exact weight for this fractional range. The
zero fraction is exact. This computes only the range-reduced negative
exponents needed here, not a general-purpose exponential.

The exact accumulation of the resulting chosen dyadic endpoints, times
counts, uses a common 2^-(256+60) unit. Take the proven integer logarithm
and subtract the binary scale exponent in fixed point. Each anchor has
a zero-offset term of count at least one, so even the Q60 lower mass is
at least one. Use the greatest of the valid lower bounds and the refined
upper bound. Every bound uses the full block placement even where a child's
factors are trivial. If all children have the same exact height, both
shifted masses equal C before log rounding.

With exact heights and scale, the two anchors and two scales coincide.
The two grid weights for retained terms differ by at most 2^(2^-16)
before Q60 weight rounding. The total capped upper mass of omitted
terms is less than 2^64 * 2^128 * 2^-256 = 2^-64. Hence the grid-only
unrounded real gap is at most a log2(2^(2^-16) + 2^-64). The Q60 and
binary64 endpoint arithmetic conservatively widen this. With inexact
height or scale intervals the anchors differ, and the reported intervals
can be wider. In particular this is not a correctly rounded evaluator
of unrestricted log-sum-exp.

An overflowing lower bound proves the true cost is above f64::MAX.
An overflowing upper-only bound can occur even for a representable true
cost. These are different outcomes. Failed internal enclosures terminate
the query rather than implying anything about unrelated roots. The existing
approximate cost entry points are unchanged.

## Independent checks

The Python driver uses rational endpoint conditions for distance and the
elementary arithmetic, an independent rational Jarvis hull plus integer
square-root brackets for half-perimeter, and 145-digit directed Decimal
operations with a one-neighbor guard around independently documented
[correctly rounded Decimal ln/exp](https://docs.python.org/3/library/decimal.html#decimal.Decimal.ln)
for integer logs and weighted block costs. Exact ties recognized by the
reference are checked exactly. Rust controls additionally cover signed
zero, subnormals, mixed magnitudes, wide counts, plans, and distinct
overflow/unresolved outcomes. Test evidence is not substituted for the
proof above.

The work per distance is at most 65 fixed-capacity comparisons; for h
hull edges each distance is separately enclosed before exact summation.
The largest integer and iteration counts are fixed by the binary64 and
u128 formats. The arena still controls graph reachability and caller
limits; the enclosure work budget separately charges root requests, reachable
nodes, listed child edges, and sites of required placements, not time.
This module does not claim interval propagation narrow enough for every
application.
