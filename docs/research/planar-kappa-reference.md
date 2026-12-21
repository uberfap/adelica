# A bounded planar κ reference

The reference accepts distinct i32 points and uses line measure dθ dt / 2
for normals θ in [0, π). Results describe the fixed placement only. This
backend scans separated pairs directly. It does not derive distances from an
MST, compute an optimizing placement, or use floating-point predicates.

## Exact combinatorics

For each pair, the projection tie ray is its perpendicular direction modulo
π. Normalize all rays to the upper half-open semicircle; sort by the sign of
the determinant and combine equal rays. Insert the opposite seam only after
deduplication. The sum of adjacent rays is an interior direction unless they
are antipodes; in that case use the upward vertical direction. Sort projections
with integer dot products at that direction. Prefix gaps describe all cuts in
the open cell; events themselves have zero angular measure.

Canonical masks orient each cut with input site zero on the set side. Each new
cut stores the minimum squared distance across the cut and the lexicographically
first witnessing pair. Later cells reuse that minimum.

## Outward enclosures

All reported endpoints are counts in units of 1/2³¹. For a squared norm D,
compute the integer square root of D·2⁶². Increase by one for the upper
endpoint when the radicand is not a square. Enclose each unit-normal component
by signed outward division. At the two cell endpoints, the antiderivative of
the unit normal is (sin θ, −cos θ). Subtract endpoint intervals, take their
dot product with the adjacent-point difference, and divide by two outward
for the Crofton mass. Since the true gap is nonnegative, the lower endpoint
can be clipped at zero. Sum equal-cut masses, then divide by the positive
distance interval. The result is a rational enclosure, not a rational value
claim for κ.

For i32 input differences, D is less than 2⁶⁵; scaling D by 2⁶² fits in
u128. Signed comparisons, dot products and interval arithmetic stay within
i128. The hard 32-site cap bounds event, mask and accumulator sizes. Work
and cell limits can be stricter than that cap and return no partial results.

## Verification

The integration tests include exact hand check values, lexicographic ties,
rotation/reflection/translation/scale invariance, the antipodal seam,
extreme coordinates and distinct resource failures. A numerical midpoint
quadrature independently sorts projections and scans all pairs without
building any event cells. It is a smoke oracle, not the proof of enclosure.
