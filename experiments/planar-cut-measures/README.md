# Planar cut-measure experiment

This unpublished crate is an isolated implementation of the cut mass and
two-child quantitative interval in [#64][derivation]. It does not depend on
an expression arena or expose a production evaluator. It uses adelica's
finite planar points and supports ordered sites, including distinct IDs at
identical coordinates.

```sh
cargo +1.85.0 test --locked --offline --manifest-path experiments/planar-cut-measures/Cargo.toml
cargo +1.85.0 run --locked --offline --manifest-path experiments/planar-cut-measures/Cargo.toml --example triangle
```

## Positive support versus numeric mass

For the side hulls P and Q, form the convex hull of all differences
p−q of their vertices. A cut has positive mass exactly when the origin
is outside that difference hull. The exact geometric predicate
distinguishes an origin on its boundary or in its interior; both cases have
zero mass. An origin in a lower-dimensional difference hull is a boundary
point for this purpose. Membership is exact for the stored binary64
coordinates, not for unrounded physical positions represented by them.

The implementation does not round a difference before its orientation
test. It sorts and compares expansions of products of the original
binary64 dyadics in a fixed-width accumulator. It stops widening the
accumulator only when the remaining terms cannot change the sign. The
difference hull can therefore classify cuts correctly even when a coordinate
difference itself would overflow binary64.

The support function identity in #64 gives the same positive mass as
half the integral of the negative support function on its visible arc.
Each consecutive outward-normal cone contributes a nonnegative integral,
clipped by the tangent directions at the visible endpoints. On an arc
of width `w < π` with endpoint depths `a` and `b`, the integral of
the linear support is `(a+b) × tan(w/2)`. The integral of the unit normal
vector is its endpoint sum times `tan(w/2)`. Both the sign and scale of
a narrow angle come from the normal vectors' cross product, not from
subtracting rounded angles. Scaled exponent arithmetic keeps intermediate
lengths, products and ratios away from binary64 over/underflow. A disjoint
point or collinear segment along a line through the origin uses its
nearest-endpoint norm. This evaluates the mass without subtracting two
potentially almost equal semiperimeters. It remains a floating-point
estimate, not a certified interval or a correctly rounded promise.

A separated cut can have no usable binary64 mass estimate (`None`),
including when its positive mass would round to zero. It still belongs
to the exact positive cut support. Do not silently drop it when evaluating
a numeric distribution or checking exact rank ratios. A zero-mass cut
reports `Some(0.0)` as well as an exact zero-mass status; that status, not
the numeric field, determines whether a cut has zero mass.

## Budgets and diagnostics

`cut_measure` budgets the number of hull-vertex differences for one cut.
`realizable_cuts` is the exhaustive small-input reference: require an
explicit total candidate budget for `2^(n−1)−1` nontrivial cuts (zero
for fewer than two sites), fix site zero on the false side, and also
budget cumulative difference points. It filters on exact support and
returns no partial list on budget failure. These budgets do not count
comparisons or certify wall time. This is not an efficient arrangement
enumerator and should not be used past its caller's budget.

`two_child_gap_estimates` evaluates the local (not inherited) Jensen
gap interval from #64 for positive numeric masses and weighted log odds.
It budgets the unordered cut pairs used for the nonnegative variance
sum. A missing estimate or zero in rounded log variance is not an exact
inequality, proportionality or equality certificate. Exact rank-ratio
checks must use integer cross-products for all positive cuts. An arena
adapter must keep the original ordered site IDs and pass the exact cut
separation result separately from available mass estimates.

The #66 triangle fixture illustrates the boundary: the independent binary
AB/AC wires have exact sum ranks 4,3,3 on cut masses 1,2,3. Their integer
cross-products witness nonproportionality; identical AB wires have exact
proportional profiles. The numeric bound estimates are checked against
the closed form on this fixture, not used to decide those statements.

[derivation]: https://github.com/uberfap/adelica/blob/d8b5952830901663a5998d56c08f59f3f2052c36/docs/research/quantitative-cut-gaps.md
