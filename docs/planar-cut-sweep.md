# Exact planar cut support and numerical masses

The production sweep uses the Crofton cut mass identity from [#64][derivation].
The prescribed-cut classifier and scaled support-arc arithmetic derive from
[#71][prototype]. The geometry uses finite planar sites and no tensor values.
Site order is never changed in the returned masks. A cut containing site zero is
represented by its complement, and masks are sorted lexicographically
(`false < true`) regardless of hash iteration order.

## Exact support and event completeness

For a point `p` and unit direction `u(theta)=(cos(theta),sin(theta))`,
let `p.u(theta)` be its projection. For a prescribed cut whose
low-projection side is `A` and high side is `B`, the interval of separating
line offsets has length
`max(0, min(B.u(theta)) - max(A.u(theta)))`. The two sides have disjoint
convex hulls iff this length is strictly positive in some direction,
equivalently on a nonempty open angular interval. All strict cuts thus
occur as proper prefixes in at least one open angular cell. Conversely,
every proper prefix in an open cell strictly separates because the
distinct coordinate groups have distinct projections. Coincident sites
belong to one group and cannot be split by a strict cut.

Sweep the open half-turn `0 < theta < pi`. Immediately to the right of
zero the projection order is lexicographic `(x,y)`: if the x values are
equal, the positive first-order change in `sin(theta)` is decisive.
Just to the left of pi it is lexicographic `(-x,y)`. Pairs with equal x
have no interior event; their orientation tie is on the half-turn boundary.
The directions 0 and pi themselves have zero angular weight. A strictly
separable cut at either boundary survives a perturbation into the
half-turn, possibly after complementing its two sides, and its canonical
mask is therefore not lost.

For a pair of different x values, write the point difference in its
positive-x orientation. Its counterclockwise perpendicular is the unique
tie normal on the open upper semicircle. The sign of the cross product of
two such normals gives their exact angle order (and identifies simultaneous
directions). Each determinant is evaluated using expanded products of the
**stored** binary64 components as dyadics, without forming a rounded point
difference or angle. This also handles opposite finite extreme coordinates
and subnormal values.

At one event direction, there can be multiple different tied projection
values. Each equal-value class occupies a contiguous block in the order
just before the event; its interior changes by reversal. Among all pairs
in the event, those adjacent in the pre-event order are exactly the edges
of these contiguous blocks. Reverse all blocks before observing the new
order. Prefixes within the blocks can change, while all flank and outside
prefixes have the same site sets. This processes the two neighboring
**open** cells without emitting intermediate, wall-only masks. An
unchanged prefix can still have a different pair of gap endpoints at a
block flank, so the shared flank of two adjacent changed blocks is handled
once, after both reversals.

## Mass estimates

For each active prefix, the adjacent endpoint pair `p,q` has projected
gap `(q-p).u(theta)` on its open run. The cut mass is half the integral
of its gap on the whole half-turn; we close a run only when its adjacent
pair or its cut changes. For an arc of width `w<pi` and nonnegative
endpoint gaps `a,b`, the contribution is
`(a+b) tan(w/2) / 2`. Cross and dot products of the endpoint normals
provide the sign and scaled magnitude for the half-angle tangent. We
never subtract rounded angles or rounded perimeters in this sweep.
With a run covering the whole half-turn, the two x values agree and
`(q-p).u(theta)=dy sin(theta)`, giving mass `dy` directly. Across all
cut masks, summing projected gaps telescopes to the span width at each
direction; their total mass is the convex hull's semiperimeter.

The estimate is not an interval or a correctly rounded promise. A
strict cut with a mass too small to represent strictly positively, or
an unavailable/out-of-range estimate, is **retained** with
`Strict, None`. Only the separate prescribed-cut classifier gives
`ZeroBoundary` or `ZeroInterior` for exactly zero-mass cuts. A caller
must not silently replace unavailability with zero or use the estimate to
certify proportionality.

## Work and storage limits

For `n` original sites, `g` distinct coordinates and
`p=g(g-1)/2`, the pair budget checks `p` before allocating events; it
conservatively charges vertical pairs even though they have no interior
event and are not materialized. Exact angle sorting takes `O(p log(p+1))`
predicate operations. The sum of tied-block lengths and their affected
flanks is `O(p)`: a changed block of size `m>=2` contributes
`choose(m,2)` charged pairs and touches at most `m+1` gaps. In particular,
the algorithm does not rescan all prefixes or recompute all hulls in
each open cell.

The number `r` of candidate masks formed is at most `g-1+p`.
For `k` unique output masks, reading the input and building, interning
and sorting the full masks gives expected total time
`O(n log n + p log(p+1) + nr + nk log(k+1))`. The expectation is for
hash interning; returned order is deterministic. The dense output
representation costs `O(nk)`, which can dominate for larger generic
placements even with a quadratic event arrangement.

`max_mask_entries` separately caps `nk` Boolean entries retained in
distinct masks. The sweep additionally uses `O(n+p)` working storage
for the input order, event list, and one temporary mask; row records
and allocator/hash-table overhead are not measured by the mask-entry
limit. Neither budget is an RSS or elapsed-time limit. An error
returns no partial list.

## Validation and benchmark

The integration tests exhaustively check 192 seeded integer fixtures
(up to eight sites). An independent Carathéodory oracle proves the
origin is in the convex hull of pair differences iff it finds an
origin point, opposite pair, or enclosing triangle; it does not sort
angles or construct the production hull. This checks exact membership,
including duplicates, collinearity and simultaneous ties. Direct
difference-hull masses cross-check the sweep masses; their sum also
matches independent semiperimeter evaluation. Analytic cases include
a nearly antipodal interval with a divergent unscaled tangent, a
determinant-one thin wedge, and positive masses with both binary64
underflow and overflow.

```sh
cargo +1.85.0 test --locked --offline --test planar_cuts
cargo +stable run --release --locked --offline --example planar_cut_sweep_bench
```

The benchmark uses fixed generated clouds, square grids and a collinear
control. It verifies exact mask-set parity and relative mass agreement
with exhaustive enumeration on small inputs, timing five counterbalanced
trials when both paths run. The larger cases report absolute sweep
measurements rather than extrapolating an exhaustive speedup. See the
linked PR's benchmark checkpoint for machine-specific measurements.

[derivation]: https://github.com/uberfap/tensor-geometry/pull/64
[prototype]: https://github.com/uberfap/tensor-geometry/pull/71
