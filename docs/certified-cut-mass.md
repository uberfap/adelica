# Certify a prescribed planar cut

Run `cargo run --locked --example certified_cut_mass`. This checks the
straight-line cut between two four-site unit squares separated by distance
two. The real cut mass is √5 − 1. The output contains exact strict separation
and an outward binary64 interval around the mass.

Use `planar_cuts::certified_planar_cut_mass(sites, side, max_differences)`
for a partition you already have. The function does not enumerate cuts,
evaluate tensor ranks, or change the support of a cut when its numerical
mass is small. A strict cut may have a zero lower endpoint. Zero-boundary
and zero-interior cuts have the exact interval [0,0]. A geometry error
returns no classification; an enclosure error retains exact separation.
The budget counts the product of the two side-hull vertex counts; it
bounds the potentially quadratic difference-hull stage, not the initial
sorting of the caller's sites.

## Why the interval is outward

Let D be the convex hull of the pairwise differences of sites on the
two sides. The Crofton identity gives the cut mass as the semiperimeter
increase on adding the origin to D. The origin lies outside D exactly
when the cut is strict. For an exterior origin and a polygon D, the new
hull replaces the strictly visible chain with two segments from its
endpoints to the origin. Collinear segments along support lines do not
affect the increase. For a noncollinear segment D one copy of its length
is removed and the two triangle sides are added. A singleton and a
collinear exterior segment use the origin-to-nearest-endpoint distance.

Each difference-hull edge is an exact sum of at most four signed stored
binary64 values per coordinate. Expand both coordinate squares in integer
units of 2⁻²¹⁴⁸. A binary64 coordinate in units of 2⁻¹⁰⁷⁴ has magnitude
less than 2²⁰⁹⁸. Each signed subtotal of the two squared coordinates has
at most 32 products, so it fits below 2⁴²⁰¹. The existing 4,224-bit integer
is sufficient. Integer comparisons bracket each square root on a dyadic
grid that keeps up to 63 leading bits, with spacing at least 2⁻¹⁰⁷⁴ in
coordinate units. The lower and upper mantissas and shifts are exact.
These length endpoints can exceed f64::MAX; they are not converted
individually.

Sum edge endpoints exactly before subtracting opposite bounds for the
removed chain. Clamp both bounds at zero (the true increase is
nonnegative), apply the factor one half, then convert outwards. A lower
endpoint strictly above f64::MAX proves overflow. An upper endpoint above
that limit without the corresponding lower proof does not. This makes
the calculation safe across cancellation but not necessarily *tight
relative to* extremely small mass. Use the exact support status rather
than interpreting a rounded zero lower endpoint as a geometric
degeneracy.

Tests use an independent integer gift-wrap hull of all point differences,
recompute both entire perimeters on an integer square-root grid, and
compare with the visible-chain result on 300 deterministic partitions.
Exact and adversarial fixtures cover touching/overlap, duplicates,
collinearity, subnormal gaps, overflowing intermediate edges, numerical
limits and the caller's difference budget.
