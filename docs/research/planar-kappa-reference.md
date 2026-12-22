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

## MST-backed analyzer (development)

`planar_kappa_mst` is an opt-in implementation of the same quantity and
returns the same result type. It supports up to 64 distinct i32 sites.
For example:

```rust
use tensor_geometry::planar_kappa::{KAPPA_INTERVAL_DENOMINATOR, planar_kappa_mst};

let report = planar_kappa_mst(&[(0, 0), (3, 0), (0, 4)], Default::default()).unwrap();
let q = KAPPA_INTERVAL_DENOMINATOR;
assert!(4 * report.kappa.lower_units <= 7 * q);
assert!(7 * q <= 4 * report.kappa.upper_units);
```

The finite complete graph has the total edge order
`(squared_distance, min_index, max_index)`. Think of those ranks as distinct
weights when applying the MST cut property. The unique lightest crossing
edge of every cut is in the tree. Thus, scanning this tree in order gives
exactly the same first minimizing pair as the independent all-pairs scan,
including when many edge lengths tie. Dense Prim needs O(n²) geometric
operations and O(n) auxiliary memory; it never stores the complete graph.

The order is initialized by an exact projection sort in the first open
cell. As the normal crosses a ray, sites tied at that ray form contiguous
groups in the limiting order. Every pair in a group reverses its relative
order, since its projection difference has a simple zero at the ray. Other
relative orders stay fixed. Reverse each simultaneous tie group once; the
antipodal seam is only an endpoint, not a swap. Integration still uses the
same exact event representatives and the same outward rounding, so interval
endpoints agree with the reference, not just overlap.

There are O(n²) cells and O(n²) distinct cuts: crossing a tie group of size
s can change at most s−1 prefix cuts, and the sum of those counts is bounded
by the number of pair events (counting multiplicity). Each new cut scans up
to n−1 tree edges. The full report costs O(n³ log n) logical operations
with the ordered cut table and uses O(n²) storage. It still enumerates every
cell and gap; this is not a subcubic or streaming analyzer. At 64 sites there
are at most 2,017 cells and 127,071 cell-gap occurrences. Each interval
contribution before dividing by distance is bounded by 2⁶⁶ fixed-point
units, so even summing all such contributions then multiplying by 2³¹
for an outward quotient fits in u128. The full cut mask uses a right shift
of the all-ones word, including at the 64-site cap.

Tests compare complete reports on all subsets of a 3×3 grid in both
orders, seeded clouds and extreme coordinates. An independent all-pairs
minimum is also checked for every reported cut in a 64-site input. A
tight-budget test verifies that reducing the budget by one cannot produce
a partial report.

Run the reproducible synthetic timing comparison with:

```sh
cargo run --locked --release --example planar_kappa_bench
```

The benchmark verifies parity before timing and reports medians of seven
warm calls at each tested size. It is an end-to-end software measurement
on one generated cloud, not a hardware-independent performance guarantee.
