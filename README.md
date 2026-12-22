# tensor-geometry

[![crates.io](https://img.shields.io/crates/v/tensor-geometry?color=black)](https://crates.io/crates/tensor-geometry)
[![CI](https://github.com/uberfap/tensor-geometry/actions/workflows/ci.yml/badge.svg)](https://github.com/uberfap/tensor-geometry/actions/workflows/ci.yml)
[![License MIT](https://img.shields.io/badge/license-MIT-black)](https://github.com/uberfap/tensor-geometry/blob/main/LICENSE)

**Arithmetic tensor geometry in Rust**

tensor-geometry is a dependency-free library that computes exact flattening ranks
across cuts and estimates the geometric cost of sharing indices across
planar sites. Specify which sites share each index and how many values
it can take. The library computes from those inputs without building a
dense tensor.

[Interactive example](https://uberfap.github.io/tensor-geometry/) · [API documentation](https://docs.rs/tensor-geometry) · [Examples](https://github.com/uberfap/tensor-geometry/tree/main/examples)

[Past adelica releases](https://crates.io/crates/adelica/versions) · [Roadmap](https://github.com/uberfap/tensor-geometry/issues) · [Contributing](CONTRIBUTING.md)

## Install

The library was previously published as `adelica`. Older versions remain available
under that name. To migrate to the renamed crate, change the Cargo dependency
to `tensor-geometry` and Rust imports from `adelica::` to `tensor_geometry::`.
The minimum supported Rust version is 1.85.

Install the stable release:

```sh
cargo add tensor-geometry@=0.7.0
```

The current tree can be tested locally with `cargo test --locked`.

## Why does the cut matter?

Put A, B and C at the corners of a 3–4–5 triangle. All three share one
bit. A and B also share a separate four-valued index. Which site you
isolate changes the rank, even though the geometry stays the same.

```rust
use tensor_geometry::{Point, TensorProduct};

let sites = [(0., 0.), (3., 0.), (0., 4.)].map(|(x, y)| Point::new(x, y).unwrap());
let mut tensor = TensorProduct::new(sites);
tensor.add_index(&[0, 1, 2], 2).unwrap();
tensor.add_index(&[0, 1], 4).unwrap();

assert_eq!(tensor.geometric_cost(), Some(12.0));
let isolate_first = tensor.cut_rank(&[true, false, false]).unwrap();
assert_eq!(isolate_first.factors(), &[2, 4]);
assert_eq!(isolate_first.checked_value(), Some(8));
let isolate_last = tensor.cut_rank(&[false, false, true]).unwrap();
assert_eq!(isolate_last.checked_value(), Some(2));
```

| Isolate | Indices crossing the cut | Exact rank |
| --- | --- | ---: |
| A or B | Shared bit and four-valued wire | 2 × 4 = 8 |
| C | Shared bit only | 2 |

The shared bit costs half the perimeter, or 6. The wire costs its length
times two bits, or 3 × 2 = 6. Together they cost 12.

Site IDs refer to positions in the input array,
so two sites can occupy the same point without becoming the same tensor factor.

For products of independent shared indices, the flattening rank is the
product of the cardinalities crossing the cut. The exact factors remain
available when the rank exceeds `u128`. This calculation does not determine
the rank of an arbitrary tensor.

### Exact minimum cuts with crossing supports

The supports `AB` and `BC` overlap at `B`, but neither contains the other.
With `BC` supplied as an exception, the solver checks that the remaining
supports are laminar, then finds the canonical exact minimum cut of the
**full** expression. The exception changes the search, not the rank being
computed. Here the minimum is 2, at `A | BC`.

```rust
use std::num::NonZeroU32;
use tensor_geometry::{Point, expression::{
    Arena, LaminarMinRankLimits, Op, expression_minimum_rank_almost_laminar,
}};

let points = [(0., 0.), (1., 0.), (1., 1.)].map(|(x, y)| Point::new(x, y).unwrap());
let mut arena = Arena::new(points.to_vec()).unwrap();
let a = arena.site(0).unwrap();
let b = arena.site(1).unwrap();
let c = arena.site(2).unwrap();
let ab = arena.placement(&[a, b]).unwrap();
let bc = arena.placement(&[b, c]).unwrap();
let all = arena.placement(&[a, b, c]).unwrap();

let left = arena.push(ab, Op::Diagonal { cardinality: NonZeroU32::new(2).unwrap() }).unwrap();
let right = arena.push(bc, Op::Diagonal { cardinality: NonZeroU32::new(3).unwrap() }).unwrap();
let root = arena.push(all, Op::Product { children: vec![left, right] }).unwrap();

let plan = arena.plan(&[root]).unwrap();
let cut = expression_minimum_rank_almost_laminar(
    &plan, &[bc], LaminarMinRankLimits::default(),
).unwrap().unwrap();

assert_eq!(cut.side, [false, true, true]); // A | BC
assert_eq!(cut.rank.checked_value(), Some(2));
```

This API takes caller-supplied exceptions and resource limits. The separate
`expression_minimum_rank_almost_laminar_auto` API can discover exceptions
within a caller-supplied cap. Neither solver handles arbitrary explicit tensors.

## Choose a calculation

| Given | Use |
| --- | --- |
| A known half-perimeter | `shared_index_cost` |
| Planar coordinates | `convex_hull`, `semiperimeter`, `site_cost` |
| Independent factors, cost only | `product_cost` |
| Site IDs and index dimensions | `TensorProduct` |
| One partition | `cut_rank` |
| A search budget | `cuts` or `cut_extrema` |

## What does a shared bit cost?

Place three sites at the corners of a unit equilateral triangle. The perimeter
is 3. Sharing a single binary index across all three sites gives a geometric
cost of 1.5. An index with four possible values doubles that cost.

```rust
use tensor_geometry::shared_index_cost;

assert_eq!(shared_index_cost(1.5, 2), Some(1.5));
assert_eq!(shared_index_cost(1.5, 4), Some(3.0));
```

For an index with **d** possible values, let **h** be half the perimeter
of the convex hull of the sites.

**Cost = h × log₂(d)**

For the triangle above, h = 1.5. A wire between two sites uses their
distance for h. A single site has h = 0.

The scalar API accepts a precomputed length and a positive `u32` cardinality.
It returns a floating-point estimate or `None` on invalid input or overflow.
The cost alone does not establish that a particular network can realize the sharing.

| Configuration | Half-perimeter | Index values | Cost |
| --- | ---: | ---: | ---: |
| Single site | 0 | 8 | 0 |
| Wire of length 5 | 5 | 8 | 15 |
| Unit equilateral triangle | 1.5 | 2 | 1.5 |

## From coordinates

Supply coordinates to compute the hull and cost together.

```rust
use tensor_geometry::{Point, convex_hull, product_cost, semiperimeter, site_cost};

let rectangle = [(0., 0.), (3., 0.), (3., 4.), (0., 4.), (1., 1.)]
    .map(|(x, y)| Point::new(x, y).unwrap());
let wire = &rectangle[..2];

assert_eq!(convex_hull(&rectangle).len(), 4);
assert_eq!(semiperimeter(&rectangle), Some(7.0));
assert_eq!(site_cost(&rectangle, 4), Some(14.0));
assert_eq!(product_cost([(&rectangle[..], 4), (wire, 2)]), Some(17.0));
```

The hull excludes duplicate sites, interior points and points between edge
endpoints. Its orientation tests are exact for the stored finite binary64
coordinates. Sorting and constructing the hull take O(n log n) time and
O(n) space. Distances, logarithms and sums are floating-point estimates.
Rounding can be significant for very small distances or when the input
coordinates have already lost precision.

Empty site sets have no cost estimate. A single distinct site costs zero.
Product costs add across factors, and the empty product costs zero.

## Finding extreme cuts

Ask for the lowest and highest ranks together.
The argument limits how many cuts may be examined. For three sites there
are three distinct nontrivial cuts, since swapping sides preserves rank.

```rust
use tensor_geometry::{Point, TensorProduct};

let sites = [(0., 0.), (3., 0.), (0., 4.)].map(|(x, y)| Point::new(x, y).unwrap());
let mut tensor = TensorProduct::new(sites);
tensor.add_index(&[0, 1, 2], 2).unwrap();
tensor.add_index(&[0, 1], 4).unwrap();

assert_eq!(tensor.cut_count(), Some(3));
assert!(tensor.cut_extrema(2).is_err());
let cuts = tensor.cut_extrema(3).unwrap().unwrap();
assert_eq!(cuts.minimum.rank.checked_value(), Some(2));
assert_eq!(cuts.minimum.side, [false, false, true]);
assert_eq!(cuts.maximum.rank.checked_value(), Some(8));
```

A cut assigns one side to each site. Enumerating cuts fixes site 0 on the
false side and omits the all-false assignment. Site 1 toggles fastest.
When several cuts tie, the first in this order wins. Isolated sites count.

### Choosing a search limit

For n ≥ 1 sites the number of cuts is 2^(n − 1) − 1. Each new site roughly
doubles the search space.

| Sites | Cuts |
| ---: | ---: |
| 12 | 2,047 |
| 16 | 32,767 |
| 20 | 524,287 |
| 30 | 536,870,911 |

Use `cut_rank` to test a specific partition and `cuts(limit)` to stream
the partitions. Both `cuts` and `cut_extrema` reject an insufficient limit
before scanning. Choose a limit based on the number of cuts you can afford.
The limit counts partitions. Run time also depends on index sizes and
how many sites each index touches.

When all varying cardinalities are powers of two, `cut_extrema` compares
integer exponents and combines repeated supports. For other cardinalities
it can require large integer products. Both paths give exact comparisons.

### Handling boundary cases

- `Point::new` rejects non-finite coordinates. `add_index` rejects missing or
  repeated site IDs, an empty support and zero cardinality without mutation.
- `cut_rank` needs one boolean per site. A trivial cut has rank one.
  `cut_extrema` returns `Ok(None)` for fewer than two sites.
- `cut_count` returns `None` if the count exceeds `usize`. Individual
  `cut_rank` queries are still available.
- `checked_value` returns `None` above `u128::MAX`. Use `factors` to keep
  the exact product, `cmp_value` for exact ordering or `log2` for an estimate.
- Costs and lengths use floating-point arithmetic. A non-finite estimate
  returns `None`. A constant index on a nonempty support costs zero.

## Directional costs

From the source checkout, run `cargo run --example projection_cut_check` to
see the individual gaps and angular integration.

```rust
use tensor_geometry::{Direction, Point, TensorProduct};

let sites = [(0., 0.), (3., 0.), (0., 4.)].map(|(x, y)| Point::new(x, y).unwrap());
let mut t = TensorProduct::new(sites);
t.add_index(&[0, 1, 2], 2).unwrap();
t.add_index(&[0, 1], 4).unwrap();

let horizontal = Direction::new(1., 0.).unwrap();
assert_eq!(t.directional_cost(horizontal), Some(9.));
assert_eq!(t.swept_cost(horizontal), Some(9.));
assert_eq!(t.swept_cost(Direction::new(0., 1.).unwrap()), Some(4.));
assert!((t.midpoint_cost(4096).unwrap() - 12.).abs() < 0.004);
```

Project the sites onto a line. Each index contributes its projected width
times log₂(d). In the horizontal direction, the triangle and the wire
both span 3 units. Their combined cost is 3 × (1 + 2) = 9. Vertically the
wire collapses, leaving just the triangle and a cost of 4.

The same cost can be computed by moving a cut along the line. All sites
at one projected position move together. Each index crosses exactly the gaps
between its extreme projections, whose lengths sum to its width. Multiply
each gap length by log₂ of the cut rank and sum to recover the direct cost.
The iterator retains exact rank factors even when the product exceeds u128.

Direct widths scan the supports once. The sweep sorts the sites and visits
at most n − 1 gaps. Its adaptive event path updates the active supports as
projected sites cross; short or small scans use direct rank calculations.
Larger complete scans can benefit from incremental updates, but stopping just
after the switch can be slower than direct scanning: setup is paid before
later gaps can recover that cost. Directions must be finite and nonzero. Projection ordering uses exact signs for the
stored coordinates. Widths and costs are floating-point estimates. An
unrepresentable active width can return `None` in one path even if the
other path succeeds, for instance when an extra site splits a tiny gap.

By Cauchy's perimeter formula, half the integral of the directional cost
from 0 to π equals the geometric cost. With N midpoint samples, the
absolute discretization error in exact arithmetic is at most
π² × geometric cost / (8N). The width changes by at most the diameter
times the angular change. Integrating that bound on either side of each
midpoint gives the estimate. Rounding error is additional. Zero steps
return `None`.

## Spectral direct sums

The geometric cost is the planar spectral functional on a product of
independent shared indices. For a **block-disjoint direct sum** of such
products, let Δ be the half-perimeter of the common placement and hⱼ the
geometric cost of summand j. The spectral functional is
`Δ × log₂(Σⱼ 2^(hⱼ/Δ))` when Δ > 0, and zero when all sites coincide.
This uses spectral additivity before taking the logarithm; it is not a
flattening-rank estimate.

```rust
use tensor_geometry::{Point, TensorProduct, spectral_direct_sum_cost};

let sites = [Point::new(0., 0.).unwrap(), Point::new(1., 0.).unwrap()];
let mut first = TensorProduct::new(sites);
let mut second = TensorProduct::new(sites);
first.add_index(&[0, 1], 2).unwrap();
second.add_index(&[0, 1], 8).unwrap();
assert!((spectral_direct_sum_cost(&[first, second]).unwrap() - 10_f64.log2()).abs() < 1e-14);
```

On these two sites the corresponding block-diagonal matrix has rank
2 + 8 = 10. Every summand must use the same nonempty ordered site list.
Blocks are separate at every placed point, including where a summand
has a trivial local factor. An empty sum (the zero tensor), ordinary
untagged sums, and arbitrary tensors are outside this API. The formula
is exact in real arithmetic; the API gives a binary64 estimate using a
max-shifted logarithmic sum instead of constructing the unlogged values.
See Theorem 1.1 and §3.2 of [*Arithmetic tensor geometry*](https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf).

## Spectral and support calculations

A positive multiplicity counts how many disjoint blocks a summand contributes.
At positive scale Δ the counted value is
`Δ × log₂(Σⱼ mⱼ 2^(hⱼ/Δ))`. The library does not expand the blocks.
For a two-site placement the exact matrix rank gives a separate check:

```rust
use tensor_geometry::{BlockSumRank, FrobeniusResidual, Point, TensorProduct, TwoErrorDecomposition,
    spectral_counted_direct_sum_cost};
use std::num::NonZeroU128;

let sites = [Point::new(0., 0.).unwrap(), Point::new(3., 0.).unwrap()];
let mut a = TensorProduct::new(sites);
let mut b = TensorProduct::new(sites);
a.add_index(&[0, 1], 2).unwrap();
b.add_index(&[0, 1], 4).unwrap();
let three = NonZeroU128::new(3).unwrap();
let two = NonZeroU128::new(2).unwrap();
let ra = a.cut_rank(&[true, false]).unwrap();
let rb = b.cut_rank(&[true, false]).unwrap();
let rank = BlockSumRank::from_weighted_ranks([(&ra, three), (&rb, two)]);
assert_eq!(rank.checked_value(), Some(14));
let cost = spectral_counted_direct_sum_cost(&[(&a, three), (&b, two)]).unwrap();
assert!((cost - 3. * 14_f64.log2()).abs() < 1e-13);

assert_eq!(b.nonzero_entry_count().checked_value(), Some(4));
assert_eq!(b.ambient_entry_count().checked_value(), Some(16));
assert_eq!(b.frobenius_norm(), Some(2.));
let diagnostics = b.evaluate_two_error_bound(TwoErrorDecomposition {
    residual: FrobeniusResidual::Absolute(0.),
    denominator_bits: 0,
    congruence_bits: 1,
}).unwrap();
assert_eq!(diagnostics.log2_reference_norm, 1.);
assert_eq!(diagnostics.log2_entry_count, 4.);
```

Exact rank comparisons and size factors are available even if a checked
integer conversion overflows. Costs, norms, logarithms and the two-error
expression are floating-point estimates. Two-error diagnostics derive the
reference geometry and format from the copy tensor, but do not verify the
caller’s decomposition, residual norm or entrywise arithmetic conditions.
The strict applicability condition is α + β < 1. Equality and values above
the cutoff are outside the theorem. The checked product evaluator also
rejects a case when outward-rounded bounds cannot establish strictness,
so a mathematically valid input close to the cutoff can be rejected. An
accepted evaluation reports a floating-point estimate, not a certificate
for the decomposition.

## Placement-aware expressions

Build checked expressions for the nonzero shared-index model.

The opt-in enclosure APIs certify supported intervals. Separately,
`verify_anchored_lower_bound` checks a supplied exact rational lower-bound
witness. Ordinary cost estimates and coordinate gradients are not certificates.
A closed pairwise rank bracket certifies the minimum value, not the canonical
minimizing cut. Work budgets are not wall-clock or total-memory limits.

The expression engine supports units, shared diagonals, explicit trivial
extensions, overlapping products, positive powers, and counted
full-block sums. A sum needs the same declared placement on each term:
lift first if a term lives on fewer sites.

The expression API is under `tensor_geometry::expression`. It keeps labels separate
from geometric points, rejects inputs with coincident coordinates rather
than identifying their tensor factors, and does not change the original
`TensorProduct` API. A plan for several roots shares traversal; each
evaluation recomputes numerical estimates. Use `plan_with_limits` to
limit roots, reachable nodes and listed edges, and `InvariantLimits` to
cap exact limb and logical work budgets. These are not elapsed-time or
total-memory guarantees.

A two-site binary wire has spectral cost 1 and exact flattening rank 2:

```rust
use tensor_geometry::{Point, expression::{Arena, InvariantLimits, Op, expression_cut_rank}};
use std::num::NonZeroU32;

let mut arena = Arena::new(vec![Point::new(0., 0.).unwrap(), Point::new(1., 0.).unwrap()]).unwrap();
let sites = [arena.site(0).unwrap(), arena.site(1).unwrap()];
let placement = arena.placement(&sites).unwrap();
let wire = arena.push(placement, Op::Diagonal { cardinality: NonZeroU32::new(2).unwrap() }).unwrap();
assert_eq!(arena.evaluate(wire).unwrap(), 1.);
let rank = expression_cut_rank(&arena, wire, &[true, false], InvariantLimits::default()).unwrap();
assert_eq!(rank.checked_value(), Some(2));
```

Run `cargo run --example expression_triangle` from the source checkout.
Two padded binary wires in a 3–4–5 triangle have exact singleton-cut ranks
4, 3, 3. Their spectral cost is about 9.51443; integrating the logarithmic
cut ranks for this triangle gives about 9.92481. Two identical blocks attain
equality instead. The example uses analytically known cut weights for this
triangle; it is not a general cut-measure or tensor-spectrum evaluator.

Local dimensions, ambient entry counts, nonzero counts, squared Frobenius
norms in the supported 0/1 basis, and flattening ranks use exact integers
within the supplied limits. Geometry, logarithms and spectral costs are
floating-point estimates, not numerical certificates.

## Explain a spectral gap

Run `cargo run --example explain_spectral_gap` from the source checkout.
For the 3–4–5 triangle, the full-block sum of padded binary AB and AC
has exact singleton cut ranks 4, 3, 3 and estimated cut masses 1, 2, 3.
The spectral cost is about 9.51443; integrating the logarithmic ranks
gives about 9.92481. The diagnostic reports an exact mismatch of child
rank ratios and breaks the roughly 0.41038 gap into local contributions.
Two identical AB blocks attain equality at 9.

`spectral_gap_diagnostics` keeps an exact positive cut and rank even
when its mass estimate is unavailable. Use the equality or strictness
witness, not a threshold on the estimated gap. Optional cut labels let
you inspect how revealing more cut information changes the score.

For a supported expression `root` in `arena`, inspect an exact witness and
the estimated costs separately:

```rust
use tensor_geometry::{Point, expression::{Arena, Op, SpectralGapEquality, SpectralGapLimits, spectral_gap_diagnostics}};
use std::num::NonZeroU32;

let mut arena = Arena::new(vec![Point::new(0., 0.).unwrap(), Point::new(1., 0.).unwrap()]).unwrap();
let sites = [arena.site(0).unwrap(), arena.site(1).unwrap()];
let placement = arena.placement(&sites).unwrap();
let wire = arena.push(placement, Op::Diagonal { cardinality: NonZeroU32::new(2).unwrap() }).unwrap();
let report = spectral_gap_diagnostics(&arena, wire, SpectralGapLimits::default(), None).unwrap();
assert!(matches!(report.equality, SpectralGapEquality::Equal));
assert_eq!(report.cuts[0].rank.checked_value(), Some(2));
```

`ExpressionPlan::sensitivity` reports grouped block probabilities and
scalar sensitivities, and checks reuse of a policy on another placement
with matching labeled expression topology. See `expression_movement`
for a runnable example. Its estimate of policy regret is not a
site-coordinate gradient or an interval certificate.

For independent shared-index products, `TensorProduct::minimum_cut`
finds the exact nontrivial minimum with a polynomial number of oracle
scores and explicit limits. It preserves the legacy first-mask tie
rule. It does not find the maximum or apply to general expression
DAGs; their logarithmic cut rank need not be submodular.

## Enclosures, coordinate gradients and minimum-rank bounds

The enclosure API is opt-in. It provides outward bounds for supported
geometry and expression costs, without changing the existing estimate APIs.
It distinguishes proved overflow from an unresolved upper bound and exhausted
work. For example, a 3–4–5 distance is enclosed exactly:

```rust
use tensor_geometry::{Point, certified_costs::distance};

let origin = Point::new(0., 0.).unwrap();
let point = Point::new(3., 4.).unwrap();
let enclosure = distance(origin, point).unwrap();
assert_eq!(enclosure.lower(), 5.);
assert_eq!(enclosure.upper(), 5.);
```

Run `cargo run --example certified_triangle` for a numerical enclosure of
the strict AB/AC spectral gap and a separate coordinate-gradient check.
`certified_two_term_gap` covers the documented small two-term class, not
every expression. An interval that includes zero does not establish equality;
an exact mismatch witness can still establish strictness.

`ExpressionSensitivity::coordinate_gradient` estimates coordinate gradients
at supported distinct labeled placements. At a collinear placement only
the extreme sites contribute to half-perimeter. The gradient is not
an interval certificate or a subgradient at coincident labels. Run
`cargo run --example expression_anchored_gradient` for a constrained example
with a known analytic optimum.

`expression_minimum_rank_bounds` uses exact pair bounds and tests actual ranks
of maximum-tree cuts. Run `cargo run --example minimum_rank_certificate`
to see both an exact certificate and an open bracket. Equal endpoints
certify a value, not the canonical minimizing partition. The procedure
does not exhaust all cuts or solve general nonlinear optimization.

## Explicit tensors

tensor-geometry provides checked dense and sparse tensors, flattening across any
bipartition, and exact rank with an explicit choice of field.

```rust
use tensor_geometry::explicit::{DenseTensor, Field, Limits};

let limits = Limits::default();
let tensor = DenseTensor::new(&[3, 3], &[1, 1, 0, 1, 0, 1, 0, 1, 1], limits).unwrap();
let matrix = tensor.flatten(&[true, false], limits).unwrap();
assert_eq!(matrix.rank(Field::Rational, limits).unwrap(), 3);
assert_eq!(matrix.rank(Field::F2, limits).unwrap(), 2);
```

Dense entries are row-major. Sparse coordinates are unique with implicit
zeros; duplicate coordinates and explicit zero entries are rejected. Matrix
flattenings preserve the original axis order within each side.
Rational rank can return an arithmetic overflow error; it never falls
back to modular rank. The limits bound logical work and owned buffers,
not wall-clock time or total process memory.

Use `explicit::materialize` to opt in to bounded expansion of a supported
structured expression in its canonical 0/1 basis. Run
`cargo run --example explicit_flattening` from the source checkout for a
runnable comparison. This feature does not evaluate spectral functionals
for arbitrary explicit tensors.

## Opt-in sparse rank (0.5.0-alpha.1)

[The sparse-cycle example](examples/sparse_cycle_rank.rs)
shows how to use `sparse_rank::rank` on an explicit sparse matrix. It recognizes
simple cycle components after field reduction and exact leaf elimination. Other
components use the existing bounded exact backend, which may reject a block
that exceeds its limits. The ordinary `SparseMatrix::rank` method is unchanged.

This API is available in 0.5.0-alpha.1, not the stable 0.4.0 package.

## Caller-selected cubic pivot (0.5.0-alpha.2)

`explicit::cubic_pivot` performs one exact sparse pivot over ℚ, F₂ or F₃.
Both pivot axes must have three live entries, and at least one of the
four Schur targets must already be live. The returned residual keeps
the input shape with the pivot row and column zeroed; its rank plus
one is the input rank over the selected field. The operation has
explicit limits, and does not change default rank or choose a pivot
automatically.

## Canonical laminar cuts and anchored certificates

The `expression_minimum_rank_laminar` finds the exact minimum
proper cut rank and, among ties, the first root-local mask. It applies
only when the effective shared-index supports and counted block-sum
placements are jointly laminar: any two overlapping supports must be
nested. A crossing gives a structural error, not a heuristic answer.
When a few effective supports cross, call
`expression_minimum_rank_almost_laminar` with their placement IDs. The solver
checks that the remainder is laminar and evaluates the original full expression,
including the exceptions. It returns the same exact rank and canonical first cut
as exhaustive search for this checked class. Search grows exponentially in the
number of exceptions; the work, scratch and limb limits are still enforced.
The function does not discover the exception list.

Run `cargo run --example laminar_materialized_rank` to compare the
canonical cut with exhaustive search and independently flatten its explicit
tensor over ℚ, F₂ and F₃.

```rust
use tensor_geometry::{Point, expression::{Arena, LaminarMinRankLimits, Op, expression_minimum_rank_laminar}};
use std::num::NonZeroU32;

let mut arena = Arena::new(vec![Point::new(0., 0.).unwrap(), Point::new(1., 0.).unwrap()]).unwrap();
let sites = [arena.site(0).unwrap(), arena.site(1).unwrap()];
let place = arena.placement(&sites).unwrap();
let wire = arena.push(place, Op::Diagonal { cardinality: NonZeroU32::new(3).unwrap() }).unwrap();
let plan = arena.plan(&[wire]).unwrap();
let cut = expression_minimum_rank_laminar(&plan, LaminarMinRankLimits::default()).unwrap().unwrap();
assert_eq!(cut.side, [false, true]);
assert_eq!(cut.rank.checked_value(), Some(3));
```

`verify_anchored_lower_bound` checks caller-supplied rational witnesses
for the anchored scalar spectral cost. It verifies logarithm lower
bounds, arc support forces and exact balance at free sites under explicit
limits. It returns a lower bound, not a minimizing placement or a
certificate of attainment. Run `cargo run --example anchored_certificate`
for a bound attained at 22 and a separate infimum at 16 that is not
attained by a distinct-site placement.

## Try the 0.4.0 workflows

Use these runnable examples from the source checkout:

- `cargo run --example explicit_flattening` compares the same matrix over ℚ
  and F₂, then materializes a structured wire and checks its rank over all
  three supported fields.
- `cargo run --example laminar_materialized_rank` finds the canonical
  laminar cut and compares its rank with both exhaustive search and explicit
  flattening over ℚ, F₂ and F₃.
- `cargo run --example anchored_certificate` verifies rational lower bounds
  and keeps them separate from a feasible placement's numerical value. The
  examples distinguish an attained optimum from an unattained infimum.

Existing 0.3.0 consumers can update the version pin; the structured APIs
are still available. Exact arithmetic has
resource and overflow limits. The new APIs neither evaluate the spectrum of
arbitrary explicit tensors nor solve placement optimization automatically.

## 0.6.0 certified workflows

The following opt-in tools are available in the stable 0.6.0 release:

- [Placement certificates](docs/anchored-certificates.md): `cargo run --example placement_gap`
  verifies a feasible upper bound and the lower witness, including exact attainment.
- [Bounded single-site search](docs/placement-search.md): `cargo run --example single_site_search`
  improves a rational placement with a supplied lower witness; a positive gap
  or budget stop is not a proof of optimality.
- [Automatic cut exceptions](docs/automatic-minimum-rank.md): `cargo run --example automatic_minimum_rank`
  discovers a bounded exception set and computes the exact canonical cut.
- [Planar κ analyzer](docs/research/planar-kappa-reference.md): `cargo run --release --example planar_kappa_bench`
  compares the reference and the exact tree sweep, supporting up to 64 integer sites.
- [Sparse pivot selection](docs/sparse-pivot-selection.md): `cargo run --example sparse_cubic_choice`
  selects an exact, bounded one-step sparse cubic pivot without changing default rank dispatch.
- [Certified cut masses](docs/certified-cut-mass.md): `cargo run --example certified_cut_mass`
  returns a rigorous enclosure of a prescribed planar cut beyond three sites.

## 0.7.0 certified workflows

These opt-in workflows are included in the stable 0.7.0 package.

| Task | Run from the checkout | What the result means |
| --- | --- | --- |
| Improve a placement of several free sites | `cargo run --locked --example multi_site_search` | Given a verified lower witness, search nearby rational placements and report the best certified gap found. Only a zero gap proves optimality. |
| Compute rank of a sparse explicit matrix | `cargo run --locked --example automatic_sparse_rank` | Try bounded leaf, cycle and cubic-pivot reductions before the exact backend over ℚ, F₂ or F₃. Ordinary rank dispatch is unchanged. |
| Certify integrated planar cut rank | `cargo run --locked --example certified_planar_rank` | For 2–64 distinct integer-coordinate sites, report exact ranks and a rigorous enclosure of their Crofton-weighted log-rank sum. This does not certify geometric cost or a spectral gap. |
| Find a low-rank cut separating designated sites | `cargo run --locked --example terminal_minimum_rank` | Return exact lower and feasible upper bounds; a closed bracket proves the canonical constrained optimum. |
| Generate a placement lower witness | `cargo run --locked --example automatic_wire_lower` | For supported products of power-of-two wires with two rational anchors at rational distance, produce a replayable lower witness and a collision-relaxed placement. This does not prove distinct-site attainment. |

## Development checkout: general tensor workflows

These opt-in workflows are available from the source checkout. They are not
included in the published 0.7.0 crate.

| Task | Run from the checkout | What the result means |
| --- | --- | --- |
| Slice or reshape an explicit tensor | `cargo run --locked --example explicit_indexing` | Select whole axes, half-open ranges, or fixed coordinates; reshape preserves row-major order and does not densify sparse data. |
| Contract two explicit tensors | `cargo run --locked --example explicit_contraction` | Sum exact signed products across paired axes, with checked output and scratch limits. |
| Profile explicit cut ranks | `cargo run --locked --example explicit_rank_profile` | Compute every cut rank or only the extrema over ℚ, F₂, or F₃ under a shared work budget. |
| Solve an exact linear system | `cargo run --locked --example linear_solve` | Find a particular solution and kernel basis, or prove inconsistency, over ℚ, F₂, or F₃. |
| Plan tensor-network contractions | `cargo run --locked --example tensor_network_plan` | Compare exact dense operation counts and peak single-tensor entries for replayable orders; the greedy order is not guaranteed optimal. |
| Analyze weighted wires on a finite metric | `cargo run --locked --example metric_wires` | Compare distance-weighted costs and compute cut ranks for products of independent two-site power-of-two wires. |

## Run locally

Use stable Rust with Cargo to test the current source and open the API documentation.

```sh
git clone https://github.com/uberfap/tensor-geometry.git
cd tensor-geometry
cargo test --locked
cargo doc --locked --no-deps --open
cargo run --locked --release --example cut_scan
```

The example times five scans of each even cycle and verifies the ranks
of the returned partitions against the known minimum and maximum.

## Reference

OpenAI, [*Arithmetic tensor geometry*](https://github.com/openai/math/tree/main/preprints/Arithmetic-tensor-geometry-December-11-2026)
(December 11, 2026). tensor-geometry is an independent implementation of selected definitions.

[MIT](https://github.com/uberfap/tensor-geometry/blob/main/LICENSE) © 2026 uberfap
