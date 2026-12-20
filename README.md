# adelica

[![crates.io](https://img.shields.io/crates/v/adelica?include_prereleases&color=black)](https://crates.io/crates/adelica)
[![CI](https://github.com/uberfap/adelica/actions/workflows/ci.yml/badge.svg)](https://github.com/uberfap/adelica/actions/workflows/ci.yml)
[![License MIT](https://img.shields.io/badge/license-MIT-black)](https://github.com/uberfap/adelica/blob/main/LICENSE)

Adelica is a dependency-free Rust library for arithmetic tensor geometry.
It estimates sharing costs across planar sites and computes exact cut ranks
for products of independent shared indices.

[Release notes](https://github.com/uberfap/adelica/releases/tag/v0.1.0-alpha.3) · [Roadmap](https://github.com/uberfap/adelica/issues) · [Contributing](https://github.com/uberfap/adelica/blob/main/CONTRIBUTING.md)

## Install

Add the [alpha.3 release](https://crates.io/crates/adelica/0.1.0-alpha.3) to a Rust project.

```sh
cargo add adelica@=0.1.0-alpha.3
```

The exact version keeps the example reproducible as the API evolves.

## What does a shared bit cost?

Place three sites at the corners of a unit equilateral triangle. The perimeter
is 3. Sharing a single binary index across all three sites gives a geometric
cost of 1.5. An index with four possible values doubles that cost.

```rust
use adelica::shared_index_cost;

assert_eq!(shared_index_cost(1.5, 2), Some(1.5));
assert_eq!(shared_index_cost(1.5, 4), Some(3.0));
```

For an index with **d** possible values, let **h** be half the perimeter
of the smallest convex polygon containing the sites.

**Cost = h × log₂(d)**

For the triangle above, h = 1.5. A wire between two sites uses their
distance for h. A single site has h = 0.

The scalar API accepts a precomputed length and a positive `u32` cardinality.
It returns a floating-point estimate or `None` on invalid input or overflow.
The cost alone does not establish that a particular network can realize the sharing.

| Configuration | First argument | Index values | Cost |
| --- | ---: | ---: | ---: |
| Single site | 0 | 8 | 0 |
| Wire of length 5 | 5 | 8 | 15 |
| Unit equilateral triangle | 1.5 | 2 | 1.5 |

## From coordinates

Supply coordinates to compute the hull and cost together.

```rust
use adelica::{Point, convex_hull, product_cost, semiperimeter, site_cost};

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

## Comparing cuts

This example combines a binary index
shared by three sites with a four-valued wire between the first two.

```rust
use adelica::{Point, TensorProduct};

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

The triangle contributes 6 to the geometric cost and the wire contributes
another 6. Isolating the first site cuts both indices. Isolating the last
site cuts only the triangle. Site IDs refer to positions in the input array,
so two sites can occupy the same point without becoming the same tensor factor.

For products of independent shared indices, the flattening rank is the
product of the cardinalities crossing the cut. The exact factors remain
available when the rank exceeds `u128`. This calculation does not determine
the rank of an arbitrary tensor.

## Finding extreme cuts (development version 0.1.0-alpha.4)

In the source checkout, ask for the lowest and highest ranks together.
The argument limits how many cuts may be examined. For three sites there
are three distinct nontrivial cuts, since swapping sides preserves rank.

```rust
use adelica::{Point, TensorProduct};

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

For n ≥ 1 sites, the scan examines 2^(n − 1) − 1 cuts. At 20 sites that
means 524,287 cuts. Use `cuts(limit)` for a lazy iterator or `cut_rank`
for one specific partition. Both exhaustive APIs reject an insufficient
limit up front. Rank comparisons use exact integers even beyond `u128`.

## Run locally

Use stable Rust with Cargo to test the current source and open the API documentation.

```sh
git clone https://github.com/uberfap/adelica.git
cd adelica
cargo test --locked
cargo doc --locked --no-deps --open
```

## Reference

OpenAI, [*Arithmetic tensor geometry*](https://github.com/openai/math/tree/main/preprints/Arithmetic-tensor-geometry-December-11-2026)
(December 11, 2026). Adelica is an independent implementation of selected definitions.

[MIT](https://github.com/uberfap/adelica/blob/main/LICENSE) © 2026 uberfap
