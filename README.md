# adelica

[![crates.io](https://img.shields.io/crates/v/adelica?include_prereleases&color=black)](https://crates.io/crates/adelica)
[![CI](https://github.com/uberfap/adelica/actions/workflows/ci.yml/badge.svg)](https://github.com/uberfap/adelica/actions/workflows/ci.yml)
[![License MIT](https://img.shields.io/badge/license-MIT-black)](https://github.com/uberfap/adelica/blob/main/LICENSE)

Adelica is a dependency-free Rust library for arithmetic tensor geometry.
It estimates the geometric cost of sharing an index across planar sites.

[Release notes](https://github.com/uberfap/adelica/releases/tag/v0.1.0-alpha.1) · [Roadmap](https://github.com/uberfap/adelica/issues/1) · [Contributing](https://github.com/uberfap/adelica/blob/main/CONTRIBUTING.md)

## Install

Add the [first prerelease](https://crates.io/crates/adelica/0.1.0-alpha.1) to a Rust project.

```sh
cargo add adelica@=0.1.0-alpha.1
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

For a set of sites $P$ and an index with $d$ possible values, the cost is

$$w(P,d) = \frac{1}{2}\operatorname{Per}(\operatorname{conv} P)\log_2 d.$$

The first argument is **half the convex hull perimeter**. For a wire joining
two sites, supply their distance. For a single site, supply zero.

The scalar API accepts a precomputed length and a positive `u32` cardinality.
It returns a floating-point estimate or `None` on invalid input or overflow.
The cost alone does not establish that a particular network can realize the sharing.

| Configuration | First argument | Index values | Cost |
| --- | ---: | ---: | ---: |
| Single site | 0 | 8 | 0 |
| Wire of length 5 | 5 | 8 | 15 |
| Unit equilateral triangle | 1.5 | 2 | 1.5 |

## From coordinates (development version 0.1.0-alpha.2)

Run this example against the source checkout below. The published alpha.1
provides only the scalar function above.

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
