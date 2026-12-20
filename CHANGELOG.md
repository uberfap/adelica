# Changelog

## 0.1.0-rc.1 — 2026-12-20

- Stream nontrivial cuts up to complement with an explicit caller limit.
- Find minimum and maximum ranks with deterministic witness partitions.
- Compare factorized ranks exactly beyond the range of u128.
- Speed up repeated binary supports with exact exponent comparisons.
- Preserve small contributions in `product_cost` and `TensorProduct::geometric_cost` using compensated summation.
- Include a reproducible cycle benchmark and verify the README examples in a separate consumer on Windows and Linux.

Upgrading from alpha.3 requires only a dependency version change. Rounded costs can differ. The cut count is exponential and the supported tensors are products of independent shared indices.

## 0.1.0-alpha.3 — 2026-12-20

- Use plain Markdown and Unicode for the cost formula on mobile and package pages.
- Represent products of independent shared indices with validated site IDs.
- Compare geometric costs and exact flattening ranks for user-selected cuts.
- Retain rank factors and a logarithmic estimate when integer conversion overflows.

## 0.1.0-alpha.2 — 2026-12-20

- Construct convex hulls of finite planar sites with exact orientation tests.
- Estimate semiperimeters, shared-index costs from sites and additive product costs.
- Preserve the original scalar API. No migration is required.

## 0.1.0-alpha.1 — 2026-12-20

- Add `shared_index_cost` for precomputed hull semiperimeters and finite index cardinalities.
- Check examples, invalid inputs and numeric overflow in the Rust test suite.
