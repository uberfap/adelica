# Explicit tensors research prototype

Tracked in #94. This independent workspace investigates explicit general tensors without changing adelica’s production API, dependencies, packaging or spectral scope.

## Running it

From the repository root, using Rust 1.85:

```sh
cargo +1.85.0 test --locked --manifest-path experiments/general-tensors/Cargo.toml
cargo +1.85.0 run --locked --manifest-path experiments/general-tensors/Cargo.toml --example flatten
```

The example contrasts Q rank 2 with F₂ rank 1 for an integral matrix, then verifies an explicit ternary wire against the structured production cut rank.

## Representation and contract

- A shape is a vector of positive extents with volume that fits `usize`. The order-zero shape is a scalar with one coordinate. Empty axes and bigger-than-`usize` ambient volume are deliberately out of scope, even when stored sparsely.
- Coefficients are signed 64-bit integers. Dense storage is contiguous row-major; COO storage uses sorted linear coordinates and implicit 0. Duplicate coordinates and explicit sparse zeros are rejected, not coalesced. Users can inspect the complete index and perform checked indexing and dense/sparse conversions.
- A flattening mask supplies one Boolean per axis. The `true` axes form the row tuple and the complementary axes form the column tuple; each tuple preserves original relative order. Iterating all dimension digits gives a bijection to row-major matrix offsets. Trivial all-row or all-column cuts are allowed.
- Rank is over an explicitly chosen field: Q for integral inputs, or F₂/F₃ after coefficient reduction. Finite-field rank is not a fallback or a certificate for Q rank. Q elimination uses checked signed 128-bit intermediates; if it cannot complete, it returns an overflow error and no rank.
- Sparse rank drops rows and columns which are identically zero over the selected field, then uses a dense elimination scratch buffer for the remaining block. It does not silently densify the ambient matrix or promise sparse fill-in bounds.

Resource limits distinguish entry-buffer length, tensor order, cumulative logical work and cumulative explicitly reserved bytes. The separately capped structured graph plan is not charged to the prototype’s byte counter. Kernel allocations use `try_reserve_exact`; the byte accounting describes required payload capacity, not allocator excess, wall-clock time or total process memory. Limits apply per public call. Structured conversion can exhaust a limit because intermediate terms are retained; this is intentional.

## Why this rank is exact on success

For a nonzero pivot p and coefficient a below it, replace that row by (p/g) times the row minus (a/g) times the pivot row, where g is gcd(|p|,|a|). The multiplier p/g is nonzero over Q, so this is a rank-preserving operation. Removing a common nonzero integer factor from a row also preserves Q rank. In F₂ or F₃ the same elimination uses nonzero p and performs arithmetic modulo the characteristic. The number of pivots is therefore the rank over the selected field. No approximate pivot score, numeric tolerance or modular inference is used for Q.

Flattening costs O(Nk) for a dense tensor of volume N and order k; sparse flattening costs O(sk + s log(s+1)) for s stored entries. Sparse compaction requires O(s log(s+1)) time. Once the compact matrix has r rows and c columns, ordinary elimination takes O(rc min(r,c)) fixed-width arithmetic work and O(rc) payload cells. Q gcd costs are bounded by the fixed 128-bit width. Cases with big exact intermediates or substantial fill-in are deferred, not misreported.

## Structured bridge and a field-independence boundary

The bridge consumes the public checked `Arena` plan, keeps only reachable nodes in topological order, and rejects oversized materializations. Units and diagonals use their ordinary 0/1 basis. Lift inserts unit axes without changing row-major flat positions. Products group independent local digits per site in child order; powers use binary powering rather than iterating the exponent. Full-block sums allocate disjoint local blocks in declared term/copy order at every site. Every resulting nonzero entry is 1. Site identifiers stay separate from axis dimensions and geometry.

For this grammar, ranks are field-independent: a nontrivial flattening of a diagonal has one independent basis vector per label, lift cannot change rank, and sitewise products become Kronecker products up to row and column permutations. Full-placement block sums across a proper cut become block-diagonal, so ranks add with multiplicities. Restricting to a trivial child cut gives rank one because every supported child is nonzero over every field. Induction on the checked expression proves the claim without relying on numerical evidence.

This argument fails for general explicit 0/1 tensors. The matrix with rows (1,1,0), (1,0,1), (0,1,1) has determinant −2, hence Q rank 3; over F₂ the rows sum to zero while the first two are independent, giving rank 2. Field choice must remain explicit when crossing the API boundary. Nor does an arbitrary profile of exact flattening ranks define a general spectral value.

## Verification and integration proposal

The independent determinant fixture covers 600 fixed-seed integral matrices in three fields, each checked through both dense and sparse representations. Six structured expression roots are checked against production ranks across every mask in all three fields, including products of overlapping child placements, powers, lifts, counted full blocks, and a nested expression. Literal 0/1 coefficients verify the basis ordering rather than just the rank. Boundary tests exercise scalars, zero tensors, malformed and duplicate coordinates, disallowed shapes, separate resource errors, a Q arithmetic overflow, and an isolated 20,000 × 20,000 sparse flattening.

A sensible 0.4.0 production boundary is to stabilize `Shape` and the explicit storage/flattening layer separately, then expose explicitly named exact-rank backends. Field-generic input coefficients, support for sparse volumes exceeding an address and fraction-free or other big-integer backends should be considered only after downstream examples justify them. Keep conversion out of `Arena` itself; it may be as expensive as the explicitly expanded tensor. No code in this workspace is published as part of the production crate.
