# Isolated placement-circuit validation

This non-publishable workspace is an experiment against production base
`b9ac3d210e9af762e853a68ec83795cd8f80cdc8`. It replays the checked arena
and numeric evaluator at #51 (`bc937963`) and the exact invariant visitor
at #58 (`62fc1e9`), preserving their original commit attribution. It
keeps the circuit fixture from #56 (`b818164`) byte-for-byte, as
`tests/adversarial_expression.rs`, with Git blob ID
`52cdea8104e22a22d33332a7bcac208d1f28aa6e`. No two-error or unrelated root
test is imported.

## Interface and limits

Both evaluators consume the same checked arena against a caller-selected
root. Canonical sites retain layout identity, not just coordinates. Lifts
insert trivial factors; each product groups independent factors at shared
sites; disjoint sums use full blocks at every site and retain integer
multiplicities. Coincident declared sites, incompatible placements and
unsupported tensor forms remain outside this experiment.

- **Numeric:** For R reachable nodes and E explicitly listed child edges,
  deduplicated iterative discovery takes O((R+E) log(R+1)) time and O(R)
  node storage, rather than a prefix-sized allocation. Numeric evaluation
  additionally uses cached placement scales, placement hull calculations,
  and scratch for the largest explicit block sum. Neither exponents nor
  multiplicities are expanded; costs are binary64 estimates rather than
  exact or certified interval results.
- **Exact:** `InvariantLimits` sets a limb cap per value and an abstract
  work-credit budget per query. Base-2^32 operations check the cap and
  multiplication scratch may use one additional carry limb. The budget
  charges traversal, site scans, and arithmetic limb work before storing
  or computing the corresponding values. A charged site check may use
  binary search on canonical site IDs; credits are not a wall-clock cap.
  State is retained for memoized reachable nodes. A trivial local cut
  prunes descendants and can return rank one even when an independent
  dimension/support query exceeds its arithmetic budget.
- Both computations preserve repeated references as independent copies.
  Numeric success does not imply the exact outputs fit the chosen limits;
  a successful exact rank query is not a certified geometric spectral cost.

## Gates

Run separately from the root workspace:

```sh
cargo fmt --manifest-path experiments/placement-circuits/Cargo.toml --all --check
cargo clippy --manifest-path experiments/placement-circuits/Cargo.toml --locked --all-targets -- -D warnings
cargo test --manifest-path experiments/placement-circuits/Cargo.toml --locked
cargo test --manifest-path experiments/placement-circuits/Cargo.toml --locked --release
cargo doc --manifest-path experiments/placement-circuits/Cargo.toml --locked --no-deps
cargo run --manifest-path experiments/placement-circuits/Cargo.toml --locked --example two_scales
```

The independent fixture constructs all nonzero entries of 64 seeded tiny
circuits and computes 384 flattening ranks by integer row elimination,
including trivial cuts. It also checks local format, ambient and support
counts, exact carries above u128, and agreement between dense rank and
spectral cost on two sites. A separate triangle alignment test derives
the three cut weights from elementary wire lengths, then checks equality
for proportional profiles and a strict gap for mixed profiles using the
upper bound independently audited in #57. See [RESEARCH.md](RESEARCH.md)
for exact mathematical statements and exclusions.

The dedicated workflow tests this branch, not the immutable inputs of the
existing pinned research-validation workflow. The production workspace,
published crate, release workflow and release refs are untouched.
