# Changelog

## Unreleased

### Added

- Opt-in dense and sparse Laplacian-minor determinant reconstruction
  validates symmetric nonpositive off-diagonal structure and nonnegative
  diagonal dominance, then proves a tighter diagonal-product bound.
  Includes reproducible weighted graph spanning-tree, modular rank and
  critical-group verification (#272). Generic determinant defaults and
  reconstruction limits are unchanged.

- Opt-in shape-capped sparse support planning with conservative private-axis
  join bounds, typed greedy cap exhaustion, independent full-assignment
  oracle tests and reproducible lattice comparison (#268). Existing planner
  defaults and resource admission remain unchanged.

### Documentation and examples

- Add a reproducible exact binary/ternary code weight-enumerator application
  with fixed-order trellis path counts, sparse transfer-network execution,
  wide coefficients, independent codeword/profile/MacWilliams checks and
  the public shortened `[29,9,13]` reference construction (#270).
  No new production API.

- Add a reproducible exact homology and torsion case study using the existing
  sparse tensor contraction, Smith normal form and prime-field rank APIs;
  independently verify emitted boundary matrices with exact rational and
  modular arithmetic and signed simplicial incidence checks (#264).
  No new production API.
- Add an exact lattice partition function application and independent
  row-transfer oracle, reproducible three-order sparse network comparison,
  and a wide weighted spin sum verified by CRT and arbitrary-precision
  rational execution (#266). No core algorithm or dependency changes.

## 0.14.0 — 2026-12-23

Promote the verified `0.14.0-rc.1` unchanged in source, tests and runnable
examples. The candidate passed the trusted Linux/Windows release workflow
([run 51414391902](https://github.com/uberfap/tensor-geometry/actions/runs/51414391902))
and fresh registry installations on both platforms. Its official
[crate archive](https://crates.io/crates/tensor-geometry/0.14.0-rc.1)
contains 273 files, with all 266 source/test/example paths independently
verified byte-for-byte against commit
`de9b3a417c5d0bc6d53c31365faf3c510b12ec90`. Rust 1.85 support, zero
production dependencies and no unsafe Rust remain unchanged.

### Added

- **Fixed-width rational tensor execution (#250).** Checked dense and
  sparse tensor storage accepts reduced `LinearValue` coefficients. Pair
  contraction, labeled networks and restricted explicit-output einsum retain
  exact fractions, and sparse joins omit zero sums without allocating dense
  arrays. Intermediate overflow returns an error without approximation.
- **Bounded arbitrary-precision rational scalars and dense contraction
  (#252).** Reduced signed BigInt numerators, positive denominators,
  canonical decimal construction/formatting, checked exact arithmetic,
  reciprocal and continued-fraction comparisons. Dense tensor contraction
  and explicit fixed-width lifting share a caller-owned integer budget.
- **Sparse and network-wide arbitrary-precision rational execution (#254).**
  Checked sparse storage, permutation, explicit dense/sparse conversion,
  non-densifying pair contraction, labeled networks and restricted
  explicit-output einsum. Canceled zeros are omitted; deterministic
  accumulation and all-input limb admission include unmatched entries.
  Report actual products and separate metadata and integer-arithmetic usage.
- **Rectangular arbitrary-precision rational systems (#256).** Exact
  coefficient rank and pivot columns with a complete affine solution
  (particular vector and canonical nullspace basis) or a contradiction row.
  Verify invertible elementary row operations against the trusted matrix
  and right-hand side; independently inspect the coefficient reduced form.
- **Arbitrary-precision square determinants and optional inverses (#258).**
  Exact signed determinant, coefficient rank and singularity. Replay row
  operation determinant factors and apply the tape to the identity only
  when a nonsingular inverse is requested. Independently verify external
  inverse entries by exact multiplication without a dense product buffer.

### Verification and scope

- Independent Fraction oracles include wide rational scalar and tensor
  cases, minors and Cramer's rule for rectangular systems, and Leibniz
  determinants and cofactors for square matrices. Runnable examples verify
  tensor multiply-back, cancellations, rank and both inverse identities.
  Adversarial tapes, shape, limb, work and byte boundaries are tested.
- All new paths are opt-in. The existing signed, fixed-width rational and
  prime-field dispatch and certificate text formats are unchanged. New
  arbitrary-precision row-operation certificates are in-memory replay,
  not a new interchange format. Network operands use the same coefficient
  representation and storage kind; sparse numeric execution is not a
  guarantee of a globally optimal or executable sparse plan.
- Intermediate coefficients and cumulative budgets may prevent completion
  even when the exact final result would fit. No implicit widening,
  mixed-storage execution, general sparse or fraction-free elimination
  (#259 is deferred), or new geometric claim is included.

## 0.14.0-rc.1 — 2026-12-23

Release candidate for five merged features connecting exact rational
arithmetic, tensor execution and dense matrix verification. Frozen source,
tests and runnable examples are those from main
`2ed6aab07b41498619717273606e257afa5b4816` (PRs #250, #252, #254, #256,
#258). Rust 1.85 support, zero production dependencies and no unsafe Rust
remain unchanged.

### Added

- **Fixed-width rational tensor execution (#250).** Checked dense and
  sparse tensor storage accepts reduced `LinearValue` coefficients. Pair
  contraction, labeled networks and restricted explicit-output einsum retain
  exact fractions, and sparse joins omit zero sums without allocating dense
  arrays. Intermediate overflow returns an error without approximation.
- **Bounded arbitrary-precision rational scalars and dense contraction
  (#252).** Reduced signed BigInt numerators, positive denominators,
  canonical decimal construction/formatting, checked exact arithmetic,
  reciprocal and continued-fraction comparisons. Dense tensor contraction
  and explicit fixed-width lifting share a caller-owned integer budget.
- **Sparse and network-wide arbitrary-precision rational execution (#254).**
  Checked sparse storage, permutation, explicit dense/sparse conversion,
  non-densifying pair contraction, labeled networks and restricted
  explicit-output einsum. Canceled zeros are omitted; deterministic
  accumulation and all-input limb admission include unmatched entries.
  Report actual products and separate metadata and integer-arithmetic usage.
- **Rectangular arbitrary-precision rational systems (#256).** Exact
  coefficient rank and pivot columns with a complete affine solution
  (particular vector and canonical nullspace basis) or a contradiction row.
  Verify invertible elementary row operations against the trusted matrix
  and right-hand side; independently inspect the coefficient reduced form.
- **Arbitrary-precision square determinants and optional inverses (#258).**
  Exact signed determinant, coefficient rank and singularity. Replay row
  operation determinant factors and apply the tape to the identity only
  when a nonsingular inverse is requested. Independently verify external
  inverse entries by exact multiplication without a dense product buffer.

### Verification and scope

- Independent Fraction oracles include wide rational scalar and tensor
  cases, minors and Cramer's rule for rectangular systems, and Leibniz
  determinants and cofactors for square matrices. Runnable examples verify
  tensor multiply-back, cancellations, rank and both inverse identities.
  Adversarial tapes, shape, limb, work and byte boundaries are tested.
- All new paths are opt-in. The existing signed, fixed-width rational and
  prime-field dispatch and certificate text formats are unchanged. New
  arbitrary-precision row-operation certificates are in-memory replay,
  not a new interchange format. Network operands use the same coefficient
  representation and storage kind; sparse numeric execution is not a
  guarantee of a globally optimal or executable sparse plan.
- Intermediate coefficients and cumulative budgets may prevent completion
  even when the exact final result would fit. No implicit widening,
  mixed-storage execution, general sparse or fraction-free elimination
  (#259 is deferred), or new geometric claim is included.

## 0.13.0 — 2026-12-22

Promote the verified candidate unchanged in source, tests and executable
examples. Rust 1.85 support, zero production dependencies, no unsafe Rust,
existing signed tensor defaults and certificate formats are unchanged.

### Added

- Store canonical unsigned residues in checked dense and sparse tensors
  over validated prime fields, including primes larger than `i64::MAX`.
  Convert signed tensor entries by explicitly reducing them in the field.
- Contract pairs and run labeled networks or restricted explicit-output
  einsum with exact modular arithmetic and resource limits. Sparse
  execution joins stored entries and omits coefficients that cancel to zero.
- Add a runnable example that verifies an exact inverse and solver
  residues through prime-field tensor contraction.

### Scope

All operands in a network use the same field and storage kind. The
sparse planner still uses dense-model shape and operation-count estimates,
even though its numeric execution does not densify. General rational tensor execution
and mixed-storage networks are not included.

## 0.13.0-rc.1 — 2026-12-22

Release candidate for bounded exact prime-field tensor execution.
Rust 1.85 support, zero production dependencies, no unsafe Rust,
existing signed tensor defaults and certificate formats are unchanged.

### Added

- Store canonical unsigned residues in checked dense and sparse tensors
  over validated prime fields, including primes larger than `i64::MAX`.
  Convert signed tensor entries by explicitly reducing them in the field.
- Contract pairs and run labeled networks or restricted explicit-output
  einsum with exact modular arithmetic and resource limits. Sparse
  execution joins stored entries and omits coefficients that cancel to zero.
- Add a runnable example that verifies an exact inverse and solver
  residues through prime-field tensor contraction.

### Scope

All operands in a network use the same field and storage kind. The
sparse planner still uses dense-model shape estimates, even though its
numeric execution does not densify. General rational tensor execution
and mixed-storage networks are not included.

## 0.12.0 — 2026-12-22

Promote the verified candidate source, tests, and executable examples
unchanged. Existing defaults, Rust 1.85 support, zero production
dependencies and no unsafe Rust remain unchanged.

### Added

- Compute bounded integer Smith normal form and independently replay the
  elementary row and column operations.
- Derive p-adic rank and optimal error profiles from verified Smith factors,
  and construct minimum-rank congruent integral lifts for a supplied modulus.
- Construct and replay minimal exact prime-field tensor trains in the
  supplied axis order, and test general tree bond capacities.
- Analyze linear-code indicator tensors, construct fixed-order minimal-state
  trellises, and replay membership or export signed sparse network factors.
- Compute signed exterior basis products and exact grouped determinant tensor
  cut ranks with optional bounded sparse materialization.
- Bound hypergraph approximation cut ranks under two supplied error
  hypotheses, without materializing the reference tensor or checking a
  proposed decomposition.

### Verification and compatibility

- Add adversarial tests for bounded integer arithmetic used by Smith replay.
- Add released placement and linear-algebra certificate fixtures and mutation
  tests without changing either version 1 format.

## 0.12.0-rc.1 — 2026-12-22

Release candidate for six exact algebra and tensor-network workflows.
The existing defaults, support for Rust 1.85, zero production dependencies
and absence of unsafe Rust are unchanged.

### Added

- Compute bounded integer Smith normal form and independently replay the
  elementary row and column operations.
- Derive p-adic rank and optimal error profiles from verified Smith factors,
  and construct minimum-rank congruent integral lifts for a supplied modulus.
- Construct and replay minimal exact prime-field tensor trains in the
  supplied axis order, and test general tree bond capacities.
- Analyze linear-code indicator tensors, construct fixed-order minimal-state
  trellises, and replay membership or export signed sparse network factors.
- Compute signed exterior basis products and exact grouped determinant tensor
  cut ranks with optional bounded sparse materialization.
- Bound hypergraph approximation cut ranks under two supplied error
  hypotheses, without materializing the reference tensor or checking a
  proposed decomposition.

### Verification and compatibility

- Add adversarial tests for bounded integer arithmetic used by Smith replay.
- Add released placement and linear-algebra certificate fixtures and mutation
  tests without changing either version 1 format.

## 0.11.0 — 2026-12-22

Promote the verified candidate source unchanged. Existing defaults, Rust 1.85
support, zero production dependencies and no unsafe Rust remain unchanged.

### Added

- Execute restricted explicit einsum notation directly on sparse signed
  networks, without densifying, in the written output axis order.
- Add bounded arbitrary-precision signed integer arithmetic and canonical
  decimal interchange without changing existing tensor coefficient types.
- Reconstruct bounded signed integers and fractions from validated prime
  residues, and opt into exact determinant reconstruction with proved bounds.
- Check candidate solutions, inverses, and inconsistency witnesses using
  exact identities; exchange them with a separate versioned text format.
- Plan sparse network contractions from stored support with exact original
  match counts and conservative intermediate estimates; keep default planning.
- Independently verify exact rank from invertible-minor and column-span
  witnesses; separate incomplete bounds from equality and from text interchange.
### Documentation and compatibility

- Write the full `tensor-geometry-placement 1` header for placement
  certificates, while keeping legacy `tg-placement 1` input readable.
- Link both AI-authored *Arithmetic Tensor Geometry* volumes and their TeX
  sources, and distinguish implemented workflows from unreviewed research claims.

## 0.11.0-rc.1 — 2026-12-22

Release candidate for six exact numerical, sparse-network, and certificate
workflows. Existing defaults, Rust 1.85 support, zero production dependencies
and no unsafe Rust remain unchanged.

- Execute restricted explicit einsum notation directly on sparse signed
  networks, without densifying, in the written output axis order.
- Add bounded arbitrary-precision signed integer arithmetic and canonical
  decimal interchange without changing existing tensor coefficient types.
- Reconstruct bounded signed integers and fractions from validated prime
  residues, and opt into exact determinant reconstruction with proved bounds.
- Check candidate solutions, inverses, and inconsistency witnesses using
  exact identities; exchange them with a separate versioned text format.
- Plan sparse network contractions from stored support with exact original
  match counts and conservative intermediate estimates; keep default planning.
- Independently verify exact rank from invertible-minor and column-span
  witnesses; separate incomplete bounds from equality and from text interchange.
- Write the full `tensor-geometry-placement 1` header for placement
  certificates, while keeping legacy `tg-placement 1` input readable.

## 0.10.0 — 2026-12-22

Promote the verified release candidate's Rust source unchanged. Existing
defaults, Rust 1.85 support, zero production dependencies and no unsafe Rust
remain unchanged.

- Validate unsigned 64-bit prime fields and compute bounded exact ranks,
  determinants, inverses, solutions and nullspace bases over the chosen prime.
  Existing ℚ, F₂ and F₃ APIs and their dispatch are unchanged.
- Execute labeled sparse signed tensor networks without dense intermediates.
  Check schedules and cap cumulative sparse work and storage; report actual
  nonzero join products separately from the dense-model plan estimates.
- Parse explicit-output einsum strings into checked dense network plans, and
  execute them with the open axes in the requested order.
- Encode, decode and independently replay versioned rational placement
  certificates bound to a receiver-supplied anchored problem and domain.

## 0.10.0-rc.1 — 2026-12-22

Release candidate for four exact field, network, and certificate workflows.
Existing defaults, Rust 1.85 support, zero production dependencies and no
unsafe Rust remain unchanged.

- Validate unsigned 64-bit prime fields and compute bounded exact ranks,
  determinants, inverses, solutions and nullspace bases over the chosen prime.
  Existing ℚ, F₂ and F₃ APIs and their dispatch are unchanged.
- Execute labeled sparse signed tensor networks without dense intermediates.
  Check schedules and cap cumulative sparse work and storage; report actual
  nonzero join products separately from the dense-model plan estimates.
- Parse explicit-output einsum strings into checked dense network plans, and
  execute them with the open axes in the requested order.
- Encode, decode and independently replay versioned rational placement
  certificates bound to a receiver-supplied anchored problem and domain.

## 0.9.0 — 2026-12-22

Promote the verified release candidate's Rust source unchanged. Existing
defaults, Rust 1.85 support, zero production dependencies and no unsafe Rust
remain unchanged.

- Add checked elementwise addition, subtraction, multiplication and scaling
  for dense and sparse explicit signed tensors without densifying sparse data.
- Compute bounded exact determinants and inverses of square integral matrices
  over ℚ, F₂ and F₃, distinguishing singularity from arithmetic and limit errors.
- Read bounded Matrix Market coordinate integer and pattern data, including
  lower-triangle symmetric input, and emit canonical integer coordinate text.
- Execute labeled dense signed tensor networks with greedy or replay-checked
  schedules, cumulative execution limits, and canonical open-axis order.

## 0.9.0-rc.1 — 2026-12-22

Release candidate for four exact matrix and tensor-network workflows. Existing
defaults, Rust 1.85 support, zero production dependencies and no unsafe Rust
remain unchanged.

- Add checked elementwise addition, subtraction, multiplication and scaling
  for dense and sparse explicit signed tensors without densifying sparse data.
- Compute bounded exact determinants and inverses of square integral matrices
  over ℚ, F₂ and F₃, distinguishing singularity from arithmetic and limit errors.
- Read bounded Matrix Market coordinate integer and pattern data, including
  lower-triangle symmetric input, and emit canonical integer coordinate text.
- Execute labeled dense signed tensor networks with greedy or replay-checked
  schedules, cumulative execution limits, and canonical open-axis order.

## 0.8.0 — 2026-12-22

Promote the verified release candidate's Rust source unchanged. Existing
defaults, Rust 1.85 support, zero production dependencies and no unsafe Rust
remain unchanged.

- Slice explicit signed dense and sparse tensors by ranges or fixed
  coordinates, and reshape them without changing flat coefficient order.
- Contract explicit signed dense or sparse tensors along caller-paired axes
  with checked exact accumulation and bounded intermediate storage.
- Profile explicit bipartition ranks or find their extrema over ℚ, F₂, and F₃
  under a single shared work budget.
- Solve exact explicit matrix systems and compute nullspace bases over ℚ,
  F₂, and F₃ with checked rational arithmetic and bounded scratch use.
- Plan and replay dense network contractions from dimensions alone, with
  exact operation counts and peak single-tensor entries. The greedy order is
  not guaranteed globally optimal.
- Compute and compare weighted-wire costs on finite metrics, and report
  exact cut ranks for independent two-site power-of-two wires.

## 0.8.0-rc.1 — 2026-12-22

Release candidate for six general-purpose exact tensor workflows. Existing
defaults, Rust 1.85 support, zero production dependencies and no unsafe Rust
remain unchanged.

- Slice explicit signed dense and sparse tensors by ranges or fixed
  coordinates, and reshape them without changing flat coefficient order.
- Contract explicit signed dense or sparse tensors along caller-paired axes
  with checked exact accumulation and bounded intermediate storage.
- Profile explicit bipartition ranks or find their extrema over ℚ, F₂, and F₃
  under a single shared work budget.
- Solve exact explicit matrix systems and compute nullspace bases over ℚ,
  F₂, and F₃ with checked rational arithmetic and bounded scratch use.
- Plan and replay dense network contractions from dimensions alone, with
  exact operation counts and peak single-tensor entries. The greedy order is
  not guaranteed globally optimal.
- Compute and compare weighted-wire costs on finite metrics, and report
  exact cut ranks for independent two-site power-of-two wires.

## 0.7.0 — 2026-12-22

Promote the fully verified release candidate’s Rust source unchanged.
Existing defaults, Rust 1.85 support, zero production dependencies and no
unsafe Rust remain unchanged.

- Search several free placement sites within a caller-set work budget. Replay
  rational candidates and report a certified gap; a positive gap does not
  prove optimality.
- Add an opt-in bounded automatic sparse-rank path over ℚ, F₂ and F₃. Combine
  leaf and cycle reductions, replayable cubic pivots and exact-backend
  fallback without changing ordinary rank dispatch.
- Certify the Crofton-weighted integral of exact structured cut log-rank for
  2–64 distinct i32-coordinate sites, with per-cut ranks, masses and crossing
  witnesses. This does not certify geometric cost or the spectral gap.
- Bound the exact minimum structured cut rank subject to terminal labels on
  opposite sides. A closed bracket proves a canonical constrained optimum.
- Synthesize replayable anchored placement lower witnesses for supported
  products of power-of-two wires with two rational anchors at rational
  distance. The returned placement is collision-relaxed.

## 0.7.0-rc.1 — 2026-12-22

Release candidate for five additional opt-in certified and exact workflows.
Existing defaults, Rust 1.85 support, zero production dependencies and no
unsafe Rust remain unchanged.

- Search several free placement sites within a caller-set work budget. Replay
  rational candidates and report a certified gap; a positive gap does not
  prove optimality.
- Add an opt-in bounded automatic sparse-rank path over ℚ, F₂ and F₃. Combine
  leaf and cycle reductions, replayable cubic pivots and exact-backend
  fallback without changing ordinary rank dispatch.
- Certify the Crofton-weighted integral of exact structured cut log-rank for
  2–64 distinct i32-coordinate sites, with per-cut ranks, masses and crossing
  witnesses. This does not certify geometric cost or the spectral gap.
- Bound the exact minimum structured cut rank subject to terminal labels on
  opposite sides. A closed bracket proves a canonical constrained optimum.
- Synthesize replayable anchored placement lower witnesses for supported
  products of power-of-two wires with two rational anchors at rational
  distance. The returned placement is collision-relaxed.

## 0.6.0 — 2026-12-22

Promote the verified release candidate’s Rust source unchanged. The ordinary
rank dispatch remains unchanged; the new bounded algorithms are opt-in.
Rust 1.85 support, zero production dependencies and no unsafe Rust remain.

- Add an opt-in exact planar κ tree sweep for up to 64 integer sites,
  with the same certified intervals and crossing witnesses as the reference.

- Replay paired anchored placement certificates for units, diagonals, lifts,
  products and powers, using exact rational feasibility and an outward-rounded
  upper bound. One reachable counted direct sum is supported.

- Add an opt-in, evaluation-bounded local placement search for one free site;
  the verifier certifies every accepted upper bound.

- Discover bounded exceptional support sets automatically for exact almost-laminar minimum cuts.
- Select a bounded exact cubic pivot automatically with deterministic ties.
- Certify prescribed planar cut masses beyond three sites.

## 0.6.0-rc.1 — 2026-12-22

Release candidate for the new certified placement and exact-cut APIs. The
ordinary rank dispatch is unchanged; the bounded algorithms are opt-in.

- Add an opt-in exact planar κ tree sweep for up to 64 integer sites,
  with the same certified intervals and crossing witnesses as the reference.

- Replay paired anchored placement certificates for units, diagonals, lifts,
  products and powers, using exact rational feasibility and an outward-rounded
  upper bound. One reachable counted direct sum is supported.

- Add an opt-in, evaluation-bounded local placement search for one free site;
  the verifier certifies every accepted upper bound.

- Discover bounded exceptional support sets automatically for exact almost-laminar minimum cuts.
- Select a bounded exact cubic pivot automatically with deterministic ties.
- Certify prescribed planar cut masses beyond three sites.

## 0.5.0

The first stable release under the `tensor-geometry` name. The Rust import is
`tensor_geometry`; [earlier adelica releases](https://crates.io/crates/adelica/versions)
remain available under their original package name.

- Compute the canonical exact minimum-rank proper cut when callers supply
  the exceptional effective supports and the remaining family is laminar.
  The solver checks the support structure and uses explicit resource limits.
- Use opt-in sparse component decomposition, degree-one peeling and exact
  cycle handling over ℚ, F₂ and F₃. An explicit, bounded cubic pivot is
  available without changing default rank dispatch.
- Keep existing anchored lower-certificate verification and distinguish
  lower bounds from feasible upper points and attainment. Automatic pivot
  selection, exception discovery and anytime placement refinement remain
  experimental.
- Promote the release candidate’s Rust source unchanged. Rust 1.85 support,
  zero production dependencies and no unsafe Rust remain.

## 0.5.0-rc.1 — Release candidate

- Freeze the 0.5.0 API: opt-in sparse component decomposition and exact
  cycle/leaf reductions, a caller-selected bounded exact cubic pivot, and
  canonical exact minimum-rank cuts with caller-supplied exceptional supports.
- Keep ordinary sparse-rank dispatch and existing anchored placement lower
  certificate APIs unchanged. Automatic exception discovery, automatic pivot
  selection, and anytime placement refinement are not included.
- Preserve Rust 1.85 support and zero production dependencies. Use
  `tensor-geometry` as the Cargo package and `tensor_geometry` in Rust code.
  [Earlier releases](https://crates.io/crates/adelica/versions) remain available.

## 0.5.0-alpha.2 — 2026-12-21

- Rename the Cargo package to `tensor-geometry` and the Rust import to
  `tensor_geometry`. [Earlier adelica releases](https://crates.io/crates/adelica/versions)
  remain available under their original package name.

- Add a caller-selected bounded exact cubic pivot over ℚ, F₂ and F₃.
  Return an exact sparse residual and count overlaps and cancellations.
- Verify with same-support sign-flip controls that a chosen pivot can
  expose leaf elimination without changing exact rank.
- Keep default rank, automatic pivot selection, and stable 0.4.0 unchanged.

## 0.5.0-alpha.1 — 2026-12-21

- Add opt-in exact sparse support decomposition, degree-one peeling and
  a bounded cycle shortcut over ℚ, F₂ and F₃. Ordinary sparse rank is unchanged.
- Include an executable signed-cycle example. Unrecognized residual components
  use the existing bounded exact backend.

This prerelease does not include cubic pivots. Stable users can stay on 0.4.0.

## 0.4.0 — 2026-12-20

- Add checked dense and sparse explicit tensors, axis permutations, conversions
  and flattenings, with exact rank over ℚ, F₂ and F₃. Rational overflow does
  not fall back to another field.
- Materialize checked structured expressions into sparse 0/1 tensors on
  request, within exact shape, work and memory-admission limits.
- Find the exact canonical minimum-rank proper cut for jointly laminar
  structured expressions, including arbitrary-width ties and useful
  crossing-support witnesses for rejected inputs.
- Verify rational anchored placement lower bounds. The examples distinguish
  an attained optimum from an unattained infimum; the verifier does not
  produce a minimizing placement or prove attainment.
- Promote the verified rc.1 Rust source unchanged. Existing structured APIs,
  Rust 1.85 support, zero production dependencies and no unsafe Rust remain.

Upgrade with `cargo add adelica@=0.4.0`. Arbitrary-tensor spectral evaluation,
almost-laminar optimization, alternative sparse-rank kernels and automatic
placement certificate generation are outside this release.

## 0.4.0-rc.1 — 2026-12-20

- Freeze the production API at the scope of 0.4.0-alpha.2. No research
  algorithms are included.
- Provide dense and sparse explicit tensors with checked coordinates,
  axis permutations, conversions and flattenings, exact matrix ranks over
  ℚ, F₂ and F₃, and bounded materialization of the checked structured grammar.
- Find exact canonical minimum-rank proper cuts for jointly laminar
  expressions, including arbitrary-width ties and crossing witnesses
  for unsupported inputs.
- Verify rational anchored lower-bound certificates without treating them
  as witnesses of a feasible placement or attainment. The examples
  demonstrate an attained optimum and an unattained infimum.
- Document the end-to-end workflows and keep the 0.3.0 stable pin, existing
  structured APIs, Rust 1.85 support and zero production dependencies.
  Almost-laminar optimization, alternative sparse-rank kernels and automatic
  certificate search are not part of this candidate.

## 0.4.0-alpha.2 — 2026-12-20

- Find the exact canonical minimum-rank cut for jointly laminar structured
  expressions, without packing the cut into a machine-sized mask. Return
  a crossing-support witness outside the supported structural class.
- Verify explicit rational lower-bound witnesses for anchored placement
  costs, including shared-node reach and free-site force balance.
- Add runnable examples comparing laminar cuts against materialized exact
  ranks, and separating attained anchored optima from unattained infima.
- Retain the explicit-tensor interfaces from alpha.1, Rust 1.85 support,
  zero production dependencies and the stable 0.3.0 installation.

Almost-laminar optimization, alternative sparse elimination and automatic
witness generation remain experiments outside this release.

## 0.4.0-alpha.1 — 2026-12-20

- Add bounded explicit dense and sparse tensor storage, checked
  multidimensional access, axis permutations, conversions and flattenings.
- Compute exact flattening ranks over the rationals, F₂ and F₃ with an
  explicit field choice, typed overflow and resource limits.
- Opt in to bounded sparse materialization of supported structured
  expressions, preserving their canonical labeled 0/1 basis.
- Preserve the existing structured and geometric APIs, Rust 1.85 support,
  zero production dependencies and the stable 0.3.0 installation.

Arbitrary-tensor spectral evaluation, jointly laminar optimization and
anchored certificate verification are not included in this alpha.

## 0.3.0 — 2026-12-20

### Structured tensors

- Build checked, placement-aware expression DAGs with shared diagonals,
  explicit lifts, overlapping independent products, compressed powers
  and counted full-block sums. Reuse plans across roots.
- Compute exact local dimensions, ambient and nonzero entry counts,
  squared Frobenius norms for supported expressions and flattening ranks
  within explicit limits, without materializing dense tensors.

### Geometry and diagnostics

- Enumerate positive-measure planar cuts with a projection-event sweep
  and explain the gap between spectral cost and integrated logarithmic
  rank. Exact equality and mismatch witnesses do not depend on rounded
  cut masses or a numerical tolerance.
- Inspect entropy and placement sensitivity, including policy reuse and
  coordinate-gradient estimates at supported distinct-site placements.
- Opt in to certified enclosures for supported costs and a narrow class of
  planar gaps. An unresolved interval is not a proof of equality or overflow.

### Minimum rank

- Find the exact minimum nontrivial cut for independent shared-index
  products. For broader supported expressions, compute budgeted exact
  integer brackets using pairwise bounds and evaluated tree cuts. Equal
  endpoints certify the value, not the canonical minimizing partition.

### Upgrade from 0.2.0

Use `cargo add adelica@=0.3.0`. The existing `TensorProduct` API,
Rust 1.85 support and zero production dependencies are retained. For new
structured workflows, start with `adelica::expression` and the runnable
triangle examples. The stable release freezes the production API tested
in 0.3.0-rc.1. Arbitrary dense-tensor spectral evaluation, general
nested gap certification, and a general minimum-rank optimizer are not
included.

## 0.3.0-rc.1 — 2026-12-20

- Freeze the alpha.3 public API for stabilization. The Rust source, tests
  and executable examples are unchanged.
- Clarify the contracts for certified numerical enclosures, estimated
  coordinate gradients, and exact minimum-rank brackets. A resolved rank
  bracket certifies the minimum value, not a canonical minimizing cut.
- Keep general nested gap certification, gradients at coincident sites,
  and broader nonlinear minimum-rank optimization outside this release.
- Preserve Rust 1.85 support, zero production dependencies, and the
  stable 0.2.0 installation instructions.

## 0.3.0-alpha.3 — 2026-12-20

- Add opt-in outward enclosures for planar distances, half-perimeters,
  positive integer logarithms and supported expression costs. Keep proved
  overflow, unresolved bounds and work exhaustion distinct.
- Certify the narrow two-term planar gap, preserving exact rank witnesses when
  numerical bounds are inconclusive. The runnable AB/AC triangle gives both
  a structural witness and a positive numerical lower bound.
- Add coordinate-gradient estimates at distinct labeled placements, including
  collinear endpoint forces, and an analytically controlled anchored example.
- Check recursive exact pair bounds through a maximum spanning tree, and
  report actual-rank upper witnesses under shared exact and scratch budgets.
  Meeting endpoints certify the minimum value, not a canonical mask.
- Extend independent directed-interval, geometric, dense-rank and package
  checks. Preserve the stable 0.2.0 and both previous alpha consumers.

Existing fast estimate APIs, Rust 1.85 support and the stable 0.2.0 install
remain unchanged. General numerical certifiability, coordinate gradient
certification and arbitrary nonlinear minimum-rank optimization are outside
these additions.

## 0.3.0-alpha.2 — 2026-12-20

- Explain spectral gaps on checked planar expression DAGs: enumerate
  realizable cuts, report exact ranks and equality or mismatch witnesses,
  estimate the integrated log rank, and attribute the gap to local
  reverse-KL terms. Optional cut labels expose gains from refining a
  cut observation.
- Enumerate positive-support planar cuts by sweeping exact projection
  events rather than scanning all abstract bipartitions. Unavailable
  floating-point masses do not erase positive cuts.
- Analyze grouped block policies, scalar sensitivities, and the loss
  from reusing a policy on a compatible new placement.
- Find exact minimum nontrivial cuts of independent shared-index products
  with a bounded polynomial-oracle routine. Legacy exhaustive methods
  and their first-mask tie semantics remain intact.

The stable installation is still 0.2.0. Rust 1.85 remains supported.
Floating-point diagnostics are not certified enclosures; geometric
site-coordinate gradients and general-expression minimum-cut search
are not provided. Certified numerics and stronger direct-sum minimum
bounds remain separate research.

## 0.3.0-alpha.1 — 2026-12-20

- Build checked, placement-aware expression DAGs with shared diagonals,
  explicit lifts, overlapping independent products, counted full-block
  sums, and compressed positive powers. Convert supported TensorProduct
  inputs without identifying site labels.
- Reuse bounded multi-root traversal plans for binary64 spectral-cost
  estimates. The graph limits do not bound geometric work or allocator
  overhead.
- Query exact local dimensions, ambient and nonzero counts, squared
  Frobenius norms in the unweighted 0/1 basis, and flattening ranks under
  explicit limb and work limits.
- Validate the new API against independently materialized tensors and
  publish runnable controls for strict and attained cut-integral bounds.

The 0.2.0 API remains available and Rust 1.85 is supported. Expressions
with coincident site coordinates are explicitly rejected in this preview.
Costs and logarithms are estimates, not certificates. General cut
measure, entropy-flow and placement-sensitivity APIs remain research and
are not in this release. Stable installation remains 0.2.0.

## 0.2.0 — 2026-12-20

Promote 0.2.0-rc.1 without library source changes. The stable release adds:

- Directional projection sweeps and angular cost estimates for independent
  shared-index products, with exact rank factors at each gap.
- Spectral cost and exact matrix rank for supported full-block direct sums,
  including repeated blocks without expanding them.
- Exact dimensions and nonzero counts, plus Frobenius norm estimates, placement
  measurements, transport estimates and a checked two-error evaluator.

The two-error evaluator rejects an uncertain strict boundary, even when the
input could be admissible, and does not certify a decomposition. Adaptive
sweeps speed up large full scans but can be slower when stopped just after
setup. The library remains dependency-free and builds on Rust 1.85. The
experimental expression engine and arbitrary tensor spectra are outside scope.

## 0.2.0-rc.1 — 2026-12-20

- Reject two-error evaluations at the strict applicability cutoff. Also
  reject when outward-rounded bounds cannot establish α + β < 1; valid
  inputs near the cutoff may be rejected conservatively. Returned values
  are still numerical estimates, not decomposition certificates.
- Accelerate supported full projection sweeps with exact support events,
  preserving gaps, ranks and tie order. A scan that stops just after the
  switch can be slower because it pays for event setup.
- Preserve Rust 1.85 compatibility for the outward-rounded check.
- Add independent exact-rank and numerical admissibility regressions.

The production API remains at the alpha.3 scope. The experimental expression
engine is not included. The stable installation remains 0.1.0.

## 0.2.0-alpha.3 — 2026-12-20

- Count nonzero entries of independent unweighted copy tensors exactly;
  estimate Frobenius norms without materializing dense tensors.
- Evaluate full-placement spectral sums and exact block-diagonal matrix
  ranks with positive multiplicities without explicitly repeating blocks.
- Derive the planar two-error expression and diagnostics from a reference
  product and caller-supplied residual and arithmetic parameters.
- Check rank and tensor identities against independent explicit oracles.

Existing APIs remain available. Exact counts and rank comparisons are
separate from rounded geometric and logarithmic estimates. These APIs do
not compute arbitrary tensor spectra or certify a two-error decomposition.

## 0.2.0-alpha.2 — 2026-12-20

- Evaluate the planar spectral cost of full-placement block-disjoint direct
  sums of independent shared-index products, without materializing dense tensors.
- Add exact flattening-rank sums for disjoint blocks, including results beyond `u128`.
- Expose exact local dimensions and ambient entry counts, including zeros.
- Measure placement diameter and estimate the geometric transport cost for moving indices.
- Evaluate the planar two-error lower-bound expression from supplied scalars.

This alpha preserves existing APIs. The spectral evaluator is restricted to
full-block direct sums of independent shared-index products at a common
placement; it is not a general tensor spectrum evaluator. Geometric results
and the two-error expression use binary64 estimates.

## 0.2.0-alpha.1 — 2026-12-20

- Compute directional costs from support widths or a sweep of projected sites.
- Inspect tied projection groups through their gap endpoints and exact cut ranks.
- Estimate geometric cost by midpoint quadrature and compare it with the hull calculation.

The prerelease adds APIs without removing the stable 0.1.0 calls. Directional
costs use rounded lengths and sums; angular reconstruction has discretization
error in addition to rounding. These operations apply to products of
independent shared indices, not arbitrary tensors.

## 0.1.0 — 2026-12-20

The first non-prerelease of adelica provides a dependency-free Rust API for
products of independent shared indices.

- Compute planar convex hulls with exact orientation decisions for finite binary64 inputs.
- Estimate geometric costs for wires, shared indices and products.
- Compare exact flattening ranks, including products larger than `u128`.
- Stream nontrivial cuts or find the first minimum and maximum under a caller-supplied limit.

The library source matches rc.1. Users of alpha.3 or rc.1 can update the
dependency version without changing their calls. Compared with alpha.3,
compensated summation can affect the final digits of estimated costs.
Enumeration remains exponential. The API does not cover arbitrary tensor rank.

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
