# Expression architecture and integration gates

Refs #66. Baseline: stable 0.2.0 at `3c93737e6ca7524a67ac64bdbbb6c412d710910a`. Preserve the isolated experiments and proofs in #63, #62, #64, #57, #52, and #56.

## First production slice

- **Construction:** a checked append-only arena, opaque arena-scoped IDs, explicit site labels and placements, coordinate identity distinct from site identity. A canonical ordering is for representation, not a contraction. Lift and full-block sum are separate operations. Any unsupported coincidence case must return an explicit error. Invalid graph operations must not mutate the arena.
- **Evaluation:** an immutable multi-root plan visits the union of reachable nodes once in topological order. Repeated roots retain request ordering. Repeated child occurrences remain semantically distinct; powers and counts are not expanded. No arbitrary tensor or numerical spectrum solver.
- **Exact analysis:** evaluate per-node local dimensions, ambient product, support and proper-cut rank, and squared Frobenius norm when the copy-entry model applies. Restrict a cut to the child's declared sites; a trivial child cut has rank one. Block rank summation applies only to a nontrivial cut splitting the full block placement. Exact cardinalities use checked conversions and explicit arithmetic/work limits; floating logarithms are estimates. Track failure categories and test them independently.
- **Boundaries:** root owns `src/lib.rs`, README/changelog, release version and shared workflows. Engine owns read-only traversal and public construction; exact analysis owns integer/result types; the oracle is independent of recurrence and geometry code. Start cut measures and entropy on their own tracks, not as dependencies for alpha.1.

## Common example

Use A=(0,0), B=(3,0), C=(0,4). The triangle half-perimeter is 6. Pad binary AB and AC wires independently to ABC before their full-block sum. Child costs are 3 and 4, cut ranks by isolated site are 4, 3, 3, and their masses are 1, 2, 3. Spectral cost is 6 × log₂(2^(3/6) + 2^(4/6)) ≈ 9.514432543290734; integrated log rank is 2 + 5 × log₂(3) ≈ 9.924812503605780, with strict gap ≈ 0.410379960315046. Two identical AB blocks attain equality at 9. Replay both examples with independent dense ranks and angular geometry; use exact ranks for equality wherever possible, not a rounded residual alone.

## Verification and release policy

Preserve Rust 1.85 usability, zero production dependencies, no unsafe Rust and 0.2.0 API compatibility. Require independently constructed dense tensors and exact flattening elimination, seeded and malformed graph coverage, reproducible deep/wide/sparse and repeat work measurements, formatted/linted/documented production code, a clean external package consumer and both Linux/Windows checks on the exact candidate. Keep research proofs and speculative generalizations out of release notes as supported functionality. Publish alpha.1 only after these gates, and independently verify its registry installs and GitHub prerelease. This branch is not a stable 0.3.0 publication path.
