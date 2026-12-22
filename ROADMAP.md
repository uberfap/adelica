# tensor-geometry roadmap

Build a dependency-free Rust library for exact tensor algebra, arithmetic, network computation, and independently checkable mathematical results. Keep planar cut analysis and spectral placement geometry as core capabilities.

[Issue #223](https://github.com/uberfap/tensor-geometry/issues/223) tracks live progress and links to the individual issues and pull requests. The milestones below are proposed, not dates or release commitments. See [GitHub Releases](https://github.com/uberfap/tensor-geometry/releases) for what has shipped.

## 0.11.0: exact arithmetic and interoperability

The source batch merged in [PR #220](https://github.com/uberfap/tensor-geometry/pull/220):

1. Bounded signed arbitrary-precision integers.
2. Modular reconstruction and certified integer determinants.
3. Direct sparse einsum.
4. Support-aware contraction plans.
5. Independently checked solution, inverse, and inconsistency witnesses, with versioned interchange.
6. Independent lower and upper rank witnesses, with a separate in-memory API.

Naming and documentation housekeeping is separate: the placement-certificate format gained its full name, with legacy reader compatibility; the README links both volumes and explicitly identifies their AI authorship and review limitations.

[Stable 0.11.0](https://github.com/uberfap/tensor-geometry/releases/tag/v0.11.0) is published and verified: [crates.io](https://crates.io/crates/tensor-geometry/0.11.0), clean Linux and Windows registry installs, and all 18 packaged README examples. Release evidence is tracked in [issue #221](https://github.com/uberfap/tensor-geometry/issues/221).

## Compatibility and correctness start now

- Preserve the 0.11 formats. Add cross-version reader fixtures and witness-mutation tests as each new certificate format is developed, not at the 1.0 freeze. Use explicit format names, version headers, and mathematical domain or field declarations, with distinct typed errors for malformed, unsupported, invalid, and over-budget inputs.
- Lock the checked big-integer arithmetic and budget invariants with regression tests. Adversarial division, greatest common divisor, overflow, and work/byte/limb budget tests are a hard prerequisite for merging Smith normal form. Share checked exterior/minor indexing and sign conventions instead of duplicating them.

## Next: six textbook-backed features (proposed 0.12.0)

Start after stable 0.11.0 has been published and independently verified. Each feature gets a scoped issue, tests, a runnable example, and documentation. Smith normal form, codes, and grouped determinants can develop in parallel, but Smith normal form cannot merge before the big-integer gate above. The p-adic lane can prepare its proof and fixtures in parallel; the congruent-lift implementation follows the verified Smith operation tape. It does not duplicate it.

| Feature | Initial deliverable | Volume I reference |
| --- | --- | --- |
| Exact tensor-train and tree-network decomposition | Minimal edge ranks and verified reconstruction over a validated prime field, using a distinct field-valued core type. General rational and typed dense/sparse tensors are later work. | Theorem 2.6 |
| Smith normal form | Integer invariant factors with a checked operation tape that later workflows can replay. | Theorem 11.4 |
| Local p-adic rank profiles | Congruent integer lifts from the verified Smith operation tape and optimal lower-rank errors under the stated hypotheses. For integral input and any integer modulus q ≥ 2, the minimum congruent-lift rank is the count of invariant factors not divisible by q. Composite q requires no factorization. | Proposition 11.8; Corollary 11.11 |
| Linear-code tensors and minimal trellises | Bounded constructions with minimal trellis widths for the supplied coordinate order. Check against small enumerated codes; do not promise to find the best order. | Proposition 5.2; Theorem 5.6 |
| Grouped determinant tensors and exterior multiplication | Exact bounded constructions with small independent reference tests. | Proposition 5.14 |
| Two-error rank bounds | A non-materialized rank obstruction for hypergraph tensors. Independently audit Lemma 4.5 and Theorem 4.6, and cite the exact result and hypotheses in the API and certificate. Extend to Theorem 4.13 only after a separate audit. | Lemma 4.5; Theorems 4.6 and 4.13 |

The first two-error tool takes a structured hypergraph tensor, the nonnegative integer binary-place bound b, the positive integer divisibility exponent q, and a rigorous upper bound 0 ≤ ε < 1 on the relative Frobenius error. It uses the structured cut rank and a certified upper bound on log₂(1 + ε) to return a conservative integer lower bound from Theorem 4.6 without materializing the tensor or recomputing a dense rank. This is a conditional obstruction: it does not verify that a proposed decomposition or its hypotheses hold without separate materialized or external evidence. An explicit determinant witness for the approximation is optional, not part of the primary path.

## Later directions

- **Arithmetic and tensor networks:** typed dense and sparse tensor entries and contraction over the rationals and validated prime fields; multi-prime solve, inverse, and nullspace reconstruction with exact replay; bounded big-integer and fraction-free elimination; interchangeable certificates, projective and compound heights, and larger bounded tensor trains.
- **Network algorithms and verification:** checked substitutions, wire-width and trace certificates, network interchange, and better contraction plans measured on reproducible workloads. Stable sorting plans, Beneš routing and replay, and Boolean circuit compilation to sparse trivalent networks belong in examples or an opt-in module, not the core defaults. Consider a separate crate only if requested; do not add dependencies or start a separate project by default.
- **Geometry and spectral research (tentative 0.15.0):** rational distance constraints and finite metric obstruction certificates; independently audit each proposed four-point, CAT(0), six-point, or weighted wire-energy inequality and cite its exact hypotheses before certifying it. Passing a finite ordinary-pseudometric check does not establish modular realizability. Other directions include stronger certified planar cut integration, two-error bounds, placement certificates, and structured minimum-rank bounds. Quadratic-field traces, certified dyadic rounding, and number-field approximation remain exploratory.

The modular-plane existence proof, unrestricted asymptotic tensor rank, and general adelic spectral comparison are research directions, not implemented or guaranteed algorithms. Placement work distinguishes attained optima, infima, and unresolved gaps.

## Readiness for 1.0

- Audit API consistency, field choice, errors, and resource limits; define a deliberate compatibility policy.
- Audit and stabilize certificate formats against the cross-version, mutation, and malformed-input tests already in place.
- Maintain independent mathematical oracles, reproducible benchmarks, examples, and tutorials.
- Validate a WebAssembly build; consider separate foreign-language bindings only if justified.
- Reconcile completed or superseded issues with shipped evidence while preserving research records.

Release gates retain exact-source Linux and Windows checks on stable Rust and Rust 1.85, clean package and registry installation checks, zero production dependencies, and no unsafe Rust in the core. Document which answers are exact, enclosed, or heuristic, and what the budgets cover. Small benchmarks are not universal performance guarantees.

## Mathematical references

- [Arithmetic Tensor Geometry, Volume I: Multilinear algebra and Diophantine approximation](https://drive.google.com/file/d/1FOS-PoFtr0YxukRdV9SvJzzu4BUJVFJT/view)
- [Arithmetic Tensor Geometry, Volume II: The modular plane](https://drive.google.com/file/d/1h-fTkHzh8B8temB1gvj5s6GIDwRd7Wma/view)
- [Both PDFs and the TeX sources](https://drive.google.com/drive/folders/1e5Yf121oOEzIHhhOHv9O85xL77fxs7Pi)

These AI-authored books credit GPT-6.3 Astra; the linked sources are the December 2026 revisions. The books have not been independently reviewed in full. Independently check the finite result and hypotheses used by each implementation; a citation is not a claim that the full theorem or research program was verified.
