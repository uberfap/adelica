# tensor-geometry roadmap

Build a dependency-free Rust library for exact tensor algebra, arithmetic, network computation, and independently checkable mathematical results. Keep planar cut analysis and spectral placement geometry as core capabilities.

[Issue #223](https://github.com/uberfap/tensor-geometry/issues/223) tracks live progress and links to the individual issues and pull requests. The milestones below are proposed, not dates or release commitments. See [GitHub Releases](https://github.com/uberfap/tensor-geometry/releases) for what has shipped.

## 0.11.0: exact arithmetic and interoperability

The source batch merged in [PR #220](https://github.com/uberfap/tensor-geometry/pull/220):

- Bounded signed arbitrary-precision integers, modular reconstruction, and certified integer determinants.
- Direct sparse einsum and support-aware contraction plans.
- Independently checked solution, inverse, inconsistency, and rank witnesses. Solution, inverse, and inconsistency witnesses have a versioned interchange format; rank witnesses are separate and in-memory.
- A fully named placement-certificate format, with legacy reader compatibility.

Release verification is tracked in [issue #221](https://github.com/uberfap/tensor-geometry/issues/221). Merged source is not proof of registry publication.

## Next: six textbook-backed features (proposed 0.12.0)

Start after stable 0.11.0 has been published and independently verified. Each feature gets a scoped issue, tests, a runnable example, and documentation.

| Feature | Initial deliverable | Volume I reference |
| --- | --- | --- |
| Exact tensor-train and tree-network decomposition | Minimal edge ranks and verified reconstruction for supported finite tensors. | Theorem 2.6 |
| Smith normal form | Integer invariant factors with a checked operation witness. | Theorem 11.4 |
| Local p-adic rank profiles | Congruent integer lifts and optimal lower-rank errors where the hypotheses apply. | Proposition 11.8; Corollary 11.11 |
| Linear-code tensors and minimal trellises | Bounded construction of code tensors and trellises, with checks against small enumerated codes. | Proposition 5.2; Theorem 5.6 |
| Grouped determinant tensors and exterior multiplication | Exact bounded constructions with small independent reference tests. | Proposition 5.14 |
| Two-error rank bounds | Independently verified bounds for supported divisible-error and small-error inputs. | Lemma 4.5; Theorems 4.6 and 4.13 |

## Later directions

- **Arithmetic and tensor networks:** rational and arbitrary-prime-field tensor contraction; multi-prime solve, inverse, and nullspace reconstruction with exact replay; bounded big-integer and fraction-free elimination; interchangeable certificates, projective and compound heights, and larger bounded tensor trains.
- **Network algorithms and verification:** stable sorting plans, Beneš permutation routing, and independent replay; Boolean circuit compilation to sparse trivalent networks; checked substitutions, wire-width and trace certificates, network interchange, and better contraction plans measured on reproducible workloads.
- **Geometry and spectral research:** rational distance-constraint and finite metric obstruction certificates; supported four-point, CAT(0), six-point, and weighted wire-energy inequalities; stronger certified planar cut integration, two-error bounds, placement certificates, and structured minimum-rank bounds. Quadratic-field traces, certified dyadic rounding, and number-field approximation remain exploratory.

The modular-plane existence proof, unrestricted asymptotic tensor rank, and general adelic spectral comparison are research directions, not implemented or guaranteed algorithms. Placement work distinguishes attained optima, infima, and unresolved gaps.

## Readiness for 1.0

- Audit API consistency, field choice, errors, and resource limits; define a deliberate compatibility policy.
- Stabilize certificate formats with compatibility and malformed-input tests.
- Maintain independent mathematical oracles, reproducible benchmarks, examples, and tutorials.
- Validate a WebAssembly build; consider separate foreign-language bindings only if justified.
- Reconcile completed or superseded issues with shipped evidence while preserving research records.

Release gates retain exact-source Linux and Windows checks on stable Rust and Rust 1.85, clean package and registry installation checks, zero production dependencies, and no unsafe Rust in the core. Document which answers are exact, enclosed, or heuristic, and what the budgets cover. Small benchmarks are not universal performance guarantees.

## Mathematical references

- [Arithmetic Tensor Geometry, Volume I: Multilinear algebra and Diophantine approximation](https://drive.google.com/file/d/1FOS-PoFtr0YxukRdV9SvJzzu4BUJVFJT/view)
- [Arithmetic Tensor Geometry, Volume II: The modular plane](https://drive.google.com/file/d/1h-fTkHzh8B8temB1gvj5s6GIDwRd7Wma/view)
- [Both PDFs and the TeX sources](https://drive.google.com/drive/folders/1e5Yf121oOEzIHhhOHv9O85xL77fxs7Pi)

The December 2026 revisions credit GPT-6.3 Astra. Finite statements used in the crate are checked independently; citing the books does not independently verify their full research program.
