# alpha.3 integration and verification

Baseline: `852e8a726eddcf6ac3b01a8a627f863a2e0874dc` (published 0.2.0-alpha.2).
Target: a validated 0.2.0-alpha.3 candidate, not an automatic release.

| Track | Issue | Acceptance focus |
| --- | --- | --- |
| Support counts | #29 | Exact products and independent 0/1 support enumeration |
| Weighted spectral sums | #30 | Placement hypotheses, counted expansions and numerical extremes |
| Weighted block ranks | #31 | Canonical exact limbs, independent integer arithmetic and the two-site identity |
| Two-error evaluator | #32 | Derived placement/entry data, stable errors and explicit theorem preconditions |
| Spectral extensions | #33 | Primary definitions, proof limits and isolated experimental code |
| Independent oracles | #34 | Explicit tensors, independent matrix computation and reproducible discrepancies |

## Shared contracts

- Weighted blocks use positive `std::num::NonZeroU128` counts. A zero
  multiplicity is not silently accepted as a positive block.
- Support cardinality is the number of nonzero entries, not the ambient entry
  count. For an unweighted copy-label product, each independent label makes
  one shared choice, even when it touches several sites. The Frobenius norm is
  the square root of that exact support cardinality.
- The weighted spectral identity is evaluated at one common placement with
  disjoint blocks at every site. Where the scale is positive, multiplicities
  weight the unlogged values. This does not evaluate arbitrary tensors or
  ordinary sums at fixed dimensions.
- The two-error result evaluates the stated expression under the caller's
  reported error and arithmetic hypotheses. It is not a certificate that an
  arbitrary decomposition satisfies them.
- Use [Arithmetic tensor geometry](https://github.com/openai/math/tree/main/preprints/Arithmetic-tensor-geometry-December-11-2026)
  as the primary reference, especially Theorem 1.1 and §3.2. Preserve exact
  integer quantities and distinguish binary64 estimates from certified bounds.

## Integration gates

Review exact component commits independently before integrating. Use
`integration/alpha3` for shared exports, packaging and public documentation.
Keep new research isolated unless its assumptions, proof and tests support
integration. Record Linux and Windows CI for the exact combined commit and
verify the resulting main commit. Run format, strict Clippy, debug and release
tests, rustdoc, package listing/build, clean package consumer, independent
oracles, executable examples, and relevant reproducible benchmarks. The
release decision remains separate.

## Candidate checkpoint

The production candidate incorporates #36–#40. Research #41 remains an
isolated experiment. The locally validated code snapshot had 109 passing
tests and doctests in both debug and release, regenerated the Decimal
oracle fixtures, built a 43-file package and ran seven packaged examples.
The baseline had 74 tests and doctests. No version was published.

For reproducible performance checks, run the following from the repository
root. The benchmark figures compare identical outputs on the stated
repeated-block fixtures, not arbitrary tensor workloads.

```sh
cargo run --locked --release --example spectral_counted_bench
cargo test --release --locked --test independent_oracles weighted_rank_vs_expansion_timing -- --ignored --nocapture
```
