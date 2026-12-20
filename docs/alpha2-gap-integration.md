# Alpha.2 integration and evidence

Refs #66. Clean baseline: main `5d54457b2c0d637ae1fc6c775a148d519b2cf4ed` after the verified alpha.1 release. Stable 0.2.0 remains the default. Keep the #71 cut prototype, #73 entropy prototype and #62/#64/#69 proof branches traceable.

## Interfaces

1. **Planar geometry** (#61): ordered `&[Point]`, canonical unordered cut masks (first site false), explicit resource caps and deterministic output. Positive support is an exact decision; an unavailable numeric mass is not zero. Keep bounded exhaustive enumeration independent as a reference. A truncated enumeration is not a complete integral or an equality witness.
2. **Gap analysis** (#61): use the real arena and each node's own restricted cut. On an inactive placement the rank is one and no local block-law entropy is charged. Keep exact ranks and proportionality witnesses separate from estimated cut mass, integrals and KL terms. Combine weighted contributions along reachable DAG paths, including repeated occurrences. Explicitly signal unavailable estimates or unresolved witness work; do not infer equality from a nearly zero rounded gap.
3. **Sensitivity** (#47): one shared grouped policy kernel for evaluation and frozen-policy loss; log probabilities and reach prevent premature underflow. Reject mismatched labeled topology before comparing relocations. Keep graph and scalar sensitivities distinct from coordinate derivatives at nonregular geometry.
4. **Exact minimum search** (#76): the theorem covers independent shared-index products only. Optimize the exact factorized rank through proved comparisons, not rounded logs. Separate limits and deterministic witnesses from legacy exhaustive behavior.
5. **Certification** (#75): publish only rigorously established enclosures for a supported subset. Arbitrary platform transcendental accuracy is not a proof. Distinguish exact values, estimates, interval enclosures, unrepresentable or unresolved outputs and quadrature error.
6. **Independent validation**: real small dense tensors, independent angular/reference arithmetic, deterministic stress, reproducible benchmarks and Rust 1.85 compatibility. Root owns shared exports, docs, manifest and release gates. Proofs concern the explicit benign structured model.

## Acceptance examples

The 3–4–5 triangle full-block sum of padded binary AB and AC has singleton ranks 4, 3, 3 and masses 1, 2, 3 in A/B/C order. Spectral ≈ 9.514432543290734, integrated log rank ≈ 9.924812503605780, strict gap ≈ 0.410379960315047. Two identical AB blocks attain equality at 9. Explain both with a runnable integrated example, not solely a comparison of two rounded scalars.

For the full-block sum of padded binary AB and CD on four sites, choose cuts AC and AB. Their intersection is A and union is ABC. The two child rank profiles produce exact sum ranks 4, 2, 3, 3. Thus 4 × 2 < 3 × 3, refuting log-rank submodularity for the full expression grammar. Do not silently use the polynomial minimum-only solver on that input.

## Release gate

Require exact-candidate Linux and Windows CI, strict Clippy and rustdoc, debug/release tests, independently verified oracles, and downstream package checks. The flagship gate is an integrated spectral-gap diagnostic on real expression DAGs with the acceptance example. Include verified minimum-only and certification functionality only if ready; leave incomplete work outside the release. Publish alpha.2 only after genuine checks; do not publish stable 0.3.0 in this batch.
