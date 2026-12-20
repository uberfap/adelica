# Certified planar cost experiment

Refs #75 and #66. This is a standalone dependency-free research package, not a production feature or release gate.

## Scope

- Treat each finite input coordinate and output endpoint as the exact dyadic value represented by its binary64 bits.
- Enclose Euclidean distances through exact squared comparisons, and convex-hull semiperimeters through exact sums of outward dyadic endpoints. Do not rely on ordinary `hypot`, `sqrt` or platform libm accuracy.
- Enclose positive integer binary logarithms via fixed-point rational arithmetic with a proved series remainder. Use these and monotone real inequalities to bound checked planar expression costs. General mixed-cost block sums can yield wide bounds; a tight transcendental evaluator is not claimed.
- Distinguish invalid inputs, proved overflow beyond the greatest finite binary64 value and a bound that cannot resolve a finite upper endpoint.
- Verify adversarial cases against an independent reference, on both Linux and Windows and at the Rust 1.85 baseline. Keep changes outside the production package unless separately reviewed.

Algorithm proofs, test evidence, and measured limitations will follow on this branch. Existing `adelica` cost functions remain unchanged.
