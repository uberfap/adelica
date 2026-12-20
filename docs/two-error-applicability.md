# Strict two-error applicability

Theorem 1.1 of [Arithmetic tensor geometry][paper] has the strict
hypothesis α + β < 1. For a nonzero independent copy product, write N for
the exact support size (sum of squared entries), R for the supplied
absolute residual norm, and w = q/(b+q), with b ≥ 0 and q ≥ 1. Then

    α + β < 1  ⇔  log₂(1 + 3R/√N) < w
               ⇔  9R² < N (2^w − 1)².

The evaluator checks this comparison separately from the reported
numeric estimate. A positive residual is admitted only if an upper
enclosure for the left side is strictly below a lower enclosure for
the right. Overlapping enclosures leave the budget unresolved and
return the same error variant as an exhausted budget. This can
reject valid inputs close to the boundary; it cannot turn that
uncertainty into a claim of applicability.

## Enclosure details

- The input binary64 values denote their stored values. Basic
  nonnegative binary64 operations are enclosed by taking the
  adjacent floating values outward. Positive `u64` and `u128` to
  binary64 conversions are bracketed the same way. All cast and
  normalization exponents have explicit finite ranges.
- To enclose `2^w − 1`, first enclose `w ln(2)`. The adjacent floats
  around the binary64 constant for ln(2) bracket the exact log:
  this can also be verified using
  `ln(2) = 2 Σₖ 3^(−2k−1)/(2k+1)`, with its positive tail at most
  9/8 times the first omitted term. Keep the 24 positive terms of
  the exponential minus one. For x in [0, 0.7] its tail is below twice
  the first omitted term, because subsequent term ratios are below 1/2.
  At b = 0 the threshold factor is exactly one.
- Represent each side by a significand interval and a separate binary
  exponent. Multiplying support cardinalities never requires converting
  the full support to an integer or float. Powers of two used to
  normalize upper significands are exact; lower normalization rounds
  outward. Subnormal absolute inputs are first scaled into the normal
  range exactly. Log₂ inputs split into integer and fractional parts
  and use the same exponential enclosure. The very-loose ±2^80 log
  cutoffs are safe: the reference support has at most `usize::MAX`
  factors less than 2^32 on supported platforms, and w is above 2^-65.
- The reported terms still use ordinary binary64 estimates. This routine
  neither checks that the caller supplied a correct residual and
  decomposition nor encloses the output of the two-error expression.

A unit-length wire of dimension 225 and absolute residual 5 with b = 0
and q = 1 gives equality in the strict test. Comparing rounded logarithms
alone previously admitted this case on Linux.

[paper]: https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf
