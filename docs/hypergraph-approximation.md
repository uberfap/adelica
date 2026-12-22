# Conditional hypergraph cut-rank bounds with two errors

`hypergraph_approximation::bound_hypergraph_approximation_cut_rank` works on a
checked `TensorProduct` of independent shared indices and a specified cut.
It does not allocate entries of the reference tensor, and it does not take
a candidate decomposition. It gives a finite lower bound on the rational
cut rank of **every** approximation satisfying these hypotheses:

- The identity is Y = Z + G + L in the independent shared-index basis of Y.
- The entries of Z are integral after multiplication by 2^b, with b ≥ 0.
- The entries of G are integer multiples of 2^q, with q ≥ 1.
- The Frobenius norm of L is at most ε times the Frobenius norm of Y, with a
  caller-supplied exact rational upper bound 0 ≤ ε < 1.

The caller supplies the last three hypotheses. The output neither verifies
them for particular tensors nor asserts that an approximation exists. Site
coordinates have no effect. Multiple independent indices with the same
support are allowed; correlated indices and general tensors are not.

## Finite proof and integer rounding

The source is *Arithmetic Tensor Geometry, Volume I: Multilinear algebra and
Diophantine approximation*, December 2026, Lemma 4.5, Theorem 4.6 and Remark
4.8 (printed pages 77–78). Theorem 4.13 applies the same obstruction across
cuts (printed page 82); this API does not claim its separate geometric
integration or network upper bound.

1. The reference cut rank r is the product of crossing index cardinalities.
   After permuting rows and columns, the nonzero part of the flattening of Y
   repeats identity blocks of order r, one for each pair of side-only label
   assignments. They occupy disjoint entries and have equal squared norm r.
   At least one such block has squared residual norm at most ε²r. This is a
   proof of existence of a suitable submatrix, not a step taken by the code.
2. On that block B = I - L₀ = Z₀ + G₀, let s = rank(B) and P be the
   orthogonal projection onto the complement of the kernel of B.
   Summing over orthonormal bases of the kernel and its complement gives
   ||I - B||² = r - s + ||P - B||². Thus
   s ≥ ceil((1 - ε²)r), and ||P - B||² ≤ ε²s. In particular
   ||B|| ≤ (1 + ε)√s, using Frobenius norms.
3. Choose a nonzero s-minor of B. The arithmetic-geometric mean inequality
   for its squared singular values bounds its absolute determinant by
   (1 + ε)^s. If R is the cut rank of Z, determinant multilinearity after
   scaling by 2^b shows each nonzero term uses at least s - R rows from
   the divisible error when R ≤ s. Each such row contributes divisibility
   by 2^(q+b). Thus the absolute determinant of the minor before scaling
   is at least 2^(qs - (q+b)R). If R > s, the lower bound is automatic.
4. For a checked upper endpoint u of log₂(1 + ε), these inequalities give
   R ≥ ceil(ceil((1 - ε²)r) × (q - u)/(q + b)). Both ceilings are taken with
   bounded exact integer arithmetic; no 2^b or 2^q is formed for this
   computation.
5. The same block also gives R ≥ r - floor(4^b ε²r): I - G₀ has odd
   determinant, so r ≤ rank(Z₀) + rank(L₀). Any nonzero entry of L₀
   has magnitude at least 2^(-b), since both I - G₀ and 2^b Z₀ have the
   claimed integrality. Thus rank(L₀) cannot exceed 4^b ε²r. The code only
   forms a shifted residual numerator if it can improve this bound, uses
   the stronger of the two lower bounds, and returns full reference rank
   when ε = 0.

A proposed logarithm upper endpoint p/t is checked by comparing the integer
powers (d+n)^t and d^t × 2^p for ε = n/d. A false proposal is rejected.
Without a proposal, the code checks a grid of denominator at most 16,
limited by the exponent cap. Both paths can use the stronger elementary
upper bound min(3ε/2, (1+ε)/2): the first follows from ln(2) ≥ 2/3 using
the positive series for ln(2), and the second from the tangent at ε = 1
with ln(2) ≤ 1. This keeps the upper endpoint below one even for residual
bounds very close to one. All exponent, limb, byte and work admissions are
bounded. Arithmetic exhaustion is inconclusive, not a proof of any rank.

Run `cargo run --locked --example hypergraph_approximation` for r = 16,
b = 1, q = 2, ε = 1/2. It certifies a conditional cut-rank lower bound
of 6 after checking the exact logarithm comparison (3/2)^5 ≤ 2^3.
