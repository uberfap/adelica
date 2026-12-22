# Congruent-lift rank and finite-place profiles

For a checked integral matrix A and an admitted positive integer modulus
q ≥ 2, the minimum rational rank of an integral B satisfying B ≡ A mod q
is determined by the positive invariant factors of A. This is a minimum
over integral representatives, not a rank over the composite ring.
No runtime factorization is used.

`SmithNormalForm::minimum_congruent_rank` reuses a computed Smith form.
`verify_minimum_congruent_rank` checks an externally supplied positive
diagonal and tape against the caller's original dense or sparse matrix.
The optional `reconstruct_minimum_congruent_lift` does that replay, builds the
modified diagonal in bounded exact scratch, undoes the same checked tape,
and independently compares every output residue to the original input.
Output coefficients are bounded signed integers in dense row-major order.

## Why the answer is exact

Write U A V = D, using unimodular integral changes of basis and positive
Smith entries d₁ | d₂ | … | dᵣ. Let s be the count of dᵢ not divisible by q.
For the upper bound, zero out the divisible entries of D and undo U and V.
This preserves entrywise congruence and gives rational rank s.

If s > 0, some pᵃ dividing q has vₚ(dₛ) < a. By divisibility, the first s
factors all have valuation below a. Any eligible B differs from A by a
matrix divisible by q, hence U B V differs from D entrywise by a multiple
of pᵃ. In its leading s × s minor, divide row i by p^(vₚ(dᵢ)). The resulting
integer matrix reduces modulo p to a diagonal with nonzero diagonal entries,
so its determinant is nonzero. Thus rank(B) ≥ s. The prime power is only
used in this argument: the implementation tests divisibility by q directly.

For a caller-supplied validated prime, `PadicRankProfile` records the
nondecreasing valuations of the positive diagonal factors and reports the
zero tail separately. At precision a, count valuations below a to get the
minimum integral lift rank modulo pᵃ. Precision one is the usual rank over
the prime field. No prime powers need to be constructed to query the profile.

For a rational rank cap k, the optimum p-adic operator-norm error is zero
if k is at least rank(A), and otherwise p^(-vₚ(dₖ₊₁)). The operator norm here
is the maximum p-adic absolute value of all matrix entries. Integral
unimodular changes are isometries, since those changes and their inverses
have integral coefficients. Truncating the diagonal at rank k attains the
displayed error integrally. A strictly smaller error would make the
leading (k + 1)-square minor nonsingular by the same row-scaling argument
in the rational numbers integral at p. The profile returns that error
symbolically, not a floating-point estimate or a general p-adic solver.

This finite algorithm is motivated by [Volume I, Proposition 11.8 and
Corollaries 11.10–11.11, printed pages 278–280][volume]. The implementation
does not verify broader results in the AI-authored book.

```sh
cargo run --locked --example congruent_rank
```

For example, diag(6,10,15) has positive Smith factors (1,30,30), so its
least lift ranks are one modulo 30 and three modulo 900. With factors
(1,1,900), those ranks are two and two instead. And diag(2,2) has least
lift rank two modulo four even though its determinant vanishes modulo four.

Every proof replay and integer calculation is charged to the caller's
shared budgets. Smith limits bound dimensions and tape size; the bigint
budget caps normalized limb counts, cumulative work and requested
allocation. Exceeding any budget returns an error, not a partial result.
Rank and valuation queries can succeed even when a dense explicit lift
would cost too much. Coefficients already stored as inputs are borrowed.

[volume]: https://drive.google.com/file/d/1FOS-PoFtr0YxukRdV9SvJzzu4BUJVFJT/view
