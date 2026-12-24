# Bounded modular reconstruction

`modular_reconstruction::ModularReconstruction` combines exact residues
under distinct validated `explicit::PrimeField` moduli. With current
representative x in [0,M), a new residue r modulo p uses the correction
t = (r - x) / M in Fₚ, then replaces x with x + tM and M with Mp.
The two checked integer results and the retained observation are committed
only after successful admission. Budget consumption is not rolled back.

- **Signed integer:** the caller supplies an explicit nonnegative magnitude
  bound B. Require M > 2B, then select x or x - M only if it lies in [-B,B].
- **Rational:** the caller supplies a u64 numerator-magnitude cap N and a
  positive u64 denominator cap D. Require M > 2ND using arbitrary-precision
  products. Reduced fractions under these bounds cannot have the same
  residue unless equal, since the difference of cross-products has
  magnitude at most 2ND. The bounded Euclidean method finds the first
  remainder at most N and checks the corresponding denominator and
  normalization. See [Monagan, section 2](https://www.cecm.sfu.ca/CAG/papers/MQRR.pdf)
  for completeness under the strict bound.
- **Independent replay:** signed values are reduced directly under each
  retained prime; fractions are checked by exact cross-multiplication there,
  and their denominators must be nonzero in every retained field.

Insufficient modulus is different from finding no candidate in bounds.
Neither condition, nor resource exhaustion, returns a partial answer.
The caller can share one `BigIntBudget` across the full residue pipeline;
the additional retained count cap is explicit. Modular input is exact,
not evidence of an unbounded rational value without a known size bound.

## Exact matrix determinant

`determinant_reconstructed` on a checked dense or sparse integral matrix
proves an integer magnitude bound from the product of row 1-norms
(by Hadamard's inequality and the 1-norm dominating the 2-norm).
It evaluates the determinant modulo supplied primes only until their
product exceeds twice that bound, then reconstructs and replays the
result. A zero row requires no primes. The count cap and matrix limits
for each prime bound the modular eliminations separately from the shared
integer budget. The row bound is deliberately conservative; an insufficient
prime sequence produces a typed failure rather than a guess.

This is opt-in. There is no automatic strategy selection, prime generation,
general matrix solve, benchmark speedup claim, or change to existing
matrix dispatch.

```sh
cargo run --locked --example modular_reconstruction
python tools/modular_reconstruction_oracle.py --check
```

## Validated Laplacian-minor bound (development)

The additional `determinant_reconstructed_laplacian_minor` methods on dense
and sparse integral matrices validate the entire square matrix for
symmetry, nonpositive off-diagonal entries and nonnegative diagonal
dominance. This structure is positive semidefinite, since its quadratic
form is a sum of nonnegative weighted squares of coordinate differences
and single-coordinate squares. Gram-Hadamard bounds the determinant by
the product of the diagonal entries, often reducing the number of prime
eliminations compared to the general row 1-norm bound. The ordinary
determinant reconstruction path is unchanged, and the special method
never silently falls back on a validation error. Sparse validation
uses only stored entries; modular determinant elimination can still
require bounded dense scratch.

For instance, on the three-cycle reduced cofactor, the determinant is
three and the diagonal bound is four. Modulus five alone is insufficient
even if its residue is three; supplying primes five and seven meets
the strict uniqueness threshold.

```rust
use tensor_geometry::bigint::{BigIntBudget, BigIntLimits};
use tensor_geometry::explicit::{DenseTensor, Limits, PrimeField};
use tensor_geometry::modular_reconstruction::DeterminantReconstructionLimits;
let limits = Limits::default();
let matrix = DenseTensor::new(&[2,2], &[2,-1,-1,2], limits)?
    .flatten(&[true,false], limits)?;
let fields = [PrimeField::new(5)?, PrimeField::new(7)?];
let mut budget = BigIntBudget::new(BigIntLimits::default());
let result = matrix.determinant_reconstructed_laplacian_minor(
    &fields, DeterminantReconstructionLimits::default(), &mut budget
)?;
assert_eq!(result.determinant().try_to_i128(), Some(3));
assert_eq!(result.magnitude_bound().try_to_i128(), Some(4));
assert_eq!(result.modular().congruences().len(), 2);
```

The [weighted spanning-tree and critical-group case study](research/graph-spanning-trees.md)
derives the exact bound, compares actual prime passes, uses independent
fraction-free integer determinant and GCD-of-minors checks, and explains
why congruence replay requires a valid bound on the trusted problem.
