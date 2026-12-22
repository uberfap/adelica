# Exact linear algebra over u64 prime fields

`explicit::PrimeField::new(p)` validates any unsigned 64-bit prime.
Non-prime moduli fail with `PrimeFieldError::NotPrime`; division by a
value equivalent to zero fails with `PrimeFieldError::ZeroDivisor`.
Scalar arithmetic takes u64 representatives, produces canonical residues
in 0..p, and provides separate exact reduction of signed i64 coefficients.
Products and sums fit u128 before reduction. This is not a constant-time API.

Validation screens smaller prime divisors, then applies the first twelve
prime bases 2 through 37. Theorem 1.1 of
[Sorenson and Webster](https://arxiv.org/abs/1509.00864) gives the least
strong pseudoprime to all twelve as 318,665,857,834,031,151,167,461,
above the u64 domain. The test is therefore deterministic on its entire
advertised input type.

On a checked `explicit::DenseMatrix` or `explicit::SparseMatrix`, use
`rank_prime`, `solve_prime`, `nullspace_prime`, `determinant_prime`, or
`inverse_prime` with that field and a `Limits` value. A single shared
budget covers input conversion, scratch, elimination, pivot-inversion work,
and all selected output. Rank on COO removes rows and columns that become
zero in the chosen field before any dense scratch. Solve/nullspace,
determinants, and inverses may need ambient dense scratch; an insufficient
sparse nonzero count can prove singularity without densifying. The inverse
and kernel outputs are dense. No result is partial on budget exhaustion.
The old Q/F₂/F₃ entry points and their optimized dispatch are unchanged.

For an integral matrix, modular rank is a certified **lower bound** on its
rational rank: a minor nonzero modulo p has a nonzero integer determinant.
A modular rank drop does not by itself determine rational rank. This API
does not reconstruct rational results or combine moduli.

```sh
cargo run --locked --example prime_field_linear_algebra
```
