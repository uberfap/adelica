# Exact arbitrary-precision rational determinants and inverses

The development module [`explicit::big_rational_linear`](../src/explicit/big_rational_linear.rs)
builds on the bounded rectangular solver and its checked scalar substrate.
Pass a positive square `BigRationalDenseTensor` to
`analyze_big_rational_square`. The two modes are `DeterminantOnly` and
`DeterminantAndInverse`. Both report the exact coefficient rank and
signed, reduced rational determinant with a row operation tape. The
inverse status unambiguously distinguishes a singular matrix, an
invertible matrix whose inverse was not requested, and the actual
inverse in ordinary dense rational tensor storage. No fixed-width
conversion, field substitution or floating-point approximation occurs.

## Certificate proof and direct verification

Each replayed elementary row operation is invertible. Let E be their
ordered product, so the verifier computes R = EA on the trusted input
A. It independently checks every coefficient row for reduced row echelon
form. If the pivot count is smaller than the square order, A is singular
and its determinant is zero. No identity matrix is allocated even when
the caller requested the inverse.

Otherwise R = I. A swap multiplies the determinant by −1, adding a
multiple of a distinct row preserves it, and scaling by a nonzero
factor s multiplies it by s. Hence det(A) = (−1)^swaps / product(s).
The implementation divides by the scale factors in tape order and
accounts for each swap. It does not trust a determinant claim or an
externally supplied pivot count.

If requested at full rank, replay the verified operation tape on I under
the same cumulative limits. This derives E = A⁻¹, because EA = I and
both matrices have the same finite square order over ℚ. The operation
tape alone does not store a matrix identifier; the caller must supply
the trusted input. Different valid tapes can establish the same
outcome. For a supplied inverse candidate without a tape,
`verify_big_rational_inverse` independently checks A times candidate = I
by exact scalar products, which also implies the opposite identity for
square matrices over a field. It needs no dense product buffer.
A bad coordinate is reported as an error without a certification claim.

## Limits

Per-call explicit tensor limits admit the copied coefficient matrix,
logical row and column work, and owned headers. The generator
conservatively reserves order * (order + 1) operations, even for
low-rank input. A replay admits the supplied tape length. Determinant
factors and optional identity replay share the caller's integer
limb/work/byte budget with coefficient reduction; borrowed limbs are
admitted, including unused zero-row tape factors and candidate inverse
coefficients that do not contribute to any nonzero product.
An exact result can still exceed configured intermediate or allocation
limits; no partial rank, determinant or inverse is returned on error.
The limits bound cumulative logical credits, not peak memory or CPU time.

No fraction-free, modular or sparse elimination backend, new interchange
format, or changed default fixed-width matrix dispatch is introduced.

## Reproduce

```sh
cargo run --locked --example big_rational_square
cargo test --locked --test big_rational_square --test big_rational_linear
python tools/big_rational_square_oracle.py --check
```

The example requires a nontrivial row swap and returns a fractional
determinant with a numerator wider than i128. It independently replays
the tape and multiplies both inverse identities. A separate Python
Fraction oracle calculates determinants by the Leibniz formula, rank by
maximal nonzero minors, and inverse entries by adjugate cofactors for
80 versioned independent matrices. Rust tests check both modes, replay,
invalid tapes, singularity, altered input, wrong inverses, and exact vs
one-unit-short resource limits.
