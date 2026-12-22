# Exact linear algebra certificates

`tensor_geometry::explicit::linear_algebra_certificate` verifies candidate
solutions, inverses and inconsistency witnesses from another solver. The
receiver supplies the original signed integral matrix, its field, and (where
needed) the integral right hand side. No elimination, claimed rank or claimed
arithmetic result is needed.

| Claim | Exact check |
| --- | --- |
| Solution | A coefficient vector x, with Ax = b. This proves existence, not uniqueness. |
| Inverse | A square candidate X for square A, with AX = I. Over a field this proves the two-sided inverse. The problem has no right hand side. |
| Inconsistency | A row functional y, with yᵀA = 0 and yᵀb ≠ 0. |

Use `verify_linear_algebra_certificate` for direct checking and
`replay_linear_algebra_certificate` to validate text and independently check
its witness. Encoding or decoding on its own does not verify the identity.
Use `LinearValue::from_ratio` for reduced rational coefficients and
`PrimeField::new` to select a validated prime modulus. In a prime field the
matrix and right hand side are reduced only for arithmetic; the file still
binds their exact signed input integers. Witness values must already be
canonical residues. Rational intermediates use checked i128 arithmetic, so
overflow is a typed error rather than a verdict.

The verifier uses one row, column or right-hand-side accumulator vector and
never densifies a sparse coefficient matrix. To check a square inverse it
scans the matrix once per inverse column. Resource limits include the
candidate vector or matrix length, accumulator bytes and logical arithmetic
work. Rank proofs, uniqueness proofs for a particular solution, and witness
synthesis are outside this version.

## Canonical text v1

The receiver compares every field, dimension, nonzero entry and right-hand-side
entry to its already checked problem. It does not construct a problem from the
file. Dense and sparse matrices with the same integral entries have the same
binding. Matrix offsets are zero-based, strictly ascending and row-major.
Zeros are omitted from the matrix binding. Vector values and inverse entries
include all entries in original order; inverse entries use row-major order.

```text
document := tensor-geometry-linear-algebra 1
            field (rational | prime modulus)
            matrix row-count column-count nonzero-count (offset integer){nonzero-count}
            right-hand-side (absent | present count integer{count})
            (solution | inverse | inconsistency) witness-count value{witness-count}

value with rational field := numerator denominator
value with prime field    := residue
```

All tokens are ASCII. Canonical output uses single spaces and a final line
feed; readers also accept ASCII whitespace between tokens. Integers are
minimal decimal tokens without a plus sign, leading zeroes, or negative zero.
The integral matrix and right hand side contain i64 entries. Rational
numerators and denominators fit i128; denominators are positive, and each
fraction is reduced. Prime residues are in the range from zero (inclusive)
to the selected modulus (exclusive). Extra tokens are rejected. The file
contains no rank, reported output coordinates of a product, or numeric
acceptance flags.

The encoder and decoder bound text bytes, token count, token width and logical
work. The decoder compares the witness count to the trusted shape and checks
for enough tokens before allocating the witness. Text and exact replay each
receive a separate copy of the exact limits. Encoding measures the canonical
text first, then reserves exactly that many output bytes through the explicit
allocation budget. Both passes charge work. Errors distinguish malformed
data, unsupported version, problem mismatch, witness shape, false identity,
arithmetic overflow and resource limits.

## External solver example

```sh
cargo run --locked --example linear_algebra_certificate -- --emit > linear-algebra-certificate.txt
cargo run --locked --example linear_algebra_certificate -- --check linear-algebra-certificate.txt
```

The example binds the diagonal matrix with entries 2 and 3, right hand side
(1, 2), and the rational field. The checked solution is (1/2, 2/3). An
external solver can produce the same certificate without using the Rust solver.
