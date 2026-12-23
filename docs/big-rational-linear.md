# Exact arbitrary-precision rational linear systems

The development-source module
[`explicit::big_rational_linear`](../src/explicit/big_rational_linear.rs)
solves and replays dense rectangular systems (Ax=b) over ℚ, using existing
[`BigRational`](big-rational-tensor.md) coefficients rather than the
fixed-width `LinearValue`. Use `BigRationalDenseTensor` with shape
`[rows, columns]` and a slice of exactly `rows` right-hand-side values.
Both dimensions are positive. All arithmetic is checked and exact.

The solver returns the coefficient rank, increasing pivot columns, a
complete elementary row-operation tape, and either:

- **Consistent:** the particular solution with all free coordinates zero,
  increasing free-column indices, and a basis for the entire nullspace.
  The basis is a flat, vector-major buffer: each basis vector has
  `columns` entries. Vector (i) has value 1 at `free_columns[i]` and
  value 0 at the other free coordinates. Every solution equals the
  particular solution plus a rational linear combination of these vectors.
  The system is uniquely solvable exactly when the free-column list is
  empty. The zero matrix with zero right-hand side has rank 0 and the
  standard coordinate basis as its nullspace.
- **Inconsistent:** the first zero coefficient row with nonzero transformed
  right-hand side, in the final row order. The returned rank still refers
  to the coefficient matrix (not the augmented matrix).

The [runnable example](../examples/big_rational_linear.rs) finds a
wider-than-i128 solution to a 2-by-3 system, replays its certificate,
then contracts the original matrix with both the particular vector and
the kernel vector. Neither computation narrows any coefficient.

```sh
cargo run --locked --example big_rational_linear
```

## Verification contract

A row-operation tape is an in-memory certificate, not a serialized trust
claim. Replay begins with exact copies of the caller's trusted matrix
and right-hand side. Every row transformation is invertible: distinct-row
swaps, nonzero row scales, and adding a multiple of a distinct source row.
Then replay independently inspects all coefficient rows. It requires
leading ones in strictly increasing columns, zeros in each pivot column
outside its pivot row, and all zero rows last. In particular it never relies
on a claimed pivot list, rank, solution or inconsistency flag supplied by
a prover.

Those conditions give the unique coefficient reduced row echelon form,
whose pivot count is the matrix rank. Because the augmented system was
transformed only by invertible operations, a zero row with nonzero
right-hand side rules out every solution; otherwise solving each pivot
coordinate in terms of the free coordinates yields exactly the described
affine space. No claim of global proof-system independence from the
shared scalar arithmetic implementation is made.

A different valid operation tape can certify the same matrix, and for
inconsistent systems a different tape may yield its contradiction in
another row. The replay derives rather than trusts the outcome. If an
external caller also supplies claimed output, compare it with the
replayed result. Replaying a tape against a changed matrix or right-hand
side either fails or derives the actual outcome of that changed system;
the tape itself does not contain a problem identifier. There is no new
text interchange format, and existing certificate formats are unaffected.

## Bounded computation and limitations

Both `solve_big_rational` and `replay_big_rational_linear_system` accept
per-call explicit tensor limits and a caller-owned integer budget. The
first admits the augmented matrix, pivot and free-column lists, operation
count and buffer headers, and output vectors. Elimination preflights a
conservative tape capacity `min(rows, columns) * (rows + 1)`, even if
the actual tape is smaller. Replay admits the supplied tape length without
copying its operation buffer. The explicit work counter charges row and
column scans, row operations, output construction and canonical-form
checks. The integer budget separately charges all coefficient limb copies
and arithmetic scratch; even a factor applied to an all-zero row must
fit the limb cap. Both return resource counters for the completed call;
failed charges never refund prior work. Limits bound logical credits
and requested buffer bytes, not CPU cycles or resident memory.

The solver uses a deterministic first-nonzero-pivot Gauss–Jordan algorithm,
not a coefficient-growth optimal or fraction-free path. Intermediate
numerators, denominators, scratch or the full kernel basis can exhaust
the budget even when a more compact or differently ordered computation
would fit. Any failure is typed and returns no partial solution, rank
or certificate. This opt-in API does not change fixed-width solving,
sparse elimination, existing certificate formats,
or automatic default dispatch. See the [square determinant and inverse guide](big-rational-square.md)
for the separate optional inverse workflow and its direct verifier.

## Independent tests

[`tools/big_rational_linear_oracle.py`](../tools/big_rational_linear_oracle.py)
regenerates 85 deterministic fixtures using Python Fraction, exhaustive
small minors for canonical pivot columns and Cramer's rule for particular
and kernel vectors. The Rust suite separately multiplies back, verifies
external tapes, tests rectangular and rank-deficient cases, malformed
operations, incomplete reduction, changed trusted input, and exact versus
one-unit-short resource limits.
