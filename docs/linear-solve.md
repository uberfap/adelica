# Exact linear systems from explicit tensors

Run `cargo run --locked --example linear_solve` from the repository.

Use `DenseMatrix::solve` or `SparseMatrix::solve` with one integral right-hand
side and `Field::Rational`, `Field::F2` or `Field::F3`. Build the matrix with
the usual tensor `flatten` methods; the RHS length must equal the row count.
`LinearSystem::Inconsistent` means the coefficient rows reduced to a
contradiction. An error instead indicates malformed input, arithmetic
overflow or exhausted resource limits.

A consistent result returns the coefficient rank, increasing pivot and free
columns, a particular solution with free coordinates zero, and one kernel
basis vector per free column. It uses normalized numerator/denominator
pairs over Q and residues with denominator one over F2/F3. Add any linear
combination of the basis vectors to the particular solution to recover the
full affine solution set. `nullspace` does the homogeneous solve without
requiring a separate caller-allocated zero RHS.

The example solves `2x + y + z = 1, 2y = 1`. Over Q its solution set is
`(1/4, 1/2, 0) + t(-1/2, 0, 1)`. Over F2 the same RHS is inconsistent.

Both input formats use checked, bounded dense reduced elimination. The
augmented scratch and explicit dense nullspace output are subject to entry,
byte and work limits. The existing sparse rank optimization is unchanged.
Checked i128 intermediate overflow can occur even for a solvable rational
system; the call then returns an error, never a partial or modular answer.
