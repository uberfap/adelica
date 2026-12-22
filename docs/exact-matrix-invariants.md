# Exact matrix determinants and inverses

On a checked `explicit::DenseMatrix` or `explicit::SparseMatrix`, call
`determinant(field, limits)` or `inverse(field, limits)`. For example,
flatten a two-axis tensor with row axes `[true, false]`. The field choice
is explicit and can change both singularity and the inverse.

- Over Q, the determinant of an integral matrix is an exact signed
  `i128`. Inverse coefficients have reduced `i128` numerator and
  positive `i128` denominator.
- Over F₂/F₃, input coefficients are reduced modulo the characteristic.
  The determinant is a canonical residue; inverse entries use canonical
  nonnegative residues with denominator 1.
- For a square that is singular over the selected field, a completed
  determinant is zero and inverse returns `MatrixInvariantError::Singular`.
  Nonsquare, allocation, budget and arithmetic overflow are separately
  reported. Arithmetic exhaustion never becomes a guess or a change of
  field. The checked core defines the determinant of the empty square as
  one and its inverse as empty; current public tensor flattenings have
  positive dimensions.
- Determinant uses a dense `n × n` buffer; inverse uses a single
  `n × 2n` augmented elimination and a dense `n × n` output. The same
  budget covers all columns and both buffers. Logical work and cumulative
  requested element bytes do not promise a wall-clock bound. Sparse inputs
  can avoid densification if there are fewer surviving nonzeros than rows;
  otherwise this is **bounded dense** elimination, not a sparse-inverse
  accelerator. Over Q, checked intermediate overflow can occur even if a
  result fits, since the implementation uses fixed-width arithmetic.

```sh
cargo run --locked --example exact_matrix_invariants
```

The example shows the same 2 × 2 matrix invertible over Q and F₃ but
singular over F₂. Existing rank, solve and nullspace dispatch is unchanged.
