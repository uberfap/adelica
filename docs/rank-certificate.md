# Verify an exact matrix rank

Use `explicit::rank_certificate::verify_rank_certificate` to check a rank
claim independently of its producer. Pass the original checked integral dense
or sparse matrix and the field separately from the borrowed witnesses. The
verifier does not accept a reported rank or determinant.

```sh
cargo run --locked --example rank_certificate
```

- **Lower bound:** select equally many rows and columns, using strictly
  increasing zero-based indices. An invertible minor in the chosen field
  proves rank at least its order. For an integral matrix over the rationals,
  an invertible minor modulo a validated prime proves only a lower bound.
  A singular modular minor proves no rational rank drop.
- **Upper bound:** select columns of the original matrix and show that their
  span contains every column. For a rational proof, specify an integer
  numerator per basis coefficient and one strictly positive common
  denominator for each target column. The verifier checks the cleared
  equality exactly; it does not round or assume reduction to lowest terms.
  In a prime field the supplied coefficients must already be canonical
  residues for the caller-selected field.
- **Read the result:** an omitted witness leaves the corresponding trivial
  lower bound zero or upper bound the smaller dimension. Only equal bounds
  establish an exact rank. An empty matrix has rank zero by dimension; a
  zero witness for nonempty input checks every stored coefficient in the
  chosen field.

The full nonzero-width span check visits every ambient matrix cell, including
implicit sparse zeros. It allocates a basis row, not a dense copy of the input
or product. Sparse zero witnesses only need to examine stored coefficients.
One `Limits` budget covers both checks; malformed input, a false witness,
arithmetic overflow and resource exhaustion are distinguishable. Arithmetic
outside the checked fixed-width rational capacity is inconclusive, not a
fallback to modular rank. The linear-system text interchange is
separate and does not encode these witnesses.
