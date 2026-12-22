# Exact Smith normal form

For an integral m × n matrix A, elementary unimodular row and column
operations transform A to a rectangular diagonal D. The nonzero entries of D
are positive and have the divisibility order d₁ | d₂ | … | dᵣ. These invariant
factors are unique, and r is the rank over ℚ. This is the finite integer
matrix specialization of *Arithmetic Tensor Geometry*, Volume I,
Theorem 11.4 (printed p. 276; [volume](https://drive.google.com/file/d/1FOS-PoFtr0YxukRdV9SvJzzu4BUJVFJT/view)).
The implementation does not require integer factorization, use modular
approximations, or certify any of the volume's other theorems.

## Run it

```sh
cargo run --locked --example smith_normal_form
```

For diag(6, 10, 15), the factors are (1, 30, 30). For diag(1, 1, 900),
they are (1, 1, 900). Both originals have rank 3, determinant 900 and entry
gcd 1; these quantities alone do not identify their Smith forms. For example,
the gcd of the three nonzero 2 × 2 minors of the first diagonal is
gcd(60, 90, 150) = 30, which equals d₁d₂. For the second matrix it is 1.

Use `DenseMatrix::smith_normal_form` or `SparseMatrix::smith_normal_form` on
a checked explicit integral matrix (the existing storage accepts i64 coefficients). The result contains its shape, the positive
invariant factors (trailing zeros omitted) and the elementary operation tape.
This is opt-in and does not change ordinary field rank or solve. Results are
exact signed integers, not limited to `i128`. Rectangular and rank-deficient
matrices, negative entries, and all-zero matrices are valid; the zero matrix
has no positive factors and requires no operations.

## Reduction and independently replayable evidence

The first nonzero remaining position is selected in deterministic row-major
order. Row and column divisions are ordinary integer Euclidean steps:
subtracting a quotient multiple and swapping in a nonzero remainder strictly
decreases the absolute pivot. Once the pivot row and column are clear, examine
the trailing block. If an entry is not divisible by the pivot, add its row
to the pivot row. This does not change the pivot, and subsequent column
steps must decrease its absolute value. When the pivot divides the whole
trailing block, make the pivot positive and advance. Later operations touch
only the remaining axes and preserve divisibility by the previous pivot.
This proves termination in the absence of resource limits and proves the
divisibility chain; no small coefficient-growth bound is assumed.

For a separate verification, pass the declared factors and operation list
to `verify_smith_normal_form` on the original trusted matrix. The verifier
checks the positivity and divisibility order, validates each operation's
indices/nonzero coefficient, applies the operations to its own scratch
without searching for pivots, and checks every entry against the declared
diagonal (all non-diagonal entries and the trailing diagonal must be zero).
The only allowed operations are a swap of distinct axes, axis negation,
and addition of a nonzero integer multiple of an axis to a distinct
axis. Each is unimodular: swap/negate are self-inverse, and reversing
addition negates the multiplier. An individual row operation and column
operation each act only on their declared axis. Thus even a noncanonical
but valid alternate tape proves the same unique factors.

## Resource limits

Both paths use dense row-major integer scratch, even with COO input.
`SmithNormalFormLimits` caps the ambient rows, columns, entries, and operation
count. The caller's `BigIntBudget` is shared throughout a call and can also
be shared between calls. It charges matrix scans and operations, coefficient
work and normalized limb limits, and cumulative requested allocation for
matrix slots, scalar limbs and tape capacity. This is logical work and
requested allocation traffic, not a process memory or runtime guarantee.
The checked replay and generation APIs return typed failures and never a
partial diagonal, a partial tape, or a verified result on exhaustion. The
witness is a typed in-memory value; no interchange schema or asymptotic
performance claim is made.
