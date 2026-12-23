# Exact rational tensor execution

Use [the rational tensor module](../src/explicit/rational_tensor.rs) to feed
reduced exact fractions into the checked contraction pipeline, including
coefficients returned by the existing rational inverse and solver.

- `RationalDenseTensor` stores every coefficient in row-major order.
- `RationalSparseTensor` stores nonzero coefficients at strictly increasing
  row-major offsets. Its constructor accepts arbitrary-order coordinates and
  rejects duplicates, explicit zeros and invalid coordinates.
- Both use the existing `LinearValue` type: a reduced signed `i128` numerator
  and positive `i128` denominator. `LinearValue::from_ratio(n,d)` returns
  none for a nonpositive denominator. No coefficient ever narrows to i64 or
  passes through floating point.
- `from_signed` embeds signed tensor coefficients as exact integers.
  A `LinearValue` obtained from an F₂/F₃ solver is a residue, not an ordinary
  rational solution; the constructor interprets supplied entries over ℚ
  and cannot infer their provenance. Check a solver/inverse's field first.
- Shape extents must be positive, the full volume must fit `usize`, and an
  empty shape denotes a scalar (one dense entry or an implicit sparse zero).

```sh
cargo run --locked --example rational_tensor_execution
```

This example inverts the integer matrix [[2,1],[1,2]] over ℚ. The inverse's
coefficients are ±1/3 and 2/3; its multiplication with the original gives the
identity in both storage modes. It also checks the solution (2/3,-1/3) against
the original RHS (1,0). Sparse identity output omits the canceled off-diagonal
entries.

## Pairs, networks and budgets

Call `contract` with pairs of equally sized left and right axes. Axes may
not be repeated. Output axes are unpaired left axes followed by unpaired
right axes, in their original order. Empty pairs mean outer product, and
contracting all axes gives a scalar. Sparse contractions join only stored
coefficients whose shared coordinates agree; they never allocate ambient
dense arrays. Sparse accumulation for one output proceeds in the same
shared-coordinate order as the dense loop, including when several shared
axes were supplied.

Use `execute_rational_dense_network` or `execute_rational_sparse_network` with
the existing checked greedy, supplied, or saved contraction order.
`EinsumNetwork::execute_rational_dense` and
`EinsumNetwork::execute_rational_sparse` preserve written output order and
share the restricted explicit-output grammar (no broadcasting, repeated
label within one input, or label on more than two terms). All operands in
a call use the same storage kind. Planner costs remain dense estimates,
including for non-densifying sparse computation.

The exact-or-error contract is bounded **fixed-width rational arithmetic**,
not arbitrary-precision rational arithmetic. The reused scalar kernel
cross-cancels products and uses denominator GCDs for sums. A checked
intermediate may overflow even if the reduced final answer would fit; the
result is an arithmetic error, never a partial tensor or approximate value.
Different contraction or shared-axis orders may therefore differ in whether
they complete under the fixed-width cap. General arbitrary-precision
rational entries and mixed storage remain future work.

Limits admit shapes, individual buffers, cumulative requested element
bytes and logical execution work, including planning bindings, permutations,
and temporary matched-product buffers even when the outputs cancel.
Arithmetic credits count fixed-width scalar operations, not individual
processor instructions or GCD iterations. Planning budgets are separate.
Dense networks preflight the complete schedule's scalar-operation count;
both execution modes report coefficient products and cumulative work/bytes.
Borrowed input data is not charged as new allocation. No promise of wall-time
or resident memory is made.
