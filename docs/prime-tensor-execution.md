# Exact prime-field tensor execution

Use [the prime tensor module](../src/explicit/prime_tensor.rs) when matrix
solvers, inverse matrices or tensor-train cores give you unsigned residues
and you need to contract them as explicit tensors. This API is separate
from the signed integer tensor storage and its existing execution defaults.

- `PrimeDenseTensor` stores all canonical residues in row-major order.
- `PrimeSparseTensor` stores sorted flat offsets and canonical nonzero
  residues. The constructor accepts arbitrary-order coordinates and rejects
  duplicates, explicit zeros and noncanonical values.
- Both store one already validated `PrimeField`, support primes across the
  full unsigned 64-bit range, require positive axis extents, and use an empty
  shape for a scalar. Sparse ambient volumes must fit `usize`, even when no
  dense tensor is allocated.
- `from_signed` explicitly reduces an existing signed tensor. No implicit
  reduction or reinterpretation happens when using a residue constructor,
  and no network combines different fields or mixes dense and sparse storage.

```sh
cargo run --locked --example prime_tensor_execution
```

The example imports a matrix inverse that contains a residue above
`i64::MAX`, multiplies it by the original matrix through both prime-field
network executors, and checks a solver vector against the original right-hand
side. The dense and sparse identity results agree, and the sparse result
has no off-diagonal entries after exact cancellation.

## Contract or execute a network

Call `contract` with pairs of left and right axes to sum the products over
those indices. Every pair must have equal extents and no axis can be
repeated. Unpaired left axes come first, followed by unpaired right axes,
both in original order. No pairs means outer product; contracting all axes
gives a scalar.

The arithmetic reduces products and sums in the given field throughout.
It never requires an intermediate coefficient to fit a signed 64-bit
integer, and there is no floating-point fallback. Numeric sparse joins only
consider stored coefficients with matched contracted coordinates, and
coefficients that cancel to zero are omitted.

For larger expressions, `execute_prime_dense_network` and
`execute_prime_sparse_network` share the existing checked pairwise label
planner. Choose deterministic greedy ordering, supply a pair schedule, or
replay an exact saved plan. Direct output axes are sorted by label.
`EinsumNetwork::execute_prime_dense` and
`EinsumNetwork::execute_prime_sparse` instead preserve the written output
order using the existing parser. The grammar still excludes repeated
labels within a single term, labels on more than two terms, broadcast
ellipsis and implicit outputs.

## What the budgets cover

Planning is bounded separately. The dense executor checks scalar operations
over the full schedule before contraction, and charges cumulative requested
buffer bytes and execution work. The sparse planner still reports dense-model
shape estimates, which may themselves be unrepresentable; it does not
estimate one universal sparse cost or optimize sparse ordering. The actual
sparse execution charges stored-entry projection, sorting, matched products
and buffers, including products that subsequently cancel. The result gives
the actual coefficient product count in either storage mode. Allocation or
work failure returns no partial tensor. Limits are logical admission rules,
not runtime promises or peak memory measurements.
