# Execute sparse tensor networks

Use `tensor_geometry::network_execute::execute_sparse_network` to bind
canonical sparse tensors to labeled axes and execute checked contraction
orders without allocating an ambient dense tensor. Communicate the labels
with `LabeledSparseTensor` in each tensor's physical axis order.

```sh
cargo run --locked --example sparse_network_execute
```

The example keeps only two entries in a very large ambient output. Its
execution produces two matched nonzero products; the plan separately
reports the much larger multiplication count of the corresponding dense
calculation. This is a count comparison, not a timing or memory benchmark.

- `SparseNetworkOrder` accepts the same greedy, explicit schedule, or saved
  plan choices as dense execution. Greedy uses dimensions rather than
  sparse supports. It does not minimize sparse storage or work.
- The planner checks labels, topology, and its own estimate bounds. Each
  index occurs once (open) or twice in different tensors (summed). The
  executor checks physical extents against declared dimensions. Open axes
  are sorted by label, including across disconnected outer products, and
  an empty shape represents a scalar.
- The execution limits cover stored entries and temporary joined products,
  not ambient volume. Requested execution bytes and logical execution work
  accumulate across all joins and the final sparse axis reorder. Large
  joins can exceed the budget even if their products cancel. COO offsets
  still require the ambient shape volume to fit `usize`.
- Products are accumulated exactly before each intermediate coefficient is
  narrowed to `i64`. A different order can avoid an overflow. No error
  returns a partial result. Mixed storage and automatic sparse/dense
  conversion are not provided.
