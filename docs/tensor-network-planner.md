# Plan dense tensor-network contractions

Use `tensor_geometry::network_plan` to compare contraction orders before
allocating any tensor values. List each label and its positive cardinality,
then give the list of labels carried by each input tensor. A label used once
is an open leg; a label used twice is a shared index. Multiple indices can
join the same pair of tensors. A tensor with no labels is a scalar.

```sh
cargo run --locked --example tensor_network_plan
```

This example compares the matrix chain `(100 × 2) (2 × 100) (100 × 2)`.
Starting with the last two matrices takes 800 multiplications and 596
additions; starting with the first two takes 40,000 multiplications and
29,800 additions. The largest single tensor holds 200 vs. 10,000 entries.
These are counts for this example, not measured speed or a universal
improvement.

## What the planner checks

- `plan_tensor_network` uses a deterministic greedy heuristic. If any live
  pair shares a label, it prefers those pairs. It then minimizes the next
  output size, breaking ties by multiplications and then operand IDs.
  Unrepresentable candidates are skipped if a representable pair is available
  in the preferred category. The heuristic is not a global optimizer.
- `replay_tensor_network` accepts a complete schedule, using input IDs
  `0..n` and assigning step `i` the output ID `n+i`. It validates each pair
  and recalculates all shapes and counts; the caller provides no claimed
  cost. A pair with no common label is a legal outer product.
- For `S` combinations of shared indices and `R` output entries, a step
  performs exactly `R*S` multiplications and `R*(S-1)` additions in the
  standard dense model. There is no operation for merely naming or
  reordering an input. Peak size counts entries in a single input,
  intermediate, or output tensor, not peak memory or simultaneous entries.
- Input-size caps and a logical work cap bound the calculation. Arithmetic
  uses checked `u128` counts. A cap, malformed schedule, or overflow returns
  a typed error, never a partial plan. Greedy overflow does not rule out
  other schedules; compare a caller-chosen order with replay.
- The ordinary pairwise input format rules out traces within one tensor,
  multi-tensor hyperedges, zero-size indices, and undeclared or unused
  labels. This feature does not evaluate tensor entries or exploit
  sparsity, numerics, fused operations, symmetry, or hardware.
