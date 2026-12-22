# Execute dense tensor networks

`tensor_geometry::network_execute` binds checked signed dense tensors to
the labels of the tensor-network planner, executes a pairwise order, and
returns a tensor whose open axes are sorted by label. The labels supplied
with each input are in that tensor's physical axis order, not sorted order.

```sh
cargo run --locked --example tensor_network_execute
```

The example computes a 2 × 3 matrix times a 3 × 2 matrix times a length-two
vector. It produces `[2, 18]` and replays its saved greedy plan. To try your
own order, pass `DenseNetworkOrder::Schedule` with pairs of live tensor IDs.
Input IDs are `0..n`; step `i` creates ID `n+i` and consumes both operands.
`DenseNetworkOrder::Plan` replays the reported pairs and checks their counts
and final labels before using the plan. The old planner work diagnostic is
not an assertion that replay took the same amount of work.

## Bounds and exactness

- An index name appears once for an open axis, or twice in different input
  tensors for a contraction. Hyperedges, traces, unbound labels, repeated
  axis labels and incompatible dimensions are rejected. Scalars and
  disconnected components are supported.
- The planner has its own topology and search limits. Before the dense
  loops, the executor checks the whole schedule's scalar-operation estimate
  and peak single-tensor entry count. One separate execution budget covers
  all requested element bytes and logical work for execution bookkeeping,
  contractions, and the final axis permutation. This is not a measurement
  of wall time or simultaneous memory use.
- Each contraction sums exact signed products, then checks that each
  coefficient fits `i64`. A later failure never returns a partial result.
  A schedule can fail because an intermediate overflows even if the final
  tensor under a different order would fit. The greedy plan is a heuristic.
- This API executes dense signed integer tensors only. It does not
  automatically densify sparse tensors or apply field-specific rules.
