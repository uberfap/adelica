# Exact wire costs on finite metrics

Run the worked example:

~~~sh
cargo run --locked --example metric_wires
~~~

A wire connects two distinct labels and shares an index with 2^b possible
values. Supply its positive bit weight b, not the expanded cardinality.
Different wires are independent, including parallel and reversed entries.
For a fixed finite metric d, the network's bit-tick cost is
Σ b_e d(u_e, v_e). This lets you compare the same wires on two graph
shortest-path metrics, or ask which wire dominates the cost, without
embedding the sites in a plane. The example changes a unit-edge star's
hub, improving total cost from 9 to 7 even though one wire becomes more
expensive.

## Validation and units

- The borrowed row-major table must be square with zero diagonal,
  positive symmetric off-diagonal entries, and all triangle inequalities.
  Sites are numbered in row order. The caller must align both table labels
  and tick units before comparing two metrics.
- Distances are u64 ticks. For exact rational distances with a common
  denominator Q, store the integer numerators and divide the bit-tick
  result by Q when interpreting the units. The API does not certify
  arbitrary distances that were rounded to fit the grid.
- Default limits cover 128 sites, 100000 wires and 400000 unordered triangle
  checks. Validate once and reuse: table validation uses O(n³) time;
  wire validation and cost/metric comparison use O(number of wires);
  a cut also examines O(n²) site pairs. No operation allocates.
- Products of two u64 quantities fit u128, but totals may not. An
  unrepresentable total returns a typed error, never a partial or saturated
  estimate. Each increase/decrease total is exact and can exceed i128.

## What the cut proves

For a fixed nontrivial cut, a wire on one side contributes rank one;
a crossing wire contributes rank 2^b over any field. Flattening the
independent product, up to row and column permutations, is the Kronecker
product of the corresponding matrices, so rank multiplies. The result
keeps the exponent exact instead of expanding a possibly huge integer.

If the nearest distance across the cut is δ, every crossing wire
contributes at least bδ and all other costs are nonnegative. Thus
δ × rank_bits is a lower bound on the network's metric cost. The API
supplies a shortest pair (not necessarily a wire) to witness δ, with a
deterministic tie rule. The example isolates site 1, getting rank 2^5 and
a cost lower bound of 5 for either metric.

This is not a cut optimizer, coordinates/placement solver, multi-site
support cost or general spectral functional. No planar cut measure or
Crofton theorem is used.

