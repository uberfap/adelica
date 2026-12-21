# Scalar expression sensitivity and placement policy transfer

Refs #47 and #66. This is the production slice of the grouped entropy-flow
experiment in #73, with the exact-real identities in #52 and #62. It uses
the nonzero, structured planar tensor expression model documented in
[`tensor_geometry::expression`](https://docs.rs/adelica/latest/adelica/expression/).
No tensor is expanded, and a count is a count of separate full blocks,
not a coefficient.

## What is reported

For a block with positive scale `s`, true child heights `h[j]` and
positive copy counts `m[j]`, its optimum is
`s log₂(sum_j m[j] 2^(h[j]/s))`. The grouped policy has
`q[j] ∝ m[j] 2^(h[j]/s)`, with every copy within a group receiving weight
`q[j] / m[j]`. The partial derivative with respect to the block scale is
the per-copy entropy `−sum_j q[j] log₂(q[j] / m[j])`. A diagonal with
cardinality `d` contributes `log₂(d)` to its scale derivative.

Call `ExpressionPlan::sensitivity` to capture a read-only snapshot.
`scalar_adjoints(root)` estimates the effect of an additive shift at
each reachable node and the derivatives with respect to individual
block scales and common placement scales. Reach multiplies along edges
and adds along paths, so it may be larger than one. In particular a
power of `n` contributes a factor of `n`, and each listed product edge
counts even if several point to the same node. Nodes are not unrolled.
A common placement-scale derivative combines the individual derivatives
of all active nodes on that placement.

`retarget(source_root, target_snapshot, target_root)` checks the rooted
DAGs for a bijection preserving op, child/term order, counts, sharing and
site ordinals. Compute both snapshots using the same stable identity
for each site ordinal under movement. Coordinate values, arena-owned
IDs and insertion order need not match. Unreachable nodes do not affect
the comparison. Reordering product or block edges is not considered a
matching convention, even where an algebraic identity permits it.

In exact arithmetic the target optimum equals its frozen source-policy
score plus a nonnegative regret. Each positive-scale local contribution
is the target scale times the base-two divergence
`D_KL(q_source || q_target)` evaluated using the **true target child
heights**. Summing these local contributions weighted by source reach
accounts for nesting without subtracting nearly equal rounded root
heights. At zero scale the formula instead uses the source-average gap
to the maximum target child height. The canonical zero-scale source
policy weights tied maximizing copies equally. A one-copy block is
always the identity and does not need a scale calculation.

## Boundaries

- Magnitudes and probabilities are binary64 estimates, often kept in
  logarithmic form. A finite log odds is useful even if converting to a
  probability underflows. Logarithms can also be too negative to
  represent, and extreme gaps or rounding can mask a true small effect.
  No reported result is a certified interval, equality proof, or bound
  after rounding.
- Two-sided scalar adjoints reject a reachable nonidentity block sum
  at zero scale; policy transfer still has a value. The arena continues
  to reject coincident sites, and the API does not differentiate
  coordinates or decide hull smoothness. In particular it does not claim
  a geometry derivative at collinear triples or other hull changes.
- The snapshot uses ordinary evaluation, then caches needed block scales
  and normalized grouped policies. For a fixed snapshot, propagation is
  linear in planned nodes and listed edges, excluding hashed lookup,
  topology-matching geometry metadata and placement geometry work. A pair
  of repeated roots needs no duplicated forward graph entries.

## Reproduce

```sh
cargo run --locked --example expression_movement
cargo test --locked --test expression_sensitivity
python tools/expression_sensitivity_oracle.py
```

The example moves a named vertex of a three-site block sum. The stronger
test fixture uses nested blocks, repeated children, a counted power and
a different target allocation order; its oracle uses 100 decimal digits,
a bottom-up frozen recurrence, and high-precision subtraction. Additional
tests use a near-tie whose binary64 heights agree, counted edge cases
and rejected topology changes.
