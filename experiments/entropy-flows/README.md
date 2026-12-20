# Entropy-flow diagnostic experiment

Refs [#47](https://github.com/uberfap/adelica/issues/47) and
[#66](https://github.com/uberfap/adelica/issues/66). This isolated
alpha.2 research lane follows the [weighted sensitivity note][entropy]
and [entropy-flow proof][flows]. It is outside default builds and
packaging. It does not expose a production API, evaluate arbitrary
tensors, or give certified numeric bounds.

- A checked leaf-first borrowed topology with explicit terminal,
  fixed linear-group, and fully separated block operations.
- Grouped `NonZeroU128` counts, without summing counts in a fixed-width
  integer or expanding repeated edges. A shared node is evaluated once.
- Logarithmic group probabilities and root reach weights. A small
  probability can matter after repeated reuse of a shared node, even
  if its binary64 probability would round to zero.
- Scalar terminal/scale sensitivities from the weighted DAG. An
  ordinary derivative is not asserted at a non-identity zero-scale
  block, and scalar sensitivities are not site-coordinate forces.
- Reference-policy retargeting at a matching immutable topology.
  Frozen height and regret are computed separately. Regret uses
  nonnegative scaled KL components with true target child heights;
  it is not the difference of two rounded heights. The zero-scale
  resolver uses the linear gap to the target maximum.

## Run

```sh
cargo test --manifest-path experiments/entropy-flows/Cargo.toml --locked
cargo run --manifest-path experiments/entropy-flows/Cargo.toml --locked --example frozen_policy
```

The example is a scalar diagnostic of the same three-site planar wire
and unit full-block sum in [the proof][flows], used seven times as a
product factor. It verifies the regret against an independent exact-rank
ratio formula. The tests include repeated branches, very large counts,
small KL terms, scale-zero ties, closed-form rank and height inputs,
and numerical range edges. Reproduce the separate 100-digit reference
by running `python3 experiments/entropy-flows/reference_oracle.py`.
It computes unshifted Decimal exponentials and directly subtracts
target and frozen heights, independently of the Rust positive-term
log accumulation.

## Arena integration boundary

The snapshot needs only immutable validated node views. The planned
`ExpressionPlan` can map each reachable `node_id` to its dense `slot`
in leaf-first append order. Use an input height for a unit or diagonal,
one unit edge for a lift, one edge per product occurrence, one counted
edge for a power, and the listed `BlockTerm` edges for a full block
sum. Compute each block scale from its full explicit placement, not
the convex hull of only its active factor sites. Reference and target
snapshots must have the same topology, label identities, placements,
and multiplicities; this crate checks graph identity, not geometric
provenance. Cached per-placement scales and per-node true heights
can be shared by a future adapter to avoid duplicate work.

The scalar extension allows zero scale and can be studied on
coincident displacement labels, even if a distinct-site arena
rejects them. The diagnostic never computes a geometry derivative
from unchecked sites. A coordinate layer would have to enforce the
active-hull condition from the proof (no multiply-labeled exposed
vertex at a positive-scale differentiable configuration), as well as
handle zero-scale and one-sided cases explicitly. Unconstrained
placement optimization is intentionally not exposed: a seminorm
can otherwise be minimized by collapsing the geometry.

Binary64 resolution and range limitations remain. Counts are exact
at the input boundary, but their logs are estimates. A negative
infinite group log can denote a group excluded by a zero-scale
maximum or a normalized score beyond floating-point range; it is
not proof that an underlying positive-temperature mass is exactly
zero. For the latter target case the scaled KL calculation attempts
to recover the finite cost from the original height gap and scale.
Log-valued output distinguishes a positive value that cannot be
converted from exact numeric zero. Neither a reported zero
diagnostic nor a finite value certifies exact equality or a
one-sided bound for the real circuit.

[entropy]: https://github.com/uberfap/adelica/blob/39e909529a89e2736984c8ccb830f36c940e3ba3/docs/research/placement-entropy.md
[flows]: https://github.com/uberfap/adelica/blob/01aea3ef7fac56f2dfefe7f8df965abf1d6445d6/docs/research/placement-entropy-flows.md
