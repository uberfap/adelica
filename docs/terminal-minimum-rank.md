# Minimum cut rank between terminal labels

Use `expression_minimum_rank_between` when two sets of tensor labels must
lie on opposite sides of a cut. Both sets must be nonempty and disjoint.
Installations based on this development branch can run:

```sh
cargo run --locked --example terminal_minimum_rank
```

The example keeps A and C separated in a two-wire tensor. It starts with a
valid cut of rank 3 and a lower bound of 1, then proves the exact minimum is
2, with A on one side and B and C on the other.

The lower bound evaluates the expression recursively: a support contributes
its active operation only if already pinned labels force a split. Otherwise
all actual ranks are at least 1. Positive copies, powers, and products are
monotone in their input ranks, so the resulting integer is a bound for every
completion. The upper endpoint always comes from a checked feasible cut,
not a rounded score. This is a conservative conditioned grammar bound, not
a flow or general-purpose submodular optimizer.

Refinement fixes free labels from greatest (most significant bit) to least,
trying false first. A prefix can be discarded if it cannot strictly improve
the best witness rank. The initial witness has the least feasible mask, and
any improved witness comes before all unresolved prefixes, so discarded rank
ties cannot hide an earlier minimizer. An unresolved sibling retains its
parent's lower bound. If a bracket closes, the witness is canonical in the
orientation specified by the terminal lists; it is not complemented to make
the first bit false.

The refinement count caps how many additional prefixes are evaluated after
the initial bound and witness. Reaching it can return a certified open
bracket. Hard work, limb, or scratch exhaustion instead returns a typed
error. Search can be exponential, so give it a small refinement allowance
and inspect the returned bracket before increasing it.
