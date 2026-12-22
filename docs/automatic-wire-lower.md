# Automatic two-anchor wire certificates

Run `cargo run --locked --example automatic_wire_lower`. The two-anchor
wire-product synthesizer returns a rational witness accepted by the existing
lower verifier, without asking the caller to choose forces or mixture weights.

The example anchors A=(0,0) and C=(3,4). The A–B wire carries one bit, B–C
carries two. The synthesizer finds the unit-capacity cut and verifies a
lower bound of 5. Assigning B to C achieves 5 in the collision-relaxed
problem; the example replays that upper bound independently. A distinct
midpoint instead has cost 15/2 and certified gap at most 5/2. The relaxed
placement is not advertised as distinct or as a distinct-site minimizer.

## Scope and limits

Call `expression::synthesize_two_anchor_wire_lower_witness` with a checked
arena root, exactly two rational anchors at distinct coordinates with
rational Euclidean separation, and `WireLowerWitnessLimits`. Arena
coordinates are only placeholders for this query. The supported grammar is
nonzero units, zero-cost diagonals, two-site shared diagonals with
power-of-two cardinality, trivial lifts, independent products and powers.
Repeated or shared nodes are accounted for through their exact reach.
Counted sums and other nontrivial diagonals are unsupported, not approximated.

Return fields contain the components to reuse unchanged in
`verify_anchored_lower_bound` or `verify_anchored_placement_gap`, the
verified lower value, the integer terminal cut capacity and a
collision-relaxed min-cut placement. A different feasible upper candidate
requires its own replay. All checked arithmetic remains fixed-width; a
mathematically valid instance can still exceed capacity, rational or work
limits. The BFS flow search is bounded separately from the already bounded
certificate replay. An individual wire capacity must fit in half of a u64;
nonzero norm squares, coefficient products and intermediate fractions use
checked arithmetic. No partial bound is returned after an error.

## Why this subclass is exact

Give each wire capacity c equal to its integral reach times its bit count.
The cost is the sum of c times the Euclidean edge distance. A maximum
integral flow from the first to the second anchor sends net flow f along
each wire with |f| ≤ c. In the direction u from the first anchor to the
second, assign forces +f·u and −f·u to the head and tail of each wire. The
force term is pointwise no larger than the wire cost because u is a unit
vector. The sum balances at all free sites and evaluates to flow value
times anchor distance. The rational unit direction is represented by at
most two exact semicircle arcs when saturated.

For partial forces, couple choices across all wires by a single parameter
t in (0,1]: each wire is saturated in the sign of f when t ≤ |f|/c, and
inactive otherwise. The finitely many distinct thresholds partition
(0,1], and interval lengths give rational mixture weights. Summing the
components recovers the desired fractions of their saturated forces.
Balancing only the combined mixture is exactly what the existing verifier
checks; individual components need not balance. A failed proof is never
reported as an estimate.

In the final residual network, assign every source-reachable free label
to the first anchor and every other free label to the second. Noncrossing
edges vanish and each crossing edge costs capacity times anchor distance.
The crossing capacity equals max flow, giving a matching feasible
collision-relaxed upper cost. This theorem concerns only that small
expression class, not general dual synthesis or distinct-site attainment.

Tests compare against exhaustive terminal cuts on 50 independent generated
six-site graphs, replay both sides of each result, and check partial flow
mixtures, signed and rotated directions, disconnected components, free
labels, arithmetic/work limits and unsupported grammar.

Related research: [#98](https://github.com/uberfap/tensor-geometry/pull/98)
and [#116](https://github.com/uberfap/tensor-geometry/pull/116). This is a
narrow exact production slice, not a promotion of either general experiment.
