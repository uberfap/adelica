# Placement-aware spectral circuits

Refs #33 and #19. Isolated experiment; not part of the production crate,
default build, or 0.2.0 release gate. The mathematical claim below is a
derived corollary of the cited spectral axioms and normalization, not
a new planar existence theorem or a formalized proof.

## Class and claim

Take a finite collection of distinct Euclidean plane points and use a
nonempty subset S as each node's placement. Work with nonzero complex
tensors and the compatible planar spectral systems from
[Arithmetic tensor geometry, Theorem 1.1 and §§3.1–3.2][ATG]. Write
a(S) for the half-perimeter of the hull of S (diameter for a segment,
zero for a singleton). The companion paper
[Euclidean geometry in the asymptotic spectrum of tensors, Theorems 1.1
and 5.3][EG] gives the compatibility and geometric normalization
underlying this choice. Keep the node's placement explicit even when
some local factors are one-dimensional.

The expression language has unit tensors, shared diagonals, trivial
extension to larger placements, tensor products (including powers)
with sitewise grouping, and fully block-disjoint direct sums at a
common placement. Children can themselves be expressions; the
placements need not form a nested or disjoint family. Every compatible
system has the same value H on every such expression. In particular,
the pointwise supremum over those systems also has that value.

For the node Y on S, compute its value as follows in exact real
arithmetic. All logarithms are base 2.

| Construction | Value of H(Y) |
| --- | --- |
| Unit on S | 0 |
| Diagonal with d ≥ 1 values on S | a(S) log d |
| Trivial extension from I ⊆ S | The value on I |
| Sitewise tensor product in S of children on subsets of S | Sum of the child values |
| Positive n-fold tensor power on S | n times the child value |
| Fully block-disjoint sum on S, with each child on S | a(S) log Σ_j 2^(H(Y_j)/a(S)) for a(S)>0; zero for a singleton |

Here, grouping product factors at an overlapping site means taking their
local tensor product. It never means identifying index values,
contracting factors, or sharing memory between mutually exclusive blocks.
A fully block-disjoint sum separates the summands in the local direct
sum at every site of S, even a site with a trivial factor in each
summand. It is not entrywise addition in a shared format.

### Proof

Fix any one normalized compatible system. At positive scale on S,
write H_S = a(S) log φ_S, where φ_S is the ordinary spectral point on S.
Normalization evaluates the diagonal, and φ_S takes value 1 on a
nonzero simple tensor. Padding with a one-dimensional factor at a
new point preserves H by compatibility. Thus, for I ⊆ S with
a(I), a(S)>0, such an extension replaces the unlogged value q on I
by q^(a(I)/a(S)) on S, rather than preserving q.

For a product, extend every child to S and group the factors at each
site. Multiplicativity of φ_S then adds their logged costs and makes
powers scalar multiples; no disjointness of the child placements is
required. For a block sum, additivity of φ_S gives the listed sum
before the logarithm. At zero scale the result is zero: every
construction here remains nonzero, including a nonempty direct sum,
because the summands occupy separate blocks. The identities prove the
claim by induction through the expression, independently of the
choice of compatible system. Evaluation of a finite acyclic graph can
reuse a node value even though the corresponding tensor may be used
as a factor or summand several times.

### Quantitative padding order

Consider m ≥ 1 summands on a subplacement I, with finite logged values
h_j, and extend to a larger placement S. Put b = a(I), a = a(S), where
0 ≤ b ≤ a. The latter inequality follows from monotonicity of planar
mean width under inclusion of convex hulls
([Euclidean geometry, §5.2][EG]). Sum after padding costs F(a), while
padding after the sum costs F(b), for

    F(t) = t log₂ Σ_j 2^(h_j/t),   t > 0
    F(0) = max_j h_j.

At scale zero in this application every h_j is zero. The expression
above is still the continuous scalar extension at zero, even for
arbitrary finite input h_j, by factoring out the maximum and bounding
the remaining logarithm by log₂ m. For t>0, normalized weights
p_j(t) = 2^(h_j/t) / Σ_i 2^(h_i/t) give the derivative

    F'(t) = log₂ Σ_j 2^(h_j/t) − Σ_j p_j(t) h_j/t
          = −Σ_j p_j(t) log₂ p_j(t).

This entropy lies between zero and log₂ m; the upper bound follows
from concavity of log or the uniform-distribution maximum. Integrating
(with the continuous limit when b=0) proves the exact increase and bound

    F(a) − F(b) = ∫_b^a entropy₂(p(t)) dt
    0 ≤ F(a) − F(b) ≤ (a−b) log₂ m.

With finite inputs, m≥2, and a>b, the increase is strictly positive.
The upper bound is attained if all h_j agree; if a>b, it is strict
when they do not. In particular, adding sites inside the existing hull
does not change the cost of the block sum even though it can change its
local tensor format. This is an elementary derived identity, not a
claim of novelty in the literature or a certified floating-point
bound. The experiment evaluates the endpoint costs, not the integral.

### Counterexamples to broader interpretations

- **Padding and block addition do not commute.** Let I be two sites at
  distance one and S those sites plus a third collinear site such that
  S spans length three. Two units summed in full blocks on I and then
  padded to S cost one. Pad those units first and sum them in full
  blocks on S instead: the cost is three. The new site's separate
  blocks store a nontrivial label, despite its one-dimensional factor
  in each individual summand. In particular, adding unlogged values
  computed at different placements without transforming them is wrong.
- **Entrywise sum is not block sum.** At two sites distance one, summing
  two instances of the same unit into a common format gives a nonzero
  simple tensor (cost zero); a block sum gives a two-valued shared
  diagonal (cost one). A restriction can forget the block labels but
  monotonicity does not yield equality for such a map.
- **Overlapping placement does not identify label values.** Two
  binary wires on [0,1] and [1,3] cost 1 + 2 when multiplied. At the
  overlapping site their local space has dimension four. Projecting
  the two local labels to equality instead produces a shared label
  on all three points; it is a separate restriction, not a product
  rule. These collinear costs happen to agree. On an equilateral
  triangle, the analogous two independent unit wires instead cost
  two while the shared label costs 1.5.

## Checked and counted expressions (alpha.3 follow-up)

The earlier prototype in #41 listed raw integer nodes and evaluated the
final node. The checked arena now gives typed, arena-scoped site,
placement, and node IDs, and evaluates any requested root. A placement
interns an explicit nonempty set of named sites, with canonical order and
no duplicate identifiers. Identical coordinates from two distinct global
site IDs, including signed-zero aliases, are rejected rather than
quotiented: the experiment never silently merges local factors. The
read-only node/placement view exposes structural choices, not inferred
tensor format or geometry determined from a cost.

All child references must point to already constructed nodes in the same
arena. Lifts and grouped products can widen the placement to an explicit
superset. Powers and full-block sums require exact placement identity;
they never infer an implicit lift, contraction or common tensor format.
The empty product is a unit. Empty block sums are rejected; diagonal
cardinalities and power/block counts are positive Rust nonzero types.
A structural visitor can inspect a child reference and its multiplicity
without expanding it. Reuse denotes independent copies when an expression
is used twice in one tensor construction.

### Compressed multiplicity

For one block sum on S with positive scale a, take q_j independent full
blocks of every child T_j, for positive integers q_j. Additivity gives

    H_S = a log₂ Σ_j q_j 2^(H(T_j)/a).

This is repeated direct sum, not scalar multiplication of a summand.
The count of all copies need not fit in u128 even though each q_j does.
Similarly a positive tensor power repeats a tensor under sitewise
grouping; its logged value is the child's value multiplied by the power.
Both extend the previous induction without changing its assumptions.

The padding-order bound also applies to the expanded list. For counted
terms at scale t>0, set P_j = q_j 2^(h_j/t) / Σ_i q_i 2^(h_i/t).
The derivative in the previous section is the entropy of individual
blocks, equivalently

    −Σ_j P_j log₂ P_j + Σ_j P_j log₂ q_j.

The latter quantity is not the entropy of the aggregate terms alone.
The same upper bound uses log₂ Σ_j q_j, an exact real-arithmetic
statement, without needing that sum to fit in the evaluator's count
type. At a singleton, the logarithmic value remains zero for nonzero
tensors, including every allowed counted sum. No additive unlogged
point is asserted at zero scale.

### Validation limits

The standalone, non-publishable Cargo package checks nodes before
insertion; it evaluates only ancestors of the chosen root. Iterative
traversal stores a scalar per node of the root's prefix and caches
scales of visited placements. Product costs use compensated summation.
The counted block sum first subtracts the largest child cost before
normalizing by scale, then subtracts the largest multiplicity-adjusted
log term before exponentiation. It never needs a dense tensor, a rank,
an expanded power, the sum of integer counts, or an absolute unlogged
value. Binary64 estimates, including conversion of counts above 2^53,
are not certified bounds. Unrepresentable required scales and costs
give numeric errors; an unused overflowing predecessor does not
invalidate evaluation of an independent root.

The independent test oracle materializes tiny integer matrices, then
computes exact rank by integer row operations. At two sites rank is
the unique spectral point on tensors up to restriction because
matrices classify by rank. Separate tests check the multi-placement
identities, padding bounds and counterexamples without using any
production spectral evaluator. Arena tests check foreign IDs, canonical
aliases, equal-coordinate rejection, nonmutating errors and a deep
DAG. Large-count tests do not allocate copies.

Run from the root of the source checkout:

```sh
cargo test --manifest-path experiments/placement-circuits/Cargo.toml --locked
cargo run --manifest-path experiments/placement-circuits/Cargo.toml --locked --example two_scales
```

This package has its own workspace, so neither the root default build
nor the packaged production crate includes it. The exact identities
are elementary consequences of cited axioms, not a novelty claim.
There is no support here for placing arbitrary dense tensors into the
expression, ordinary sums, contracted networks, partially tagged
sums, or a zero tensor.

[ATG]: https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf
[EG]: https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/paper.pdf
