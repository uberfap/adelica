# Entropy flows and reusable placement certificates

Refs [#47](https://github.com/uberfap/adelica/issues/47). This extends
the [local entropy and displacement analysis][previous] for fixed
finite acyclic circuits of nonzero complex units, independent shared
diagonals, trivial extensions, sitewise products/powers, and full
block-disjoint sums. It does not evaluate arbitrary tensors, ordinary
sums, or general flattenings, and is not a binary64 certificate.

The normalized full-block law is from [Arithmetic tensor geometry,
Theorem 1.1 and §§3.1–3.2][ATG] and [Euclidean geometry in the
asymptotic spectrum of tensors, Theorems 1.1 and 5.3][EG]. The
conditional-entropy perspective and Bellman-style telescoping are
related to the occupancy-measure and regularized-control constructions
of [Neu, Jonsson and Gómez][NJG] and [Geist, Scherrer and Pietquin][GSP].
In particular, the elementary regularization principles are not
claimed as new. Here they are derived for a shared expression DAG
with deterministic product/power branching, variable node scales,
and the geometric interpretation of each resource.

## Setup

Restrict the finite acyclic graph to root-reachable nodes. Occurring
edges matter: two appearances of the same child are two edges,
unless their equal-rule weights have been explicitly compressed.
Order the graph with parents before children. Terminal heights are
0 for units and Δ(X_J) log₂ d for a shared diagonal of cardinality
d on support J of the labeled placement X. Here Δ is the planar
half-perimeter, with segment length and singleton zero. Trivial
extensions have a single input coefficient 1. Products have one
coefficient 1 per factor occurrence, and an n-fold power a single
coefficient n > 0.

A block node v at scale t_v = Δ(X_S) has groups with child heights
h_{v,j} and fixed positive integer multiplicities m_{v,j}. Its true
value is F_v = t_v log₂ Σ_j m_{v,j} 2^(h_{v,j}/t_v) if t_v > 0 and
max_j h_{v,j} if t_v = 0. For a genuine fully collapsed placement
the children all have height zero. The max convention is the
continuous scalar extension even for real terminal data. It is
helpful to keep the scalar formulas valid with arbitrary finite
terminal heights and arbitrary nonnegative node scales; only the
geometry sections impose the matching placement constraints.

For a group probability vector q write

```text
E_m(q) = −Σ_j q_j log₂(q_j/m_j).
```

This is the entropy on individual copies, each copy in group j
having probability q_j/m_j. At positive t the unique maximizing
policy is the Gibbs vector p_j proportional to m_j 2^(h_j/t).
The local variational gap is exactly

```text
F_t(h) − [q·h + t E_m(q)] = t D₂(q || p)    (t > 0).
```

At t = 0 it is max h − q·h; its maximizers are precisely the
distributions supported on top groups. All probabilities in the
Gibbs vector at positive scale are strictly positive. Terms with
q_j = 0 contribute zero to entropy and to divergence.

## Frozen policies and reach weights

A **policy** independently specifies one q_v at each block node,
even when some nodes are not reached with positive weight by that
policy. Freeze it and replace each block operation by

```text
G_v = Σ_j q_v,j G_child(v,j) + t_v E_{m_v}(q_v).
```

Leave all terminals and deterministic operations unchanged. Write
G_q for the resulting root value. This uses the same fixed policy
no matter how many times a child is reused. Define λ_r = 1 at the
root, zero elsewhere initially, then traverse parents before
children. Add λ_v q_v,j along a block edge, and λ_v c_v,j along a
deterministic edge of coefficient c_v,j. Equivalently, λ_w is the
sum of products of edge coefficients over all root-to-w paths.
Products and powers can make λ_w > 1, so it is generally a reach
**weight**, not the probability of visiting w.

Let L be the terminal nodes and B the block nodes. Expansion of
the frozen linear rules, or collecting each edge once in reverse
order, gives

```text
G_q = Σ_{w∈L} λ_w h_w + Σ_{v∈B} λ_v t_v E_{m_v}(q_v).
```

No unrolling is needed, and repeated edges to a shared child add
their contributions. A group multiplicity has already entered
E and the Gibbs vector. It does not multiply the frozen edge q
again.

## Exact entropy-flow program

Use nonnegative incoming weights λ_v and nonnegative block-edge
flows x_v,j. The constraints are linear:

```text
Σ_j x_v,j = λ_v                  at every block v,
λ_w = 1_{w=r} + Σ_{v→w deterministic} c_v,j λ_v
                  + Σ_{v→w block} x_v,j       at every node w.
```

At λ_v > 0 let q_v = x_v/λ_v; at λ_v = 0 all outgoing flows are zero
and q_v can be chosen arbitrarily. Every feasible flow comes from
this recovered policy by forward propagation, and conversely.
An acyclic induction gives a finite bound on every λ and x:
bound each incoming deterministic term by its coefficient times the
parent bound, and each block-flow term by the parent bound. Thus
the feasible set is a nonempty compact polytope, even though its
largest coefficients may be huge.

The exact root value is the maximum over that polytope of

```text
Σ_{w∈L} λ_w h_w + Σ_{v∈B} t_v Φ_v(λ_v,x_v),
Φ_v(λ,x) = λ E_{m_v}(x/λ)
          = −Σ_j x_j log₂[x_j/(m_v,j λ)].
```

At λ = 0 define Φ = 0. It is the concave entropy perspective,
continuous also at λ = 0 because 0 ≤ Φ ≤ λ log₂ Σ_j m_v,j.
The objective is concave in the flow variables when t_v ≥ 0, and
affine in the supplied heights/scales when the flow is frozen.
It is an exact optimization counterpart of the original recursive
calculation, not a proposal to solve a new optimization problem
just to evaluate a circuit.

**Proof and optimizer characterization.** For any policy replace
each true block by its variational identity, and compare its true
child heights with the frozen child heights. At each block, the
true-minus-frozen gap equals a nonnegative local residual r_v plus
Σ_j q_v,j times the child gaps. At each deterministic node only
the weighted child gaps occur. Terminals have gap zero. Propagating
this recursion proves that the root gap is exactly

```text
H_root − G_q = Σ_{v∈B} λ_v(q) r_v,
r_v = t_v D₂(q_v || p_v)                  if t_v > 0;
r_v = max_j H_child(v,j) − Σ_j q_v,j H_child(v,j)  if t_v = 0.
```

Here p_v is evaluated at the **true target child heights**, not
the already frozen child outputs. In particular every policy is
a lower certificate, and choosing a local maximizer at every block
attains equality despite the shared graph. Only positive-reach
nodes affect equality. In flow coordinates the optimal subset is
specified by the linear constraints x_v,j = λ_v p_v,j for each
positive-scale block and x_v,j = 0 for each nonmaximal group of a
zero-scale block. If all block scales are positive, all structurally
reachable nodes have positive incoming weight in the unique
optimal flow: propagate the strictly positive Gibbs weights and
positive deterministic coefficients from the root. When a scale
is zero the same linear description allows ties and inaccessible
branches without imposing a particular choice there.

[ATG]: https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf
[EG]: https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/paper.pdf
[NJG]: https://arxiv.org/abs/1705.07798
[GSP]: https://proceedings.mlr.press/v97/geist19a.html
[previous]: https://github.com/uberfap/adelica/blob/39e909529a89e2736984c8ccb830f36c940e3ba3/docs/research/placement-entropy.md
