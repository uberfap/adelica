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
of [Neu, Jonsson and Gómez, Proposition 1 and §§3.2, 4][NJG] and
[Geist, Scherrer and Pietquin, §§2.2, 3.1][GSP]. In particular, the
elementary regularization principles are not claimed as new. Here they are derived for a shared expression DAG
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

## What is lost by reusing a reference policy?

Take a reference placement X and a policy q chosen from its local
maximizers. At a new placement Y, reuse q without changing any
weights λ(q). Then G_q(X) = H(X), and

```text
H(Y)−H(X) = [G_q(Y)−G_q(X)] + Σ_{v∈B} λ_v(q) r_v(Y).
```

The first bracket is a weighted geometric calculation with no new
softmaxes; the second is an exact nonnegative loss. A feasible
placement with a fully collapsed block has all its child heights
zero, so its target residual is zero regardless of the frozen
distribution there. At positive scales on both placements the
loss vanishes exactly when the two local Gibbs vectors agree at
each block of positive frozen reach. Equivalently, the vectors of
normalized child heights h_j/t differ by one common additive
constant at each such block. Matching only the maximizing index
is insufficient.

There are explicit local bounds on the loss. For a block with
positive endpoint scales put z_j = h_j(Y)/t_v(Y)−h_j(X)/t_v(X).
Since p(Y) is the exponential tilt of q=p(X),

```text
D₂(q || p(Y)) = log₂ E_q 2^z − E_q z
              ≤ (ln 2) (max z−min z)²/8.
```

For the bound, the centered log moment has value and first
derivative zero at 0 and second derivative ln(2) times the
variance under its tilted measure. The variance is at most one
quarter of the square of the range, so integrate from 0 to 1.
The constant is sharp locally in the scalar model at equal
two-group heights with infinitesimal opposite changes. Also, for
any frozen distribution q and positive target scale,

```text
D₂(q || p(Y)) ≥ [2/ln(2)] TV(q,p(Y))².
```

To see this, coarsen to the event {j:q_j≥p_j(Y)} by the log-sum
inequality; its probability difference is TV. The binary
divergence, as a function of its first probability, has second
derivative at least 4/ln(2) and is stationary at equality. These
inequalities give a weighted quadratic upper bound from normalized
height shifts, and a reach-and-scale-weighted lower bound from policy
changes. Use the exact zero-scale residual rather than dividing by
a zero scale. A small global loss need not control a barely reached
node's policy or a node with a tiny target scale.

For pure block branching (allowing only single-edge coefficient-one
deterministic steps), each λ_v is the probability of visiting v
under q. On complete occurrence paths the chain rule gives
D₂(Q || P) = Σ_v λ_v(q)D₂(q_v || p_v); a path can visit a vertex
at most once even when distinct paths merge there. Thus if all
block scales equal t>0 the loss is t times that path divergence.
For different positive scales it is between the smallest and
largest scale times the path divergence, but generally is not
the root scale times it. In a fork with two reachable positive-scale
block nodes at different scales, alter only one block's policy
while keeping all others optimal. The loss-to-path-divergence
ratio is that block's scale; choosing the other block changes it.

Products and powers invalidate the single-path probability
interpretation even if all scales agree. An explicit planar
example uses three collinear sites (0,a,1) and a full block
sum of a unit and a 16-valued wire on the first two sites.
On moving a=1/2 to a=3/4, the group probabilities change from
(1/5,4/5) to (1/9,8/9); the wire is larger at both. The full
scale remains one. Frozen-policy loss is log₂(9/5)−4/5>0.
A root n-fold product of this same stored node has exactly n
times the loss, since its incoming reach weight is n.

## Dual geometric force bodies

For each placement support J write B_J for the compact symmetric
convex force body whose support function is Δ_J. Explicitly it is
the set of covectors g such that g·Z ≤ Δ(Z_J) for every labeled
placement vector Z. It is closed, convex, symmetric and bounded,
since Δ is a finite seminorm in a finite-dimensional space.
For a witness attaining Δ(X_J), in every direction u(θ) for
0 ≤ θ ≤ π choose maximizing/minimizing labels i_+(θ), i_−(θ)
of the projections of X_J, breaking ties measurably. Then set

```text
g = (1/2) ∫₀^π (e_{i_+(θ)}−e_{i_−(θ)}) ⊗ u(θ) dθ.
```

The integrand is bounded and measurable. Its application to any
Z is at most that direction's width of Z_J, and application to X
equals that width. The planar perimeter formula proves both g ∈ B_J
and g·X = Δ(X_J). This argument permits coincident labels and uses
the continuous scalar geometry from [the previous note][previous].
Coincident labels and displacement vectors belong to this scalar
extension even when the [isolated expression engine][engine] rejects
duplicate input points. A supporting force is a real-arithmetic
certificate, not a numerically certified binary64 output.

Each feasible flow specifies **nonnegative** geometric coefficients:
c_v = λ_v log₂ d at a diagonal, c_v = Φ_v(λ_v,x_v) at a
block, and no coefficient at other nodes. Attach J_v to each such
occurrence. Its frozen geometric value and a corresponding force
body are

```text
G_q(X) = Σ_v c_v Δ(X_{J_v}),
C(q) = Σ_v c_v B_{J_v}.
```

The sums are over nodes, not over expanded paths. The sum of bodies
is a Minkowski sum, and C(q) has support G_q. The **union** of
C(q) over feasible flows is already compact and convex, with no
extra convex hull needed. Compactness follows from the continuity
of Φ and the compactness of the flow polytope and of the B_J.
For convexity, mix any two feasible flows. At a diagonal the
coefficient is linear in the flow; at a block it is concave, so
the mixed coefficient is at least the mix of the old coefficients.
Since every B_J is convex and contains zero, the mix of two
points from the old scaled bodies belongs to the mixed scaled body
at every node, and hence at their Minkowski sum. The exact
entropy-flow formula then makes the support of this union H.
Thus the union is the full dual force body of H, by finite
dimensional separation.

In particular, at positive block scales **every** global supporting
force at X comes from an optimal flow and a supporting force of
Δ_{J_v} at X for each node with c_v>0. Indeed, take its
representation in the union. Equality with H(X) forces both
G_q(X)=H(X) and equality in each nonzero Minkowski term. The same
description holds with the possibly nonunique optimal flows at zero
scale. Conversely a choice of these witnesses always gives a
global supporting force. If g=Σ_v c_v g_v is such a force at X,
a change to Y has the exact nonnegative decomposition

```text
H(Y)−H(X)−g·(Y−X)
  = Σ_v c_v [Δ(Y_{J_v})−Δ(X_{J_v})−g_v·(Y−X)]
    + Σ_{v∈B} λ_v r_v(Y).
```

The first sum is the purely geometric support slack. The second
measures changed choices of full blocks, using true target values
and the old reach weights. Linear or reuse certificates can therefore
be loose for different reasons. Equality requires every term of
positive coefficient or positive reach to have zero slack.

### Differentiability at positive block scales

With all block scales positive, the optimal flow is unique. For a
reachable diagonal d>1 the coefficient is positive; for a block
with total multiplicity >1 it is also positive, since its per-copy
Gibbs entropy is positive. Other terms do not matter. The
supporting-force representation shows that H is differentiable at X
if and only if every one of these active Δ_{J_v} is differentiable
there: a sum of compact sets is a singleton if and only if each
summand with positive coefficient is a singleton.

For a finite labeled support J, Δ_J is differentiable exactly when
each vertex of its convex hull occurs at a single label in J.
An interior label, including a coincident interior one, does not
cause nondifferentiability. To justify this, when all vertices
are singly labeled the maximizing/minimizing projection labels
are unique outside finitely many directions. The directional
derivative of each finite maximum is the extremal velocity among
its maximizing labels, and is bounded by the maximum velocity.
Integration by dominated convergence gives a linear directional
derivative, hence differentiability of the finite convex function.
If an exposed vertex carries two labels, an open set of directions
exposes that vertex as maximum or minimum. Choose a short interval
there with one fixed sign, change only its selection between the
two labels, and leave all other selections fixed. The difference
between the resulting forces is nonzero: the signed unit-vector
integral over such an interval is nonzero. Both still support the
same Δ at X. This covers segment endpoints and also a fully
collapsed support with at least two labels; a singleton is constant
zero. Zero-temperature block nodes require the separate full
optimal-flow description above, not the uniqueness argument.

## Reproduce the numerical spot checks

From the repository root:

```sh
python3 experiments/placement-entropy-flows/check.py -v
```

The standard-library script runs eight 100-digit checks. A bottom-up
expression oracle is compared with the forward perspective objective
over 169 deterministic policies; additional checks test feasible flow
mixing, true-child KL regret and its bounds, zero-flow and zero-scale
cases, explicit occurrence-path divergence, geometric support slack,
a fixed-winner counterexample, and the directional cusp from
duplicating an extreme label. They are numerical spot checks, not a
proof, a floating-point certificate, or a new release gate.

[ATG]: https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf
[EG]: https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/paper.pdf
[NJG]: https://arxiv.org/abs/1705.07798
[GSP]: https://proceedings.mlr.press/v97/geist19a.html
[previous]: https://github.com/uberfap/adelica/blob/39e909529a89e2736984c8ccb830f36c940e3ba3/docs/research/placement-entropy.md
[engine]: https://github.com/uberfap/adelica/pull/51
