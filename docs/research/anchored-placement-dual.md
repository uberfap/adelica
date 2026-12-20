# Exact dual witnesses for anchored placement

Refs [#95][issue] and [#47][sensitivity]. This is isolated 0.4.0
research, not a production optimizer or an additional release gate.

## Setup and connection to previous work

Fix a finite, valid planar expression DAG with nonnegative deterministic
edge coefficients (the actual grammar uses one for lifts and product
occurrences, and a positive integer for powers) and positive integral
block multiplicities. Keep the labels and expression topology fixed.
Take its exact height H(X), as a function of all planar labeled coordinates
X, on the **scalar** extension allowing coincident labels. This statement
does not identify labels or extend the production arena to collisions.
At a scale-zero block use the maximum of the child heights; for a genuine
collapsed common support the child heights are all zero.

The shared-diagonal height and common-placement block law are the formulas
used in [Arithmetic tensor geometry][ATG] and [Euclidean geometry in the
asymptotic spectrum of tensors][EG]. The proof below starts from these
formulas, not from claims about arbitrary tensor rank. The [entropy-flow
note][flow] already proves the perspective program and its full
geometric dual force body. Here we turn that body into an anchored
optimization theorem, and prove that its lower bounds can be approximated
arbitrarily closely by exactly checkable, finite rational certificates.
Log-sum-exp conjugacy and minimax are classical; no novelty is claimed
for these tools (see [Boyd–Vandenberghe, §3.3][BV] and
[Sion, Theorem 3.4][Sion]).

## Dual optimum is anchor work at exact force balance

Write ∆_J(X) for the half-perimeter on a label support J, with the segment
and singleton conventions. The planar form of [Cauchy's projection
formula][Cauchy] is

    ∆_J(X) = (1/2) ∫₀^π [max_i u(θ)·X_i − min_i u(θ)·X_i] dθ,  i ∈ J,
    u(θ) = (cos θ, sin θ).

This remains valid for segments and points, either directly or by
continuity. In particular ∆_J is an even finite seminorm. Call its
compact, convex, symmetric dual force body B_J, embedded on J: it
consists of the linear forms bounded above by ∆_J at every X.

For each policy of group probabilities q_v at block v, propagate the
root weight λ_r = 1 toward leaves. A deterministic edge sends cλ_v
and a block edge sends λ_v q_{v,j}; add all occurrences entering a shared
node. Then H(X) is the maximum over these policies of

    G_q(X) = Σ_{diagonal v} λ_v log₂ d_v ∆_{J_v}(X)
           + Σ_{block v} λ_v E_{m_v}(q_v) ∆_{J_v}(X),
    E_m(q) = Σ_{j:q_j>0} q_j log₂(m_j/q_j).

For any frozen policy, G_q ≤ H by the local log-sum-exp maximum
principle; choosing a Gibbs maximizer at every positive-scale block,
and a maximizing child at a zero-scale block, attains equality at X.
This is independent of tree unrolling. The coefficients above are all
nonnegative, so H is also an even finite seminorm. Let K be its
support body. Equivalently, K is the union of the Minkowski sums
Σ_v a_v B_{J_v}, where a_v is the coefficient in G_q. In occupancy
coordinates the constraints λ_v q_{v,j} = x_{v,j} give a compact
convex flow polytope; the block weights a_v are continuous concave
entropy perspectives, and the scaled sets absorb smaller weights
since 0 ∈ B_J. Thus the union is compact and convex, as shown in the
[entropy-flow note][flow].

For every nonempty convex feasible set X ∈ C, the exact minimax formula is

    inf_{X∈C} H(X) = max_{p∈K} inf_{X∈C} p·X.

Apply Sion to the continuous bilinear pairing with compact side K;
a feasible placement gives a finite upper bound and p = 0 gives a
finite lower bound. If C prescribes coordinates A_i at anchor labels
I and has no other constraints, this specializes to

    inf_{X_i=A_i (i∈I)} H(X)
      = max { Σ_{i∈I} p_i·A_i : p∈K and p_i=0 for all i∉I }.

Indeed the affine slice allows independent movement at every free
label, so nonzero free force has linear infimum −∞. Alternatively,
the primal minimizer exists in the scalar extension: project the
closed affine slice orthogonally to the complement of the seminorm
kernel, obtaining a closed affine subspace in finite dimension;
there the quotient norm has compact sublevel sets. This does not
give attainment in the distinct-label production domain. When the
anchors are pairwise distinct and all free labels unconstrained, the
collision-free feasible placements form a dense subset of the affine
slice. Their infimum is the same by continuity, but they might not
contain a minimizer. With extra constraints, density must be checked
separately. For a finite box on free labels, unbalanced forces remain
valid after paying their worst possible work on the box: each
coordinate contributes the smaller of its two endpoint pairings.

## Finite rational witnesses

1. **Rational flow.** Choose nonnegative rational probabilities
   summing to one at each block. Compute reach and weights with exact
   rational arithmetic. A rational lower bound s/t on log₂(a/b),
   with positive integers a,b,t and nonnegative integer s, is verified
   by a^t ≥ 2^s b^t. Apply this to d or to m_j/q_j when q_j > 0;
   skip absent terms. It yields nonnegative rational lower
   coefficients for all nodes. No numerical evaluation of a
   transcendental function is required for verification.
2. **Rational support force.** Partition the unit upper semicircle
   using rational unit endpoints (cos θ_k, sin θ_k), from (1,0) to
   (−1,0). On each arc choose any labels i₊,i₋ in J, not necessarily
   maximizing at any placement. Assign them opposite forces
   ±(sin θ_{k+1}−sin θ_k, cos θ_k−cos θ_{k+1})/2. For every X this
   arc payment is bounded by the integrated width on that arc; summing
   proves membership in B_J. Monotone arc order and unit norms are
   rational predicates. Allow the same positive and negative label
   to contribute zero.
3. **Combine and verify.** Weight these forces by the rational lower
   coefficients; each weighted body still lies within its allocated
   body. Allow finite rational convex mixtures of complete witnesses.
   Sum all labels, check zero force at each unconstrained free label
   exactly, and compute the anchor objective by rational dot products.
   With rational anchor coordinates the reported lower bound is rational.

### Completeness: arbitrarily tight rational lower bounds

First these certificates are dense in K before balancing. Given a
direction X, at every support the extremal labels can be selected
constant except at finitely many events (differences of unequal
point projections have finitely many zeros on the half-turn; ties
of identical points can be resolved once). Approximate the arc
endpoints by rational unit vectors, dense by the usual rational
parametrization of the circle. The forces converge to a member of
B_J attaining ∆_J(X). Approximate the maximizing flow by rational
policies and bound its entropy coefficients from below, using
continuity including 0 log 0 = 0. Thus the supremum of rational
witness work in every direction X is H(X). By support-function
uniqueness, the closure after rational convex mixtures is K.

Density after imposing exact balance does not follow from density
alone. Here it does follow from explicit spanning certificates.
Let L = span K. A support is active when its node is root-reachable
and either is a diagonal with d > 1, or a block with total multiplicity
greater than one. Every force is a sum of zero-total transfers on
active supports. Conversely, put positive rational probabilities on
every block group. This allows a strictly positive rational lower
coefficient on every active support: at a block with one group the
coefficient is positive precisely when its multiplicity is >1; with
multiple groups E_m is positive. Selecting the extremal orientation
for either coordinate axis of either pair of labels in an active
support gives the unit transfer along that axis. Use zero selections
in all other supports and interchange the two labels for the
negative. This constructs explicit rational witnesses ±b₁,…,±b_k
spanning L. In particular L is a rational subspace. If L is zero the
conclusion is immediate.

Let P select the free-label force coordinates. P has a rational
linear right inverse T on P(L) with image in L, obtained by elimination
on the spanning generators. Every sufficiently small rational q ∈ L
has an expansion as a rational combination of the b_i with sum of
absolute coefficients ≤1, so it is a rational convex mixture of
these signed witnesses and zero. Given exact p ∈ K with Pp=0,
choose a rational 0<ε<1 and a rational witness r close enough to p
that q=−(1−ε)T(Pr)/ε falls in that small neighborhood. Then

    p' = (1−ε)r + εq  is a valid rational witness,  and  Pp'=0.

First take r arbitrarily close for each ε, and then ε→0; p'→p.
Therefore fixed-anchor infima admit arbitrarily tight rational
lower bounds with **exact**, not rounded, force balance. This is
a completeness result for lower-bound witnesses, not a guarantee
of a short certificate, an efficient witness search, exact
finite attainment by a rational certificate, or a general optimizer.

## Exact fixtures

**Asymmetric attained optimum.** Fix A=(0,0), C=(8,0) and let B
vary in the entire plane. Form a common-placement block with three
copies of the binary AB wire and one copy of the eight-valued BC
wire. The frozen policy (3/4, 1/4) makes the entropy coefficient
exactly 2 and the weighted wire coefficients both 3/4. Use +x in
both wire lengths and the AC distance for the root scale. The
B terms cancel identically; anchor work is (3/4+2)·8=22.
At B=(6,0), the two true child heights both equal 6, the root scale
is 8, and the Gibbs policy is precisely (3/4,1/4), so equality
holds. The positive scale coefficient forces B onto segment AC
at equality, and equality in the Gibbs rule then requires equal
child heights, giving B=(6,0) uniquely. This is an unconstrained
two-coordinate optimum, not the earlier one-dimensional example.

**Scalar-only attained optimum.** Replace the child cardinalities
by (2,2) and the multiplicities by (1,2). Fixed q=(1/2,1/2)
has entropy 3/2 and cancels both wire forces, proving 16. Scale
equality again requires B on AC. The Gibbs condition for q now
requires a child-height difference 8, which forces B=C. The
production distinct-site domain has infimum 16 approached along
the segment, but never attains it. It would be incorrect to
return the colliding scalar minimizer as a valid arena placement.

**Shared DAG.** Reuse the same asymmetric block as a twofold and
a threefold independent factor. The block has incoming reach 5
and the exact certificate scales to 110 without expanding block
copies or expression paths.


### Closed-form family and finite lower-bound generator

More generally let the fixed anchor separation be L>0, the
two wire log-cardinalities a,b>0, and the block multiplicities
m₀,m₁ positive. Orthogonal projection onto segment AC weakly
decreases the two distances and the scale. The full-block
perspective is strictly increasing in each child height for
positive scale, and strictly increasing in scale for two
positive multiplicities. Thus an off-segment point cannot be
optimal (in particular its scale is strictly greater than L).
On the segment let x be the fraction of the distance from A
to C. The unique optimum is at

    x* = clamp₍₀,₁₎ [(b + log₂(b m₁/(a m₀)))/(a+b)].

In fact the derivative along the segment, divided by L, is
q a − (1−q)b, strictly increasing with x, where the Gibbs
left weight has log₂-odds

    log₂(q/(1−q)) = log₂(m₀/m₁) + (a+b)x − b.

An interior optimum therefore uses the force-balancing policy
q*=b/(a+b); the two coordinate-axis wire forces cancel on B.
At an endpoint optimum, use the actual endpoint Gibbs policy.
At A the temporarily unbalanced AB force is reduced by the
factor (1−q)b/(q a) ≤ 1; at C reduce BC by q a/((1−q)b) ≤ 1.
The collapsing wire's norm has the full unit ball as its
subgradient in the scalar model, so this is a valid exact
certificate. It does not create an arena placement.

For power-of-two cardinalities a,b are integral, and each
selected policy is rational. The checker generates exact
balance over this entire fixture family with rational forces;
it bounds the logarithms below at steps of 1/64 using only
integer tests. The certified lower value then differs by less
than L/64 from the exact optimum (∑q=1, and the only rounded
terms are the entropy logarithms). It does not need the
numerically evaluated x*. The tests compare 144 combinations
over a,b∈{1,2,3}, m₀,m₁∈{1,2,3,4} against the separate closed
formula, exercising both endpoint branches and interior
optima. The asymmetry and collision fixtures above have exact
rational bounds without any log approximation.

## Reproduce

    python3 experiments/anchored-placement-dual/check.py -v
    python3 experiments/anchored-placement-dual/check.py --bench

The isolated standard-library script checks actual rational arc
and entropy witnesses plus exact force balance; it includes
rejection tests and a separate numerical off-axis grid sanity
check. Its limits deliberately reject overlarge exact log
proof steps. It is not a custom optimizer or a change to the
Rust crate. On one Linux Python 3 host, the small fixtures took roughly 160–180 µs
per check (best of three batches of 300). These are fixture-verification
times, not optimizer runtimes. A next implementation would need
a practical finite witness generator, input/budget schema, and
independent validation on broader geometries.

[issue]: https://github.com/uberfap/adelica/issues/95
[sensitivity]: https://github.com/uberfap/adelica/issues/47
[flow]: https://github.com/uberfap/adelica/blob/01aea3ef7fac56f2dfefe7f8df965abf1d6445d6/docs/research/placement-entropy-flows.md
[ATG]: https://github.com/openai/math/tree/main/preprints/Arithmetic-tensor-geometry-December-11-2026
[EG]: https://github.com/openai/math/tree/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026
[BV]: https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf
[Sion]: https://msp.org/pjm/1958/8-1/pjm-v8-n1-p14-p.pdf
[Cauchy]: https://arxiv.org/abs/1604.05815
