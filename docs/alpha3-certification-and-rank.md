# Alpha.3 certification and minimum-rank contracts

Refs #66, #75, #61, #47 and #76. Base is the registry-verified alpha.2, `a8756b752997f97322b5949a95abebdb7861e952`. This branch is not a stable 0.3.0 publication path.

## Boundaries for production

- **Costs:** opt-in outward bounds under explicit work limits. No change to fast estimate APIs. Proven overflow, unavailable upper bounds, and budget exhaustion are different outcomes. Do not rely on ordinary platform transcendental accuracy.
- **Gaps:** certify only a proved subset with directed geometric and rank arithmetic. A positive support with unrepresentable mass remains in the exact result. An interval overlapping zero is not equality. The AB/AC triangle must preserve its exact strict witness; a numerical enclosure should prove positivity around 0.410379960315047 where supported.
- **Coordinate sensitivity:** reuse the production DAG and distinguish differentiability of the exact mathematical value from availability of a finite binary64 gradient. No automatic subgradients, no coordinate collapse, and no general optimizer. Test translation, rotation, scaling, gradient and rotational moment balance, and Euler's identity; a constrained research example is separate from global certification.
- **Minimum rank:** exact pair lower bound and finite actual-rank upper witnesses, with one cumulative resource allowance. Equality certifies the minimum value for that input, not canonical tie order. No general nonlinear optimizer or generic branch-and-bound in this release.

## Pairwise lower bound for the checked grammar

Fix two distinct root sites u,v. At a node missing an endpoint, the lower bound is 1 because all represented tensors are nonzero. Otherwise an applicable cut is proper there when it separates u from v. A copy diagonal contributes its cardinality, a unit contributes 1, and a lift preserves the child's bound. Independent sitewise products multiply, powers exponentiate, and full-placement disjoint blocks add their multiplicity-weighted child lower bounds. Induction uses exactly the proper-cut rank identities at each applicable node. No minimum over arbitrary dense tensors is computed.

Let w(u,v) be the root pair bound. Every proper cut S obeys R(S) ≥ max of w(u,v) over pairs split by S. For a maximum-weight spanning tree of the complete pair graph, write b for its least edge weight. Any proper cut crosses some tree edge and thus has bottleneck ≥ b. Removing an edge of weight b gives a fundamental cut with no crossing edge heavier than b: a heavier edge would improve the tree by exchange. Thus L3=b. Actual rank at a tested tree cut gives an upper bound, not an optimality certificate unless it equals a proved lower bound. This uses standard spanning-tree exchange (compare [Kruskal's spanning-tree result](https://doi.org/10.1090/S0002-9939-1956-0078686-7)), not a novelty claim.

On the existing guarded family, w(A,B)=w(B,C)=2^k+1 and w(B,D_i)=2^(k+3). Those edges connect all sites at threshold 2^k+1; the actual cut isolating A has rank 2^k+1. Therefore L3 and the optimum agree, although grouped L2 is only k+2. Independently checked k=1 through 10 with exact integer cut enumeration.

Complementary negative control: on three sites, sum the three products of the two star wires centered at A, B and C, all wire cardinalities d≥2. Each proper cut gives rank d²+2d. L1=3d, grouped L2=4d−1, L3=2d+1, and even the strengthened pairwise sum of separate conditional minima gives 3d. Thus the maximum of these lower bounds is not uniformly close to the optimum, even in this explicit family. Same-support repeated binary factors realize a growing grouped cardinality. This is a lower-bound limitation; it does not bound the quality of actual-rank upper witnesses.

## Release gate

Require independent mathematical and numerical review, Linux and Windows on the exact candidate, Rust 1.85 package compatibility with 0.2.0 and the previous previews, strict Clippy and rustdoc, debug/release suites, independent adversarial oracles and clean registry consumers. Keep incomplete techniques isolated. A coherent feature alpha, not resolution of general open research, is the gate.

## Convexity of the geometric scalar extension

Fix the validated expression grammar and its labeled sites. As a scalar
recurrence on coordinates, extend widths to configurations with coincident
points without claiming a tensor-arena conversion at a collision. A width
is the sum of two maxima of linear projections. Its half-turn integral
(half-perimeter) is convex and positively homogeneous. Diagonals use
nonnegative log-dimension weights, and lift, products and powers preserve
convexity and positive homogeneity.

For a positive-scale full block, the exact variational identity is

```text
h(t,h₁,…,hₖ) = max over group probabilities q
  Σ qⱼ hⱼ + t Σ qⱼ log₂(mⱼ/qⱼ),
with 0 log₂(m/0) interpreted as zero.
```

The entropy coefficient is nonnegative, since each mⱼ is at least one.
For fixed q, composition with convex child heights and half-perimeter
therefore gives a convex function of the coordinates. Taking its maximum
preserves convexity. The same formula gives the continuous maximum-child
extension at zero scale and preserves positive homogeneity. This proves
convexity of the exact scalar extension; the arena's distinct-placement
domain is not itself convex, and binary64 gradients do not certify an
optimizer on an arbitrary feasible set.

The independent theory branch #87 proves a stronger exact case for raw
ranks: if all supports within each independent summand form an inclusion
chain, the product rank minus one telescopes to a nonnegative weighted
hypergraph cut function. This concerns that subclass only and does not
turn the pairwise-bracket API into an optimizer for unrelated structured
expressions.
