# Minimum rank bounds for checked expressions

This research track asks for an exact lower bound and an explicit upper
witness on the minimum **over all nontrivial cuts** of one checked
expression placement. It does not optimize the maximum, restrict to
geometric cuts, or search for a globally canonical optimizer.

For a pair of sites `u,v`, evaluate a value `w(u,v)` through the
unweighted expression grammar. A node not containing both sites contributes
one. Otherwise use the exact scalar rank recurrences: unit and diagonal are
one and their cardinality; lift passes through; independent products and
powers multiply; full block sums add with their positive copy counts.
Every actual cut separating `u,v` induces a proper cut on the nodes
containing both sites. On the other nodes rank is at least one, and all
proper-cut recurrences are monotone. Thus `w(u,v)` is a lower bound on
each rank separating the pair, by induction.

Give `{u,v}` this weight in the complete graph of root sites. Every
nontrivial cut meets any spanning tree, so the minimum weight in the tree
is a lower bound on every cut rank. A maximum spanning tree maximizes
its smallest edge: removing a lightest tree edge leaves a partition
whose crossing edges have no larger weight (otherwise swap and increase
the tree's total). Hence a maximum spanning tree gives the best such
tree bound. This lower estimate, `L3`, uses exact integer comparisons.

Removing each selected edge in turn produces a fundamental tree cut.
Evaluate the actual tensor rank on that cut and take the smallest
of those ranks for an upper witness. Equality between the lower and
upper endpoints certifies the optimum **value**, not the globally first
canonical mask. There is no need to evaluate the exponentially many
other cuts to report this interval.

## Query interface and cost

Build a one-root `ExpressionPlan`, preferably with
`Arena::plan_with_limits`, and pass it to
`expression_minimum_rank_bounds`. The plan and existing arena are not
charged to the bounds query. A zero-site arena is rejected by the arena
constructor; a one-site root has no nontrivial cut and returns `Ok(None)`.
An empty plan or one with more than one root request is an error.

The implementation uses Prim's algorithm on implicit weights. When a site
enters the tree it updates each remaining site's best connection, so there
are exactly n(n−1)/2 recursive pair evaluations and n−1 actual-rank
evaluations. It does not allocate a quadratic pair table. Each expression
pass visits the reachable nodes in topological order, with arithmetic
using the existing exact rank recurrences and positive compressed copy
counts. The logical scratch estimate is O((n+R)L) for R reachable nodes
and a configured cap of L limbs per value. This is a polynomial number
of evaluations, not a claim that the unbounded bit length of the rank
of an arbitrarily compressed expression is polynomial. The single work
allowance covers all passes, comparisons and witness construction; the
scratch preflight is conservative and counts bytes of mathematical
storage, not allocator or prebuilt graph overhead.

The solver fixes site 0 on the false side. Tree ties and ties among
the tested fundamental cuts are deterministic. For example, take an
independent rank-three support on sites `{1,2,3,4}` and a rank-six support
on `{0,2}`. The resulting interval certifies rank 3; its witness isolates
site 3, while the first mask attaining rank 3 isolates site 1. Moreover,
an upper witness need not attain the optimum: with supports
`({0,2},24), ({1,2,3},25), ({0,3},2)`, the tree interval is [24,48]
and the exact minimum is 25. For independent products use the separate
minimum-only solver if an optimum and its first mask are required.

## Other bounds for full-block sums of supported products

Let `R(S) = Σ mⱼ rⱼ(S)` be the rank on a nontrivial cut, with positive
multiplicities and each summand an independent shared-index product padded
to the full root placement. Summing the separate summand minima gives
`L1 = Σ mⱼ min rⱼ(S)`. For `L2`, group identical supports within each
product first, multiplying their cardinalities; expand
`rⱼ(S) = Π_E [1 + (d_E−1)δ_E(S)]`, where `δ_E` is the indicator that
the cut splits `E`. Dropping all nonconstant terms of degree at least two
leaves a pointwise lower bound. Its minimum is an ordinary nonnegative
weighted hypergraph cut, as considered by
[Chekuri and Xu](https://arxiv.org/abs/1607.08682). All arithmetic in this
identity is exact; it does not justify minimizing raw rank or log rank of
arbitrary sums by a generic submodular optimizer.

Taking `max(L1,L2,L3)` is valid wherever all three bounds apply. Evaluate
the actual rank at any proposed witness, rather than assuming a minimizer
of a relaxation attains its lower endpoint. In particular:

- `L1` is tight exactly when the same nontrivial cut minimizes all
  summands. `L2` is tight exactly when some minimizing relaxed cut
  splits at most one support of grouped cardinality above one per summand.
  It is always exact if each summand is a single padded shared index or
  a unit. The reference tests check both binary AB/BC and products of
  two independent repeated wires within each summand.
- **Guarded products:** on A,B,C,D₁,…,Dₖ, make the first branch a product of
  k binary ABDᵢ triples and the second a product of k binary BCDᵢ triples.
  Both have k+1 binary B–Dᵢ guards at each dummy. A dummy cut costs more
  than 2^k+1, so the optimum puts all dummies with B and isolates A or C.
  Each separate branch admits a rank-one cut. The grouped relaxation costs
  k+2 because a split guard alone costs more. Recursive pair weights for
  AB and BC are 2^k+1, and those for B–Dᵢ are at least 2^(k+2). These
  edges span, and the actual optimum is 2^k+1, so L3 is exact here.
- **Three stars:** on A,B,C, sum three products, each a star of two
  independent cardinality-d wires with a different center. Any proper cut
  isolates one site, so every rank is d²+2d. The separate minima sum to
  3d, and the linear weights give 4d−1. Every pair weight is 2d+1, so even
  the combined lower bound has no constant-factor ratio in this ideal
  rank family as d grows. Higher d can be represented by repeated powers
  of the same support. This gap is about the lower bounds, not a claim
  that the evaluated upper witness is inaccurate in this example.

These statements about L1/L2 are scoped research and independently tested
by small complete-enumeration references. The public query implements
only L3 and actual tree witnesses; it does not invoke exhaustive search,
assume a model outside the checked grammar, or implement an additional
submodular solver for full sums.
