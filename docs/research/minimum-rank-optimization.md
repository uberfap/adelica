# Intersection certificates for full-block cut ranks

Research only, extending [#76](https://github.com/uberfap/adelica/issues/76)
and [#87](https://github.com/uberfap/adelica/pull/87). The inputs are
explicit full-placement block sums of independent products of nonzero
shared indices, with positive integer block multiplicities. We consider
all proper site cuts, not only geometrically realizable cuts. The
prototype does not change any adelica API, use numerical logarithms,
or compute spectral values.

## An intersection lower bound

Write δ(E,S) for the indicator that cut S splits support E. In summand
j, one shared-index dimension d contributes d on a split and 1
otherwise. Thus on a proper cut the full-block flattening rank is

```text
R(S) = Σ_j m_j ∏_e [1 + (d_je − 1) δ(E_je,S)].
```

Multiplication follows from independent tensor factors and additivity
from block-diagonal flattening on a **proper** cut; the rank of the full
tensor on a trivial cut is 1 instead. See the [arithmetic tensor geometry
preprint, §2][atg] for the shared-index rank identity. The rank formulas
here apply over any common field. Group equal supports first, multiplying
dimensions, and omit effective rank-one factors.

Expand each product. For every nonempty support subfamily I, replace
its split-indicator product by δ(⋂_{e∈I} E_je, S). Splitting the
intersection implies splitting every member, and every expansion
coefficient is nonnegative. The result is a pointwise lower bound H(S)
equal to a constant plus an integer-weighted hypergraph cut.

1. **Domination.** Singleton subfamilies recover the grouped linear
   bound. A chain split product equals its intersection's split
   indicator, since the intersection is a member. For any partition into
   inclusion chains as in #87, H retains every term used by that
   relaxation and may add others, without counting a term twice.
2. **Equality at a cut.** For each summand, list all its effective split
   supports. Equality holds exactly when this list is empty or their
   common intersection splits. If they split in common, every active
   subfamily splits in common. If not, the full active subfamily loses
   its strictly positive monomial. Positive multiplicities preclude
   canceling deficits between summands.
3. **Equality of minimum values.** On any fixed nonempty finite family
   of proper cuts, the surrogate minimum equals the true minimum iff some
   surrogate-minimizing cut satisfies the preceding condition. An actual
   rank evaluation at a lower-bound witness is an independent way to
   detect equality. This need not identify a canonical tied minimizer.

The expansion is computed by a table keyed by intersections, not by
listing subfamilies. For a new factor (E,d), preserve the old table,
add d−1 at E, and for each old entry (I,w) add w(d−1) at I∩E.
This is induction on whether a subfamily includes the new factor.
Intersections with fewer than two sites can be discarded immediately:
they never split and no further intersection increases their size.
For k effective factors and at most H distinct retained supports, this
takes O(kH) integer updates and O(H) table space, ignoring integer bit
cost. H may be exponential in the number of sites; no polynomial size
bound or general tractability claim is made. A chain has H≤k;
any explicit family with a small intersection closure makes the
construction correspondingly small.

## Terminal conditioning and bounded search

Pin nonempty disjoint site sets L and T to opposite sides. A factor whose
support meets both sets is mandatory. Remove those factors first and
multiply the summand's coefficient by their exact dimension product.
Apply the intersection surrogate only to residual factors. This
conditioned bound dominates the unconditioned bound on feasible cuts:
group the original monomials by their residual subfamily. Removing the
mandatory supports from each intersection can only enlarge it.
For a purely mandatory monomial the replacement is the constant 1.
The coefficients of all such mandatory choices sum to the factored
product. The same proof works when further terminals are pinned, so
the pointwise bounds are monotone on the smaller family.

A terminal minimum of any constructed surrogate is an exact weighted
flow problem using [Lawler's reduction][lawler]. For weight w add two
vertices per support E, with a directed entry→exit arc of capacity w,
arcs from each member to entry and from exit to each member, each with
capacity M+1, where M is the sum of all finite support weights. The
terminal arcs also have capacity M+1. A feasible site cut has a graph
extension of capacity at most M, so none of these large arcs can cross
in a graph minimizer. If E is split then entry must be on the source
side and exit on the sink side; if it is not split, place both on its
own side. This proves equality of the minima. The prototype uses exact
integer Edmonds–Karp, not rounded capacities.

Use these conditional minima as pair weights. Any proper cut S has actual
rank at least the maximum conditioned lower weight over separated
pairs. The minimum over all cuts of that maximum is the largest
threshold at which edges with weight at least that threshold form a
connected graph: above it, any connected component is a cut avoiding all
heavier edges; at it, every proper cut crosses an edge of at least that
weight. The threshold is evaluated by merging components in descending
edge order. The pair weights dominate each pair's forced-product
constant, but do not necessarily dominate independent conditional
minimum ranks or the common-base excess bound from #87; valid
certificates can always be combined by taking a maximum. Evaluate real
ranks at actual surrogate flow cuts to obtain an upper bound.

The optional best-first refinement starts with those global endpoints.
It partitions cuts by pinning site 0 left and assigning the smallest
right site. At a node it recomputes the terminal bound and tests its
witness; when not pruned it splits on the first unfixed site. Children
inherit the node's lower bound. Queue families cover every unpruned cut,
so the minimum of their lower bounds and the incumbent upper value is a
global lower bound. If a node budget expires, or a work counter stops
mid-flow, the unevaluated family retains its inherited bound; the
algorithm must not return an unwarranted certificate. At fully assigned
leaves all split factors are mandatory, so the node bound equals the
actual rank. Branching can still be exponential. An equality certificate
is for the value only, not a first-mask witness. As a separate pruning idea,
if a pair lower bound is at least the incumbent, that pair cannot be
separated by any strictly improving cut; this does not justify
contracting the pair when investigating tied minimizers.

## Exact minimization for a jointly laminar grammar

A family of site sets is **laminar** if each pair is disjoint or nested.
For any finite such family add the full placement V and all singleton
leaves; the sets form an inclusion tree, where the children of an
internal node partition it. For each internal node H choose any one
child C in advance and include the cut C | (V−C) in a candidate list.

For any proper cut S, V splits. Select an inclusion-minimal split
hierarchy node H. Its ancestors all split S; its proper descendants
do not. The chosen child cut for H splits precisely H and its
ancestors among the hierarchy sets: sets below or disjoint from
C are not split, and there is no intermediate cluster between C
and H. The child's vector of split indicators is therefore no
larger than S's, coordinatewise. It follows that **one of these
cuts minimizes every coordinatewise nondecreasing function of the
original family's split indicators**. The minimizing candidate can
depend on the objective; the list does not. There are at most n−1
internal nodes for n singleton leaves, since internal nodes have
at least two children.

For a full-block sum of products this applies if the union of all their
effective supports is laminar: rank on proper cuts is a nondecreasing
function of those split indicators. In particular, a summand may have
multiple disjoint nontrivial supports, so this is not restricted to
inclusion chains. Conversely this sufficient class and the
per-summand-chain theorem in #87 are not nested: different chains in
one sum can use crossing supports.

The same reduction applies to the checked diagonal, unit, lift, product,
power and full-block sum grammar if **all diagonal supports and all
counted block-sum placements are jointly laminar**. For a node on P,
regard each rank as a function of the ambient cut, restricted to P.
A diagonal rank is 1+(d−1)δ(P,S); a unit is constant. A lift preserves
rank and products and powers are coordinatewise nondecreasing.
For a sum let z be the sum of multiplicity-weighted child ranks. Its
actual rank is 1+δ(P,S)(z−1), because on a trivial restricted cut the
rank is 1, not z. As all child ranks are at least 1, this formula
is nondecreasing both in the children and in the split indicator.
Induction proves the claim without requiring placements of product or
lift nodes in the laminar family. Duplicated subexpressions do not
alter the monotonicity.

The candidate list gives a polynomial number of exact rank evaluations,
not a polynomial bit-cost guarantee for the whole DAG: compressed
powers can have enormous output bit width. One can use the library's
existing rank work/limb limits and report exhaustion. The list certifies
the value when evaluated exactly but does not enumerate all tied
minimizers. The experiment validates the list on 120 random laminar
full-block sums and 120 nested DAGs, comparing to all proper cuts.

## Two checked examples

**A strict improvement with incomparable supports.** On sites A–D take
the two products AB·AC·ABC and BD·CD·BCD, all dimensions 2 and
multiplicities 1. In canonical mask order A, AB, AC, ABC, AD, ABD, ACD,
the ranks are 9, 8, 8, 9, 16, 8, 8. This has also been checked by
materializing the tensors and performing rational elimination. In pair
order AB, AC, AD, BC, BD, CD the terminal intersection weights are
8, 8, 7, 8, 8, 8. The connected threshold and an actual flow witness
both give 8. Unconditioned intersection and conditioned singleton
linearization each give only 7.

**Unbounded relative error even with pair conditioning.** On n=2r
sites, one product per center contains a wire of common dimension d
from that center to every other site. Give all n full blocks
multiplicity 1. For a cut of sizes a and b=n−a, the true rank is
a dᵇ + b dᵃ. For d≥n and a≤r, the balanced cut gives n dʳ; if a<r,
the first term alone is ≥dʳ⁺¹≥n dʳ. Hence the minimum is exactly
n dʳ.

For a pair u,v pinned apart, only its connecting wire is forced, in
the two products centered at u and v. Intersections of distinct
residual wires in a product have size at most one, so only linear
terms survive. With u on the a-side, v on the b-side, the two
terminal-centered summands contribute 2d+(n−2)d(d−1). The other
summands contribute (n−2)+(d−1)(2ab−n). This is minimized by a singleton
side, giving (n−2)d²+2d. All pairs have equal weights by symmetry, so
this is also the global pair certificate. For n=6 the ratio
6d³/(4d²+2d) is unbounded as d grows, and the optional bounded refinement
recovers the exact value on the tested n=6 fixtures. This is a
limitation of the surrogate, not a lower bound on algorithms.

## Verification and limits

Run `python3 experiments/minimum-rank-optimization/verify.py`. The
deterministic suite checks 240 seeded examples, 44,419 feasible pair
and cut combinations, 107 independent dense rational cut ranks,
explicit caps, and retained bracket correctness on interrupted
refinement. 239 starting brackets closed and eight lower bounds
strictly improved on conditional linearization on this small
distribution; neither count makes a success-rate claim. All
experimental counts are verified with exact arithmetic, not
floating-point tolerances.

For a small stress benchmark run the same command with `--bench`.
Seven-trial medians in Python 3.12.16 on x86-64 Linux, d=32:

| Sites | Exhaustive | Pair bracket | Refinement |
|---:|---:|---:|---:|
| 6 | 0.13 ms | 1.60 ms | 5.41 ms, exact (47 nodes) |
| 8 | 0.91 ms | 7.15 ms | 36.44 ms, exact (179 nodes) |
| 10 | 5.35 ms | 19.05 ms | 183.96 ms, open (500 nodes) |
| 12 | 30.74 ms | 49.02 ms | 206.20 ms, open (128 nodes) |

This adversarial family shows no speedup. At 12 sites the logical work
cap stopped refinement before the 500-node cap, leaving
[23,593,585, 12,884,901,888] around the exact 12,884,901,888.
Numbers are bounded Python experiment timings, not production
performance or asymptotic evidence.

The experiment caps sites (12), terms (24), factors per term (24),
input dimension and multiplicity (2⁶⁴), and the logical work counter;
its default budget is two million units. It is not a wall-clock or
allocator bound. There are n(n−1)/2 pair flows. Each flow has O(n+H)
vertices and O(n+Σ_E |E|) arcs for H retained weighted supports;
Edmonds–Karp has its usual O(V E²) arithmetic-operations bound.
The refinement has explicit node and shared work limits and is not
a production optimizer. No new algorithm for arbitrary tensor rank,
no claim of novelty or priority, and no integration into stable.

[atg]: https://github.com/openai/math/blob/25d68c071b4859f800ddbe07a3d51f37830104d2/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf
[lawler]: https://www2.eecs.berkeley.edu/Pubs/TechRpts/1972/Archive/ERL-M340.pdf
