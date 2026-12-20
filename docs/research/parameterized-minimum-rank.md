# Bounded almost-laminar cut minimization

Research prototype for the checked structured nonzero grammar, based on
[#118][preceding]. It does not change the production solver or the release
candidate. The prototype uses exact Python integers and masks; it does not
solve any problem for arbitrary input tensors.

Input consists of a finite acyclic expression with a root placement of n
sites, a deletion cutoff k, and per-query resource limits. The root placement's
first site bit is fixed zero; a proper oriented cut has at least one
selected site. The prototype returns the exact minimum rank and its first
mask, or a typed rejection/exhaustion without a partial answer. In
particular, arithmetic exhaustion is not a deletion-cutoff rejection.

## Effective supports and a rank-one shortcut

Collect *reachable* distinct shared-diagonal placements of cardinality > 1
and counted full-block placements of total multiplicity > 1. Singletons
are not splittable. A one-term multiplicity-one block gate can be removed
from the rank recurrence because trivial induced cuts of its child have
rank one; this does not remove any effective supports of that child.
The earlier strictness proof applies only to actual cuts: if T splits a
proper subset of the effective supports split by S, its root rank is
strictly lower. It uses child placement containment and the positivity
of all product, power, and weighted block-sum operations.

View each effective support as a hyperedge joining its sites; isolated
sites are components too. Rank on a proper cut is exactly one if and
only if no effective support is split. In one direction no active
effective gate yields anything above one. In the other, follow a
split effective node of rank ≥2 to the root. Its rank cannot be hidden
by an inactive ancestor block: the ancestor placement contains the
descendant support. Therefore a proper cut has rank one exactly when it
is a union of incidence components. If there are multiple components,
choose the smallest-mask component excluding the anchor. Every
admissible nonempty union contains one such component and therefore
has at least its mask. This answers exactly before any deletion search,
even if the deletion cutoff was zero.

## Minimum deletion set (when needed)

Join two effective supports in a crossing graph when they meet and
neither contains the other. The remaining support family is laminar
exactly when the deleted supports cover all these edges. Components
of the crossing graph have additive minimum deletion sizes. They are
not the same as the incidence components above: crossing components
separate only the deletion search, not the actual rank recurrence.

Find the minimum cover size component by component, in deterministic
order, with iterative deepening within the remaining global allowance.
A greedily chosen disjoint-edge matching is a valid lower bound, even
if it is not maximum. For a residual vertex u of maximum degree d,
any cover either takes u or contains all d of its neighbors. If d
exceeds the current budget only the first branch is possible; if every
vertex has degree ≤1 the remaining edges are disjoint and choose one
deterministic endpoint each. In the general branching case d≥2, giving
T(k) ≤ T(k−1)+T(k−2) apart from work at each node, or O(φ^k) search
nodes on a component (φ is the golden ratio). Geometric summation
preserves the exponential bound across iterative deepening. The
prototype uses explicit stacks and rebuilds per-node residual edges:
polynomial preprocessing and processing per search node are **not**
included in the search-node statement. Building the explicit crossing
graph can require all m(m−1)/2 support pairs for m distinct supports.

## Propagated and deduplicated ternary search

Use the #118 hierarchy oracle for a given minimum deletion set. For
each exceptional support, try all-zero, all-one, and unconstrained;
always keep the anchor pinned zero. A branch forcing contradictory
sites is rejected. A support already containing pins on both sides
only admits the unconstrained state. A pin that was already implied
creates no new state. Memoize prefix states (depth, Z, O), not histories:
processed states only restrict membership by pinning Z (zero) and O
(one), and every future operation depends on the state, not the path.
Deduplicate complete candidate masks as well.

At each surviving leaf with nonempty O, take the union of maximal
retained hierarchy clusters meeting O and avoiding Z. If O is empty,
take one smallest-mask Z-avoiding child of each internal cluster that
has such a child. The #118 dominance argument gives the canonical
global answer. Specifically, when the forced-one representative
expands beyond some feasible S, a real effective cluster has lost
its split, so equality cannot preserve a larger mask. The prototype
evaluates every candidate using the full expression, not just the
retained supports. The raw candidate bound before these reductions
is (n−1)·2^k + (3^k−2^k) for k exceptional supports; prefix states
are bounded by a geometric ternary tree. With a of the deleted
supports containing the anchor, at most 2^a·3^(k−a) leaves can
survive even before other propagation.

### Exact lower bound for prefix pruning

For pinned Z and O, every support meeting both is necessarily split.
Evaluate the full rank recurrence on the artificial Boolean vector
that marks exactly these mandatory splits as true. This need not be
a realizable cut; it is a lower bound because the recurrence is
nondecreasing in every indicator. The block term on an active
indicator has positively weighted child ranks, and on an inactive
indicator its value is one. Arithmetic must still be exact and
bounded. The connected-incidence step also gives a lower bound of 2.
Taking the maximum of the two lower bounds and pairing it with the
numeric mask of O gives a lexicographic lower bound for every
completion. If this pair is no better than an exact incumbent,
prune. A duplicate state previously pruned can stay pruned as the
incumbent only improves. Cache mandatory evaluations by their exact
support sets. Candidate and lower-bound rank evaluations share a limit;
the optional prune can cost more rank calls on weak instances.

## Reproduce

    python3 experiments/parameterized-minimum-rank/verify.py
    python3 experiments/parameterized-minimum-rank/verify.py --bench

Versioned deterministic controls include 1,033 support families (all
through four sites) compared with independent subset-cover enumeration,
including rejection below optimal cover size. Independent recursive
actual-cut ranks check pruning and canonical ties across 616 nested
DAGs and 44,088 exhaustive masks (107 instances use nonempty minimum
deletion sets). Additional tests include a rank-one mask using bit
139, an unreachable effective support, and distinct width,
arithmetic, cover-node, candidate, and logical-work limits.

Synthetic benchmark, Linux/Python, medians of three, from checked plan
through result. The exact score is the same structured cut rank in
both methods. The pruned and plain search include the crossing graph
and minimum-cover search; plain disables only incumbent pruning (not
deduplication). Exhaustive uses an independent recursive evaluator,
not an optimized Rust exhaustive implementation. The fixture has k
disjoint crossing gadgets within a connected incidence family.

| n | required k | pruned candidate + bound scores | plain candidates | exhaustive masks | pruned / plain / exhaustive ms |
|---:|---:|---:|---:|---:|---:|
| 12 | 0 | 7+0 | 7 | 2,047 | 0.20 / 0.18 / 10.54 |
| 12 | 2 | 12+1 | 12 | 2,047 | 0.32 / 0.35 / 12.16 |
| 16 | 2 | 14+1 | 14 | 32,767 | 0.59 / 0.52 / 163.24 |
| 16 | 3 | 17+1 | 18 | 32,767 | 0.64 / 0.47 / 143.39 |
| 18 | 4 | 21+1 | 25 | 131,071 | 0.79 / 0.89 / 742.04 |

The evidence supports exact parity and the claimed query reductions on
these controls, not a universal wall-time speedup. At n=16, k=3 the
bound work erased the benefit of one avoided candidate. Worst cases
remain exponential in k; Python costs, logical limits, and the rank
bit cap are not process-memory or wall-clock guarantees. No production
API, packaging, version, or release changes are included.

[preceding]: https://github.com/uberfap/adelica/pull/118
