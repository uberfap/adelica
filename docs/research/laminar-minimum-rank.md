# Exact minimum rank with a jointly laminar support hierarchy

This note promotes only the exact laminar class in [#99][research] to
the checked structured expression API. The intersection relaxations
and search experiments in that draft are separate.

A family of subsets of the root placement is **laminar** if each pair
is disjoint or nested. Include the effective supports: reachable
shared diagonals with cardinality greater than one and full-block sums
with more than one total copy. Cardinality-one diagonals have constant
rank one. A one-copy block sum has the same rank as its colocated child
even when the local cut is trivial, so the sum adds no extra support;
the child's own effective supports still count. Repeated supports are
the same set, and singleton or full-root supports never cross. Add the
root and all singleton leaves. The resulting inclusion hierarchy has
at most n−1 internal nodes for n sites because the children of every
internal node partition it and there are at least two children.

## Monotonicity and the first minimum

Write δ(P,S) for whether a root cut S splits support P. For the checked
expression grammar the rank of every node-local cut is a
coordinatewise nondecreasing function of these δ(P,S):

- A unit gives one, a diagonal of size d gives 1+(d−1)δ(P,S).
- Lifts preserve the rank. Independent products multiply positive
  ranks; a positive power raises the rank to its counted exponent.
- A full-block sum on P gives 1 on trivial induced cuts of P. On a
  proper induced cut both sides contain a site of P and distinguish
  the local blocks, so its rank is the sum z of the child ranks
  weighted by their positive multiplicities. Equivalently the formula
  is 1+δ(P,S)(z−1), nondecreasing since z≥1. For a one-copy sum,
  the sole child has placement P and already has rank one on a
  trivial cut, so its rank passes through without a new δ(P,S).

These claims use only the shared-label and full-block recurrences;
they make no statement about arbitrary tensors. A shared node may
be used more than once without changing monotonicity.

Orient each proper cut so the first canonical root site, called the
anchor, is not selected. Remaining sites are ordered from least to
most significant mask bit. For each internal hierarchy node H
choose in advance its smallest-mask child omitting the anchor.
There is always one, since H has at least two disjoint children.
For siblings, the highest selected site suffices to compare their
masks, since the nonempty children are disjoint.

Given any proper oriented cut S, choose an inclusion-minimal
hierarchy node H split by S, which exists because the root splits.
Each child of H lies wholly in or wholly out of S. At least one
child D is wholly in S, so D omits the anchor. The chosen child
C of H satisfies mask(C)≤mask(D)≤mask(S). The cut C splits exactly
H and its ancestors in the hierarchy. They also split S, so
δ(P,C)≤δ(P,S) for every relevant P and rank(C)≤rank(S).
Therefore the lexicographic minimum of (rank, mask) on the candidate
list is exactly the first global minimum. The same proof works for
any coordinatewise nondecreasing objective of the split indicators,
although this API evaluates only exact structured ranks.

For arbitrary mask widths, compare the descending selected-site
lists. The first differing site in those lists is the highest
differing mask bit; an exhausted list is smaller than a longer
list sharing its prefix. No packed mask or signed conversion is
required.

## Implementation and limits

Visit distinct non-singleton supports in decreasing cardinality,
with the full root first. Each site keeps the smallest inserted
support containing it. A new support has one parent exactly when
all its sites have the same owner. Different owners give a
crossing witness: take the smaller of two differing owners
(arbitrary on equality). It contains its sampled site and
excludes the other's, since earlier owners are disjoint or nested
and the other owner is not a proper descendant. The new support
cannot contain that smaller owner, by decreasing cardinality and
deduplication. Implicit singleton leaves finish the hierarchy.

For r reachable nodes and total membership M across distinct
relevant nontrivial supports, construction uses O(r log(r+1)
+ M log(n+1) + n) ordinary operations and O(r+n) non-arithmetic
scratch, excluding the existing plan. One shared exact rank pass
per internal node reuses the plan and scalar recurrence. The count
of passes is independent of arithmetic size, but compressed powers
can have large ranks. A logical work allowance, per-value limb cap
and charged scratch preflight bound the query; failure never
returns a partially checked answer or silently substitutes an
estimate. No wall-clock or allocator-size guarantee is implied.

Build the plan with its own separate graph limits. Run native checks
with `cargo test --locked --test laminar_minimum_rank`. The suite
checks the canonical first mask on deterministic nested DAGs against
exhaustive cuts, including counted blocks, non-laminar diagnostics,
masks wider than u128, and explicit budget failures.

[research]: https://github.com/uberfap/tensor-geometry/pull/99

