# Canonical minimum rank with a given almost-laminar support family

Research note, not a production or release change. Attribution: uberfap
proposed the deletion-set parameterization and the ternary cases.
This is only about the checked structured nonzero grammar, with the
rank recurrences in [the laminar note][laminar]. In particular, it does
not extend to arbitrary explicit tensors.

## Theorem

Let V be the canonical root site order, n = |V| ≥ 2, and orient each
proper cut S by leaving the first root site (the anchor) out of S.
The remaining site order supplies the mask bits, least significant
first. Let F be the set of distinct **effective supports**:

- reachable diagonal placements with cardinality d > 1 and at least
  two sites;
- reachable full-block placements with at least two sites and total
  multiplicity > 1 (equivalently, two or more positive terms, or one
  term with multiplicity greater than one).

Suppose deleting a given subset E of k members of F leaves a laminar
family. The lexicographically least pair (exact rank, mask) is found
using at most

    (n − 1) · 2^k + (3^k − 2^k)

exact rank evaluations. This is a query count, not a bound on exact
arithmetic or on locating E. The highest differing site compares masks
without a machine-integer width restriction.

## Why effective splits give strict rank progress

For two *actual* cuts T and S, suppose every effective support split by T
is split by S. Every reachable node then has rank on T no larger than on S:
the unit gives one, a diagonal of size d gives 1 + (d − 1) δ, lifts preserve
rank, products multiply positive integers, powers are positive, and active
block sums sum positively weighted child ranks. An inactive block sum has
rank one. In a one-term block sum of multiplicity one, the gate can be
removed from this recurrence: if the local cut does not split the block
placement then the child has a trivial induced cut and rank one, too.
No other meaning of the tensor is changed. Singleton placements never
split, and a size-one diagonal is always rank one.

If some effective support splits S but not T, select a reachable node
responsible for that support. Its rank is at least two on S and exactly
one on T: either d > 1 or the active block has total multiplicity > 1.
Choose any occurrence path from that node to the root. The strict
difference survives each lift, product or positive power. A block
ancestor's placement contains the descendant support, so that ancestor
is active on S. If it is active on T it preserves strictness by the
positive weight of the path child. If it is inactive on T it has rank
one there, while on S the path child alone provides rank at least two.
Induction along the path proves strict root improvement. Shared or
repeated occurrences do not cancel because all operations here are
monotone with positive factors. This proves strictness for feasible
cut vectors, not for artificial indicator assignments that turn off an
ancestor and turn on a descendant.

## Construction and completeness

Complete F minus E with the full root and all singleton sites to make
an inclusion hierarchy. Its internal nodes each partition into at least
two children, hence there are at most n − 1 internal nodes. The only
artificial clusters are the root (if not already effective) and missing
singletons.

Enumerate three states for each e in E: all zero, all one, unconstrained.
Collect a union Z of the all-zero sets along with the anchor, and a union
O of the all-one sets. Discard inconsistent branches (Z intersects O).
Every branch candidate respects these pins. For each fixed oriented S,
look at the branch specifying the side of every *unsplit* exceptional
support and leaving the split exceptional supports unconstrained. Any
feasible candidate in this branch splits no new exceptional support
relative to S.

### O nonempty: a single representative

Let U be the union of maximal hierarchy clusters that meet O and avoid Z
(maximal by inclusion among clusters satisfying both tests). They are
disjoint and cover O; U is a proper oriented cut since it avoids Z and
contains O. A Z-avoiding cluster meeting O is fully selected: it lies
within a maximal selected cluster. A cluster with Z and no O is disjoint
from U: any intersection with a selected cluster forces containment in
one direction, which would either place O inside that cluster or Z inside
the selected cluster. A cluster containing neither kind of pin is wholly
inside or wholly outside U: an intersecting selected cluster cannot lie
inside it because it meets O. Hence the clusters split by U are exactly
those meeting both kinds of pin. Such clusters split every feasible S.

If U contains a site outside S, a maximal selected cluster H contains
both that site and some site of O inside S. Thus H is split by S and not
by U. It cannot be the artificial root, because the root contains the
anchor in Z, and it cannot be a singleton, because S splits it. So H is
an effective support and strict rank progress follows from the preceding
section. If U instead is a subset of S, it has no larger mask. In either
case U has lexicographically no greater (rank, mask) than S.

### O empty: at most n − 1 representatives

At each internal node H choose the smallest-mask child avoiding Z, if
such a child exists. Given any branch-feasible proper S, choose an
inclusion-minimal hierarchy node H split by S. Such a node exists
because the root splits. Every child lies wholly on one side, and
some child D lies inside S, avoiding Z. The chosen child C has mask no
larger than D and hence no larger than S. It splits exactly H and its
ancestors in the hierarchy, all of which split S. Thus C has both
no larger rank and no larger mask. The chosen child is nonempty and
avoids the anchor, so it is proper and respects the pins.

### Ranking the candidates

Evaluate each candidate's full expression rank, including every
exceptional support. The argument maps every proper oriented S to a
candidate whose (rank, mask) is lexicographically no greater. Conversely
every candidate is itself a proper oriented cut. Therefore the minimum
over candidates is precisely the canonical exhaustive answer. The
2^k branches without an all-one state yield at most n − 1 candidates
each. Other branches yield at most one apiece. Inconsistent branches
only reduce the bound. If a of the exceptional sets contain the anchor, their
all-one branches can be omitted: replace 3^k in the bound by
2^a · 3^(k−a). Duplicate pins and candidate masks can also be deduplicated.

## Neutral counterexample and general monotone fallback

Do **not** make the one-representative tie claim for an arbitrary
monotone objective or a hierarchy with neutral syntactic supports.
On sites 0,1,2,3 (site 0 anchored), take a product of the binary
diagonal on {1,2} and a size-one diagonal on {1,3}, lifted to the root.
If {1,2} is exceptional and the neutral {1,3} is retained, the true
rank-one canonical cut {1,2} has compressed mask 3. Its branch pins
{1,2} to one, and the sole representative becomes {1,2,3} (mask 7).
The {1,2} all-zero branch supplies {3} (mask 4); the unconstrained
branch's smallest children {1} and {2} both have rank two. The
unreduced algorithm thus returns {3} incorrectly; dropping {1,3}
from the effective hierarchy fixes the result. Neutral one-term sums
need analogous gate normalization.

There is a separate, more general method for plateaus. For a merely
coordinatewise nondecreasing score, U gives the minimum *value* of an
O-nonempty branch even if its mask is not first. Once the value is
known, pin free sites from the most significant downward. Test each
site pinned zero by rerunning the one-representative value oracle
(O remains nonempty). Keep the zero pin exactly when the optimum
value is unchanged; otherwise force one. Standard prefix feasibility
then yields the first mask in that branch. O-empty branches already
provide a no-larger mask, so this fallback remains within O(3^k n)
score evaluations. The structured effective-support theorem avoids
the extra pinning.

## Finding a deletion set and charging the rest

Build the crossing graph with distinct effective supports as vertices;
two are adjacent if they meet and neither contains the other. Deleting
a vertex cover is equivalent to leaving a laminar family: an uncovered
edge is precisely a retained crossing. To find a cover of size at most
k, choose a remaining edge and branch on removing either endpoint,
decrementing the remaining budget. This is exhaustive because every
cover includes at least one endpoint of that edge. The search tree has
at most 2^(k+1)−1 nodes; iterative deepening to find the smallest cover
changes only a constant factor in total search-node bound. A naive
implementation builds all support pairs and scans remaining edges per
branch. Neither that preprocessing nor the rank recurrence is included
in the rank-evaluation count above. This simple algorithm is for the
support-crossing graph, not for general algebraic structures.

Given the retained hierarchy, its ≤2n−1 clusters can be scanned once
per branch to form U or to find eligible children, with bitset costs
proportional to the mask width. The prototype uses unbounded Python
integers; an implementation could use checked sorted supports/bitsets
and one shared query budget. For practical use a caller must bound
branch count, support and mask buffers, exact recurrence work and
intermediate integer length. A rejected or exhausted query must not
claim a minimum. This note makes no promise of speed on large k.

## Reproduce

Run:

    python3 experiments/almost-laminar/verify.py

The independent set/cut oracle checks all 1,033 support families (7,193
proper oriented cuts) through four sites and 3,000 seeded families
(501,000 cuts) at five through ten sites. It checks canonical rank and
mask separately against exhaustive evaluation on 480 nested
structured DAGs (19,680 masks; 228 crossing and 239 tied examples)
and samples 11,843 comparable split-vector controls. The neutral
counterexample and 175 generic plateau controls check the need for
either normalization or prefix pinning. This is verification for the
specified structured recurrences; it is not machine-checked proof, a
novelty claim, or a release gate.

The optional `--bench` compares the canonical result with exhaustive
cuts on three synthetic products of independent binary diagonals,
using a given three-support deletion set and the same exact score for
both paths. In a Linux Python 3 run (three-repeat medians, model
construction excluded, no deletion-set search), n=12,16,18 used
62,94,110 candidate evaluations versus 2,047,32,767,131,071 masks;
times were 0.16,0.27,0.32 ms versus 3.32,78.72,296.94 ms. These
are prototype fixture timings, not production rank or memory results.

[laminar]: https://github.com/uberfap/adelica/blob/077fc287581d0ba3458e1e59d278a310579b1f55/docs/research/laminar-minimum-rank.md
