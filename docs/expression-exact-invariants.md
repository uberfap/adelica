# Exact analysis of checked placement expressions

These operations use the standard unweighted copy-label basis. They are
not a general tensor evaluator, contraction engine, or spectral proof.
Site IDs, not coordinate equality, determine which basis labels are grouped.
Cuts are indexed by the root node's canonical site list.

Write d(s) for the local dimension at site s, u for the number of nonzero
entries, and r(A) for the flattening rank at the cut A. The ambient number
of entries is always the product of the resulting d(s), including zeros.
Every expression entry is zero or one in this model, so u is also the exact
squared Frobenius norm. Its logarithmic norm is an estimate.

| Node | Local dimension d(s) | Support u | Cut rank r(A) |
| --- | --- | --- | --- |
| Unit | 1 | 1 | 1 |
| Diagonal of size d | d | d | d on a proper cut, 1 otherwise |
| Lift to a larger placement | Retain child dimensions, use 1 at new sites | Retain child support | Use the induced child-local cut |
| Grouped product | Multiply incident dimensions | Multiply child supports | Multiply ranks of induced child-local cuts |
| k-th power | Raise each dimension to k | Raise support to k | Raise rank to k |
| Full-placement block sum with copies mᵢ | Sum mᵢ dᵢ(s) | Sum mᵢ uᵢ | Sum mᵢ rᵢ(A) on a proper cut; 1 otherwise |

The diagonal lists the repeated basis label at every incident site. A lift
adds a unit basis label; a grouped product enumerates independent child
labels even at a shared site and concatenates those labels without
contracting them. A flattening of the product is therefore a row/column
permutation of a Kronecker product. At a proper full-placement block-sum
cut, each side sees the block label at one or more sites. Row and column
spaces therefore separate the copies and the matrix is block diagonal.
In contrast, an all-false or all-true cut of any nonzero node is one vector
and has rank one. This includes a child-local trivial cut induced by a
proper parent cut after padding. The checks do not infer block separation
for an ordinary sum or a sum tagged at only some sites.

On a triangle, take the padded AB and AC binary diagonals. Their full-placement
block sum has local dimensions (4, 3, 3), ambient count 36 and support 4.
Its singleton ranks are (4, 3, 3), but both trivial cuts have rank 1.
The grouped overlap product instead has singleton ranks (4, 2, 2).

## Resource and representation contract

Queries examine only reachable predecessor nodes; cuts can prune trivial
child subgraphs before sizing exact quantities. Shared nodes are evaluated
once per query, while repeated references still contribute their full
multiplicity. Counted copies are multiplied or exponentiated by squaring,
not materialized. Exact nonnegative values are returned as canonical
little-endian base-2^32 limbs, with numeric order and checked u128 conversion.
Approximate log estimates are not ordering keys or certificates.

Each query has separate logical work and exact-result limb caps. The
implementation charges graph/edge traversal, relevant site processing,
and exact limb copying/arithmetic. Integer temporaries may use one extra
carry limb. The caps do not account for the already allocated arena,
allocator/container overhead or elapsed time. The query fails rather than
rounding, saturating or returning a partial answer. The support-only and
cut-only entry points do not require the ambient tensor to fit.
