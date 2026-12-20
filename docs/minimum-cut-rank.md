# Minimum cut rank as a hypergraph cut

This note scopes a possible follow-up for the **existing independent shared-index
model**. It does not change `cuts` or `cut_extrema`.

## Objective

Use one vertex per site ID, including coincident and isolated sites, and one
hyperedge for each index support. An index of cardinality `d` contributes its
factor `d` once if the cut splits that support. Therefore minimizing the
exact cut rank is equivalent, in real arithmetic, to minimizing the sum of
`log₂(d)` over split supports. Singleton edges and cardinality-one edges can
be ignored in this objective, but a crossing cardinality-one edge still
belongs in a returned exact factor list.

## Minimum and maximum are different

For a fixed source and sink, the ordinary weighted hypergraph **minimum** cut
has a standard directed graph reduction, using one in/out pair per hyperedge
([Lawler, 1973](https://doi.org/10.1002/net.3230030306)). The middle arc pays the
hyperedge weight; the incidence arcs are given a capacity larger than the total
hyperedge weight. A split forces payment once, and an unsplit support can
avoid payment. For a global nontrivial minimum, fix site 0 on one side and
take the minimum across all choices of a distinct opposite terminal. Every
nontrivial cut appears in at least one such subproblem up to complement.
This argument is for the unbalanced minimum, not a balance-constrained
partition.

The same reduction does not find the **maximum** rank. Even with
cardinality-two supports of size two, `log₂` rank is exactly the number
of crossing edges in an ordinary graph Max-Cut problem. The full
`cut_extrema` interface still requests both extrema; no maximum solver or
optimizing claim is introduced here.

## Exactness and API contracts

When all varying cardinalities are powers of two, their logarithmic weights
are exact integers. For other cardinalities, binary64 logarithms may merge or
reverse the order of close exact products. Recomputing a winning candidate's
rank with `cut_rank` or comparing tested witnesses with `CutRank::cmp_value`
does not certify the minimum among untested cuts. An exact minimum-only
implementation needs an exact or otherwise certified comparison strategy.

A minimum-only solver would also need a separate contract or explicit proof
that it preserves both existing observables:

1. Ties in `cut_extrema` return the first canonical mask, with site 0 false
   and site 1 the least significant bit. A feasible minimum alone does not
   prove that its witness is first in this order.
2. The current limit rejects an insufficient or overflowing **full cut
   count** before scanning. A flow's iteration count or graph size is not
   an interchangeable budget.

Keep the exhaustive reference for any future comparison, including exact ties,
isolated or coincident sites, u128 overflow, and insufficient limits.
