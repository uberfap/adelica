# Minimum cut rank as a hypergraph cut

`TensorProduct::minimum_cut` finds a nontrivial minimum, with the same exact
witness as `cut_extrema`: site 0 is false and exact ties keep the smallest
mask, considering site 1 the least significant bit. The algorithm has no
machine-word restriction on that mask. It has separate work and arithmetic
limits; these are not interchangeable with `cut_extrema`'s limit on the full
number of cuts. No partial result is returned on a limit error.

## Why this objective works

Each site ID is a vertex, whether it is isolated or happens to coincide
geometrically with another site. For an index of cardinality `d` and
nonempty support `E`, let `δ_E(S)` be 1 if `S` splits `E`, 0 otherwise.
The exact rank is the product over split supports; its binary logarithm is
the symmetric set function

`f(S) = Σ_E log₂(d_E) δ_E(S).`

The support-splitting indicator is submodular: it equals 1 minus the indicator
that `E` is contained in `S` minus the indicator that `E` is contained in
the complement of `S`. Both containment indicators are supermodular (if
neither contains `E`, the union or complement of the intersection still
may; if exactly one does, so does the larger corresponding set). Positive
weighted sums preserve this property. Singletons and cardinality-1 factors
can be omitted; full supports can also be omitted from optimization because
they add the same to all nontrivial cuts. The final witness reconstructs the
original factors, including omitted crossing factors.

Use [Queyranne's pendant-pair algorithm](https://doi.org/10.1007/BF01585863):
each phase considers a partition into active blocks. Unions and intersections
of block sets lift to unions and intersections of sites, so the contracted
objective is still symmetric and submodular. Starting with an arbitrary
block, append the unselected block `t` minimizing
`f(W ∪ {t}) − f({t})`, where `W` is the existing prefix. Queyranne's
pendent-pair theorem says the last block's singleton cut is cheapest among
cuts separating the final two blocks. Compare that witness and contract the
pair. Every cut not separating the pair survives; the least-cost cut that
disappears was just checked. Thus the phases find the global minimum. The
algorithm has `O(n³)` candidate scores over `n` original sites.

### Exact scores instead of logarithms

Subtract the prefix constant `f(W)` and change sign, so maximizing the
exponentiated score is equivalent to minimizing the phase key. For each
contracted edge incident to `t`, ignore the edge if it has only one block.
Otherwise the edge contributes `log₂(d)` to `f({t})`. Appending `t`
changes the edge's contribution to `f(W)` as follows:

| Contracted blocks already in `W` | Change in `f(W)` | Multiply score by |
| --- | --- | --- |
| None | `+log₂(d)` | 1 |
| All but `t` | `−log₂(d)` | `d²` |
| The remaining case | 0 | `d` |

All other edges cancel. The score is thus one positive integer product,
compared in base 2³², without division, generic factorization, or
floating point. A phase builds deduplicated incidences in a linear scan
of supports; each score only scans the candidate's incidences. Updates track
how many blocks of each edge are in the prefix. Products may be much wider
than `u128`; a cap can reject an intermediate phase score even if the final
rank fits in one limb. Each edge occurs at most squared in a score, so its
unlimited bit length is linear in the total bit length of the input
cardinalities, not in the dimension of any dense tensor.

### Exact first-mask ties

For proof only, give every star edge `(0,i)`, with `i > 0`, weight
`ε · 2^(i−1)`. The perturbation is itself a nonnegative weighted hypergraph
cut, and its coefficient is the canonical mask `M(S)` of the side opposite
0. There are finitely many comparisons of cut objectives and phase keys
over every possible contraction. Take any sufficiently small positive `ε`
preserving all their strict primary inequalities (take less than the minimum positive
primary gap divided by a positive upper bound for the absolute differences
of secondary keys, or any positive value if all primary keys tie). On primary ties the resulting objective and keys are exactly their
lexicographic versions. The actual solver never evaluates `ε` or any mask
with integer arithmetic.

Always begin `W` with the block of site 0. For a different block `t` its
sites are all on side opposite 0 in its singleton cut, so
`M(W ∪ {t}) − M({t}) = M(W) − 2 M({t})`. The least phase key thus breaks
primary ties in favor of the largest mask of `t`. Two distinct active
blocks are disjoint, so the higher mask is precisely the one containing
the largest original site among them. Site 0's block is never the last
block and hence survives as representative 0. Comparing equal-rank phase
witnesses by descending site order implements the canonical mask comparison
at the end without building a bitmask integer.

## Scope: neither maximum cuts nor arbitrary expression cuts

The maximum already includes ordinary Max-Cut if each support is a size-two
binary index. The minimum implemented here does not change `cuts` or
`cut_extrema` and does not solve maximum or balanced cuts.

For a concrete general-expression obstruction, put a binary wire on `AB`
and a binary wire on `CD`, pad each to `ABCD`, and take their fully
disjoint block sum. At `AC, AB, A, ABC` its ranks are `4, 2, 3, 3`: the
submodular inequality for the logarithms would require `4·2 ≥ 3·3`, which
is false. The companion test constructs the expression and independently
flattens its dense basis entries. Raw rank itself is not a substitute: for
the product of three binary edges `AB, AC, AD` the ranks at `AB, AC, A, ABC` are `4, 4, 8, 2`, and adding a fully disjoint all-site unit block gives
(5,5,9,3), both also violating raw-rank submodularity.

A sufficient, not necessary, condition that does preserve log-rank
submodularity across a full block sum is proportional child rank profiles
on **every nontrivial cut**. With a child of symmetric submodular log-rank
as reference, the block sum's rank is `C` times that child's rank on
every nontrivial cut, with `C ≥ 1`; the rank of the empty/full cut stays 1.
Thus the logarithms add the weight `log₂(C)` on the one full-support edge.
This observation does not supply a polynomial way to recognize the
condition or an optimizer on arbitrary expression DAGs.

The weighted cut objective for products also admits the standard directed
minimum-cut reduction of [Lawler (1973)](https://doi.org/10.1002/net.3230030306).
That real-weight model does not itself solve the problem of certifying the
order of close floating-point products. Neither exact replay of a returned
candidate nor testing it against a few other witnesses is a certificate
unless the solver's comparisons are themselves justified.
