# Minimum cut-rank bounds for explicit placed expressions

This note is limited to the explicit, nonzero diagonal/copy, lift, grouped
product, power and counted full-block-sum grammar. It proves an exact
reduction for one structured subclass, along with lower certificates and
counterexamples. It introduces no production solver or generic recognition
claim. All proper site cuts are considered, whether or not geometrically
separable: the planar coordinates label a placement but do not enter these
flattening ranks. For a geometry-restricted minimum, the same lower bounds
are valid, but exactness and the stated minimizers need not persist.

## 1. Independent products and exact rank on support chains

Fix a nonempty distinct-site set $V$ of size at least 2. A proper cut
is $\varnothing\ne S\subsetneq V$. Write $\delta_E(S)=1$ when the cut
splits a support $E$ (and zero otherwise). Group equal supports within
each product, multiplying their positive integer dimensions. Remove
singleton supports or dimension-one factors from the rank formula.
They may still be part of the tensor's declared geometry or dimensions;
this is not a representation change.

For independent shared-index product $j$, let $d_{j,E}>1$ be each
remaining grouped dimension. A crossing copy has flattening rank
$d_{j,E}$ while a noncrossing one has rank 1. Blocks are independent, so

$$
r_j(S)=\prod_E d_{j,E}^{\delta_E(S)}.
$$

This is the rank law for graph/shared-index tensors in ATG §2; the
weighted hypergraph cut representation for $\log r_j$ follows. For a
nonempty support $E$, its split indicator is the sum of the two
coverage indicators for $S$ and $V\setminus S$, minus 1. Each
coverage indicator is submodular (also after complementing its
argument), so nonnegative weighted combinations are submodular.
For a
positive counted full-block sum of products on $V$ (explicitly padding
each child first), any proper cut splits the copy labels on both sides.
The flattening matrix is block diagonal, so

$$
R(S)=\sum_j m_j r_j(S),\qquad m_j\in\mathbb Z_{>0}.                 \tag{1}
$$

The rank on a trivial cut is 1, not (1). These matrix arguments require
one common field but do not impose its characteristic.

**Chain theorem.** Suppose a product's distinct effective supports are a
chain $E_1\subsetneq\cdots\subsetneq E_k$ with dimensions $d_1,\ldots,d_k$.
Then for *every* cut, proper or trivial,

$$
r(S)=1+\sum_{i=1}^{k}(d_i-1)\left(\prod_{\ell>i}d_\ell\right)
                    \delta_{E_i}(S).                             \tag{2}
$$

Indeed if a cut splits $E_i$, it splits every larger support. Its
crossing supports are a suffix (possibly empty), and on that suffix the
right-hand side telescopes because
$(d_i-1)\prod_{\ell>i}d_\ell=\prod_{\ell\ge i}d_\ell-\prod_{\ell>i}d_\ell$.
In particular, for a full-block sum where each product's supports
form a chain (which may differ between products), (1) is a constant
$\sum_jm_j$ plus a **single nonnegatively weighted hypergraph cut** on
proper cuts. Established weighted hypergraph minimum-cut methods may
therefore be used for this explicit subclass, including known
terminal-constrained versions. The reduction is in rank, not just
log rank, and uses exact integer weights.

Two incomparable supports cannot generally be added to one chain
and treated by (2). For example take precisely two nontrivial supports
$E,F$ with $u\in E\setminus F$, $v\in F\setminus E$. Across $\{u\}$,
$\{v\}$, $\{u,v\}$ and $\varnothing$, the ranks are respectively
$d_E,d_F,d_Ed_F,1$. Thus rank minus 1 is not submodular for this
product: $d_E+d_F<d_Ed_F+1$. Every ordinary nonnegative weighted
hypergraph cut is submodular. This only rules out this unrestricted
replacement; it says nothing about whether some multi-summand
instances outside the chain class have another weighted-cut form.

**Chain lower bound.** For any supplied partition of each product's
supports into disjoint inclusion chains, apply (2) to each chain.
Let its nonnegative weighted cut increment be $g_{j,\ell}(S)$.
For every proper cut,

$$
R(S)=\sum_j m_j\prod_\ell(1+g_{j,\ell}(S))
 \ \ge\ R_{\rm ch}(S):=\sum_jm_j+\sum_{j,\ell}m_jg_{j,\ell}(S).     \tag{3}
$$

Equality at a cut holds exactly when no summand has two chain
increments strictly positive (all coefficients are positive).
On any nonempty finite cut family, the minima of the two sides
agree exactly when at least one minimizer of the right side meets
that condition. Proof: a cut minimizing the true rank at the lower
value must attain equality and minimize the right side; the reverse
direction follows by using the indicated cut.

For comparison, $L_1=\sum_j m_j\min_{S\text{ proper}}r_j(S)$ is valid
because sums of separate minima bound the minimum of the sum. It is
exact iff the products share a proper minimizing cut. $L_2$ is the
minimum of (3) when every grouped support is its own chain. Merging
chains only when their union is still a chain weakly strengthens that
pointwise surrogate because the exact chain product retains additional
nonnegative terms. No effort to optimize the chain partition is assumed.
For a small strict example, on three sites take three products, each
consisting of a full binary diagonal and one of the three binary
pair wires, and sum them in full blocks. For every proper cut its
three ranks are $4,4,2$ in some order; (2) gives the exact sum 10,
whereas singleton chains in (3) give 8.

## 2. The recursive pair certificate $L_3$

For a DAG node $v$ and a pair $u\ne w$ of root sites, define a positive
integer $p_v(u,w)$. Use 1 whenever either endpoint is absent at $v$.
Otherwise use 1 at a unit, the copy dimension at a diagonal, the child
value at a lift, the product of child pair values at a grouped product,
the corresponding exponent at a power, and $\sum_jm_j p_j(u,w)$ at a
counted full-block sum. Products and powers use actual occurrence
counts; memoizing a shared node does not identify its independent
factors. In particular use the block-sum rule only when both endpoints
are present at the sum.

For any cut of the root separating $u$ from $w$, induction on the DAG
gives $r_v(S)\ge p_v(u,w)$ with $r_v$ evaluated on the induced cut. If an
endpoint is absent, a nonzero flattening has rank at least 1, which
suffices. Otherwise the induced cut is proper, and diagonal, lift,
Kronecker product, power and block-diagonal laws give the corresponding
monotone recurrence. This proof includes nonmatching product
placements, lifts and zero edge activity within descendants.

Let $p=p_o$ at the root and set

$$
L_3=\min_{\varnothing\ne S\subsetneq V}\ \max_{u\in S,\ w\notin S}p(u,w).
                                                                    \tag{4}
$$

Then the minimum proper-cut rank is at least $L_3$. The algebraic
compression in (4) is exact: **the smallest edge weight of any
maximum-total-weight spanning tree** of the complete pair-weight graph
is $L_3$. For proof, write $b$ for a smallest tree edge. Every proper
cut crosses some tree edge, so its maximum is at least $b$. Remove a
tree edge of weight $b$ and cut the resulting components. If a
crossing edge weighed more than $b$, replacing the removed edge by
it would increase the tree weight, a contradiction. This cut has
maximum crossing weight exactly $b$.

The tree certifies the pair bottleneck, not the tensor rank of its
fundamental cuts. [Gomory–Hu][gh] supply the classical cut-equivalent
tree for undirected network capacities, including actual cut witnesses.
No such witness property is used or claimed here. A rank witness is a
separate cut with independently evaluated rank equal to the lower
bound. If it is found, the lower bound is an exact minimum by sandwich;
without it the result remains a lower certificate.

## 3. Pair-conditional linear excess for independent products

We now assume exactly the form (1), with independent products as
summands, not arbitrary children. For a terminal pair $(u,w)$ write
$S:u|w$ for a proper cut separating that pair. Each $f_j=\log_b r_j$
is an ordinary nonnegative weighted hypergraph cut function for any
base $b>1$. Its individual exact minimum $a_j=\min_{S:u|w}f_j(S)$
gives a stronger pair weight than the raw recursive bound:
$\sum_jm_j b^{a_j}\le \min_{S:u|w}R(S)$. Equality here holds precisely
when all products share a pair-separating minimizing cut; separate
witnesses need not be compatible. The known weighted hypergraph
terminal cut result applies to each $f_j$; we do not presume rounded
logarithms give exact minimizers in a binary64 implementation.

**Integer common-base theorem.** Further assume all grouped dimensions
are powers of a common integer $b\ge 2$. Thus each $f_j(S)$ and $a_j$
is a nonnegative integer. Define the conditional lower bound

$$
B_{u,w}=\sum_j m_j b^{a_j}+(b-1)
   \min_{S:u|w}\sum_j m_j b^{a_j}(f_j(S)-a_j).                    \tag{5}
$$

Only ordinary weighted hypergraph terminal cut values occur in (5):
the second objective, apart from a constant, is a single nonnegative
integer weighted hypergraph cut. For $n\in\mathbb Z_{\ge0}$,
$b^n=(1+(b-1))^n\ge1+(b-1)n$, with equality exactly for $n=0,1$.
Applying this per summand proves (5). In particular:

- It is strictly above the sum of individual conditional minima iff
  there is no common minimizing cut, because the excess terms are
  nonnegative, the weights are positive and the cut family is finite.
- It attains the true conditional minimum iff at least one minimizer
  of the surrogate in (5) has $f_j(S)-a_j\le1$ for every $j$.
  The equality criterion follows by the same two-sided argument as
  for (3): a cut attaining the lower bound must also minimize the
  surrogate and make every Bernoulli inequality an equality.

The pair-weight bottleneck proof still applies after replacing
$p(u,w)$ by $B_{u,w}$, or by the maximum of available valid pair
weights. This is a lower bound, even though its hypergraph subproblems
are known exactly in the mathematical common-base model. We do not
provide a new terminal-cut solver, an exact optimizer for arbitrary
blocked sums, or a method for discovering a common base. For
incommensurate factors the ordinary real tangent
$b^x\ge 1+(\log b)x$ for $x\ge0$ gives the analogous analytical lower
bound with equality only at $x=0$; real-valued capacities alone
do not provide an exact finite-precision implementation.

## 4. Small counterexamples and exact families

**Minimal strict failure of separate exact pair minima.** On
$V=\{A,B,C\}$ take the full-block sum of
$AB(d)\otimes AC(e)$ and $AB(d)\otimes BC(e)$, with $2\le d<e$.
The singleton ranks of the sum are
$(d(e+1),d(e+1),2e)$, so its minimum is $2e$. The sums of exact
per-child conditional minima for pairs $AB,AC,BC$ are
$2d,e+d,e+d$. Their maximum spanning tree uses $AC$ and $BC$, with
bottleneck $e+d<2e$. The two tree-edge cuts isolate $A$ and $B$;
neither minimizes the sum. The gap grows with $e$ and the ratio of
true rank to this lower bound tends to 2 with fixed $d$.
This is minimal in the one-block independent-child class as measured
by sites and summands: two sites leave one proper cut up to complement,
and one summand has exact pair weights by definition. For $d=2,e=4$,
(5) gives weights $8,8,8$, so the strengthened bottleneck is exact.

**Within a common base, sharper can still be lower.** On the same
three sites take three products, each the binary-wire-shaped star
centered at a different vertex, with both wire dimensions $d\ge2$.
Every cut has rank $d^2+2d$. Here $L_1=3d$,
$L_2=4d-1$, raw $L_3=2d+1$, and the sum of exact per-term conditional
minima gives pair bottleneck $3d$. Using $b=d$ in (5) gives
$d^2+2d$ since all exponent increments are 0 or 1. In contrast
choosing the valid common base $b=2$ with $d=2^k$ gives the smaller
bound $d(3+k)$; for $k\ge2$ it is strict. The base is therefore part
of the certificate, not an irrelevant numerical convention.

**Recursive pair certificate can dominate the grouped linear bound.**
Take $k\ge1$ extra sites $D_i$. Both products contain all guard
wires $BD_i$ of dimension $2^{k+1}$. The first has all $k$ binary
copies on $\{A,B,D_i\}$, and the second on $\{B,C,D_i\}$, one copy
per listed support. Give both products multiplicity one. If a
guard crosses, the sum is at least $2^{k+2}$. Otherwise all $B,D_i$
are on the same side, and a proper cut separates at least one of
$A,C$ from them. Isolating $A$ attains the minimum $2^k+1$.
The raw pair weights on $AB,BC$ are $2^k+1$, and each $BD_i$ has
weight $2^{k+3}$. They span a tree; the $A$ singleton cut has maximum
pair weight exactly $2^k+1$, so $L_3$ is exact here. Meanwhile
$L_1=2$ by the isolated padded sites, and the grouped linear
surrogate gives $L_2=k+2$. Thus neither grouped linear nor recursive
pair bounds dominate the other on this class.

## Literature and reproduction

[Arithmetic tensor geometry][atg], §2, gives the flattening rank
law for independent shared indices. [Euclidean geometry in the
asymptotic spectrum of tensors][egt], Theorem 1.1 and §1.1,
distinguishes cut flattening ranks from the compatible spectral price;
nothing here optimizes that price or restricts to line-cut support.
[Lawler][lawler] supplies the classical flow reduction for hypergraph
cut values, and [Queyranne][queyranne] the established symmetric
submodular minimization theorem used in the independent-product setting
of [#76][i76]. Section 2's maximum-spanning-tree exchange is elementary;
the distinction from network cut-equivalent trees is important.
The telescoping and conditional bounds are presented as deductions for
this explicit grammar, with no novelty or priority claim.

Run `python3 experiments/minimum-rank-theory/verify.py` for bounded,
deterministic integer checks: nested DAG induction and pair bottlenecks,
chain and grouped identities, and exhaustive verification of the few
small witness families and conditional equality tests. The script does
not implement a general optimizer, use a production evaluator, or
assert reproducibility outside the bounded fixtures.

[atg]: https://github.com/openai/math/blob/25d68c071b4859f800ddbe07a3d51f37830104d2/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf
[egt]: https://github.com/openai/math/blob/25d68c071b4859f800ddbe07a3d51f37830104d2/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/paper.pdf
[gh]: https://epubs.siam.org/doi/10.1137/0109047
[lawler]: https://doi.org/10.1002/net.3230030306
[queyranne]: https://doi.org/10.1007/BF01585863
[i76]: https://github.com/uberfap/adelica/issues/76
