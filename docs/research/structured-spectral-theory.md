# Cut information and spectral cost of explicit placed expressions

This note gives an exact interpolation between the spectral cost and the
integrated logarithmic cut rank for nonzero expressions of shared indices.
The extra variable is **which cut information the branch-selection policy
may use**. The resulting hierarchy admits a local, nonnegative formula for
the gain of *each* refinement, including on shared DAGs with unequal node
scales. Two structural consequences are a partial-information equality
criterion and a common-scale polynomial form. This is research material,
not a new spectral point, a result on arbitrary tensors, or a numerical
certificate.

## Setup and prior work

Use a finite rooted acyclic expression with nonempty site sets $S_v$ placed
in the plane. Sites are labeled. Leaves are units or diagonal copy tensors
of positive integer dimension $d$ at a nonempty support $I\subseteq S_v$.
Other nodes are trivial extensions (lifts), sitewise grouped tensor products
(overlap allowed), positive integer powers, and counted direct sums. A counted
sum requires every child on the parent's full site set (an explicit lift
can be inserted), uses disjoint local blocks at **every** site, and repeats
child $j$ exactly $m_j\ge1$ times. Every child site set lies in its parent
site set. Multiplicity and powers are shorthand for actual finite copies.
No contraction or ordinary overlapping sum is allowed. Tensor rank and
block algebra are exact over any one common ground field; the variational
identities use real cut weights and do not depend on that field. In the
geometric interpretation below we take distinct sites at distinct points;
no grouping of coincident coordinates is needed.

Let $\Omega$ be the unordered nontrivial cuts of the root site set with
positive planar line-cut mass $\mu_c$. Use one unit normal per unoriented
direction, integrate cut thresholds (length), and integrate the normals
over $[0,\pi)$ with factor $1/2$. The cut-active indicator $e_v(c)$
is 1 if $c$ splits $S_v$, otherwise 0. Explicitly, restrict both sides
of the root cut to $S_v$, drop trivial restrictions, and sum the root
weights of all cuts with the same unordered restriction. This is the
pushforward of the planar cut measure on the subplacement. Then
$\sum_{c\in\Omega}\mu_c e_v(c)=a(S_v)$, where $a$ is hull
semiperimeter (segment length, zero at a point). Indeed, for each normal
the active thresholds give the projected width of the corresponding set,
and the half integral of that width is the semiperimeter. If $\Omega$
is empty, all values below are zero. More generally, the algebraic
statements hold for arbitrary finite nonnegative cut weights, but the
one-cell score need not represent any spectral system for those weights.

For $c\in\Omega$ let $x_v(c)=\log_2 r_v(c)$ where $r_v(c)$ is the
flattening rank across the induced cut. A nonzero tensor on a trivial
cut has rank 1, so $x_v(c)=0$ when $e_v(c)=0$. A diagonal contributes
$\log_2 d$ exactly on cuts splitting its support $I$. Lift, product,
and power respectively preserve, add, and scale $x$. At an active
counted sum, ranks add with weights $m_j$; this uses disjoint blocks on
both sides of the cut. Inactive counted sums have rank 1, not the sum of
the child ranks. These rank rules follow from the independent copy
labels, block-diagonal matrix rank, and rank of a Kronecker product.

Theorem 1.1 of the primary [Euclidean geometry preprint][egt] supplies a
compatible price system for any field and any real Hilbert space, with
unlogged spectral points on finite sets of positive diameter. Here use
that theorem on the whole plane, or another compatible system realizing
the given Euclidean wire lengths on an isometrically embedded whole plane;
Theorem 5.3 forces the same diagonal prices under that whole-flat
hypothesis. In either case the base-two logged spectral price $H_v$ of a
diagonal is $a(I)\log_2 d$; lifting preserves cost, products add and
powers scale; on a positive-scale full-block sum its cost is
$a(S_v)\log_2\sum_j m_j2^{H_j/a(S_v)}$. At zero scale the nonzero class
has value zero. No additive unlogged singleton valuation is used. The
[Arithmetic tensor geometry preprint][atg], §2, already describes the
cut integral and consecutive-wire obstruction to its sum law; the
[Euclidean paper][egt], §1.1, gives a related square example. The
half-width cut representation and uniqueness of finite cut-diversity
weights are known from [Bryant and Tupper][bt], Propositions 7, 9 and 10.
The finite log-sum/relative entropy identity below is elementary; for
the general entropy conventions see [Cover and Thomas, Chapter 2][ct].

Earlier adelica notes [#57][pr57] prove the basic upper bound and equality
test, [#52][pr52] treats entropy sensitivities, [#62][pr62] gives fixed
geometry policy and optimal reach, and [#64][pr64] obtains a local Jensen
gap and interpolation reach. The development here is the **full cut
information hierarchy**, exact refinement regret at the original optimal
policy, active-only compatibility across cuts, and the scoped normal
form. No novelty or priority claim is made for those deductions.

## 1. Conditional values, refining a cut observation

For a cell $A\subseteq\Omega$ define the local active mass
$a_{v,A}=\sum_{c\in A}\mu_c\,e_v(c)$. Compute a value $h_{v,A}$
bottom-up. A leaf gets its integrated log rank over $A$. Use the same
linear rules for lift/product/power. At an active-mass block sum use

$$
h_{v,A}=a_{v,A}\log_2\sum_j m_j2^{h_{j,A}/a_{v,A}}.                 \tag{1}
$$

If $a_{v,A}=0$, set $h_{v,A}=0$. This is consistent at every node:
no cut in $A$ then splits any descendant site set. Only the local node
mass goes in (1), *not* the mass of the cell at the root.

For a partition $\mathcal P$ of $\Omega$, with root $o$, write

$$
F(\mathcal P)=\sum_{A\in \mathcal P} h_{o,A}.
$$

The one-cell value is $H_o$ by the leaf widths and the spectral
recurrences. For $A=\{c\}$, induction gives
$h_{v,A}=\mu_c x_v(c)$, since the active temperature is $\mu_c$
and a nonsplit subtree gives zero. The singleton partition therefore
has value $C_o=\sum_c\mu_c x_o(c)$, the integrated logarithmic cut
rank (not the integrated rank).

A **policy** picks a vector $p_v$ of probabilities on *groups* at each
sum node, reusable at every occurrence of the node. Given it, the score
on cell $A$ is denoted $L_{v,A}(p)$. Keep the leaf and the linear
rules; replace (1) by

$$
L_{v,A}(p)=\sum_j p_{v,j} L_{j,A}(p)+a_{v,A}\,\eta_v(p_v),\qquad
\eta_v(p_v)=\sum_j p_{v,j}\log_2(m_j/p_{v,j}).
$$

A zero-probability term is zero. This uses per-copy entropy within a
group: a group with weight $m_j$ is equivalent to $m_j$ identical
choices, uniform within the group. For fixed policy $p$,
$L_{v,A}(p)=\sum_{c\in A}L_{v,\{c\}}(p)$. In particular, relation
(1) maximizes this cell score simultaneously at all nodes. At each
sum with $a_{v,A}>0$ choose the strictly positive Gibbs probabilities

$$
p^A_{v,j}=\frac{m_j\,2^{h_{j,A}/a_{v,A}}}{\sum_i m_i\,2^{h_{i,A}/a_{v,A}}}.
$$

At zero-mass sums choose any strictly positive vector to fix a
representative, e.g. $p_j^A=m_j/\sum_i m_i$; the choice does not affect
the value of any subcell. Thus $F(\mathcal P)$ is the best total score
with a policy allowed to depend on the observed cell but not the exact cut.
A finer observation can always reuse the coarse policy, so
$H_o\le F(\mathcal P)\le C_o$.

## 2. Exact refinement gain

For a fixed policy $p$ send reach $\rho_o(p)=1$ from the root to its
children along the DAG in reverse topological order: along product or
lift edges use weight 1 per child occurrence, along a power edge use its
exponent, and along a sum term use $p_{v,j}$. Add reach if paths share
a node (including two edges to the same child). The values $\rho_v(p)$
need not be probabilities; product and power create occurrences.
Multiplicity at a sum is **already** in its entropy and Gibbs policy,
and does not multiply the reach again.

If $\mathcal Q$ refines $\mathcal P$, then the exact gain is

$$
F(\mathcal Q)-F(\mathcal P)
 =\sum_{B\in\mathcal P}\sum_{\substack{A\in\mathcal Q\\A\subseteq B}}
                 \sum_{\substack{v\ {\rm sum}\\a_{v,A}>0}}
   \rho_v(p^B)\,a_{v,A}\,D_2\!\left(p^B_v\Vert p^A_v\right),        \tag{2}
$$
where $D_2(p\Vert q)=\sum_j p_j\log_2(p_j/q_j)$.
The *first* distribution is the coarse policy and the reach is evaluated
at that same policy.

**Proof.** At a positive-mass sum, subtract the expression
$\sum_j p_{v,j}h_{j,A}+a_{v,A}\eta_v(p_v)$
from (1). Substituting the Gibbs formula gives exactly
$a_{v,A}D_2(p_v\Vert p^A_v)$, with no asymptotic or error estimate.
Consequently $h_{v,A}-L_{v,A}(p)$ is that local nonnegative residual
plus $\sum_j p_{v,j}(h_{j,A}-L_{j,A}(p))$. If the mass vanishes
all terms are zero; define its local residual as zero. The recurrence
at a linear node is the corresponding weighted sum of child losses;
at leaves it is zero. Unroll the recurrence or collect reverse
adjoints in the DAG. This yields the summand of (2) with $p=p^B$.
Then use fixed-policy cell additivity
$\sum_{A\subseteq B} L_{o,A}(p^B)=L_{o,B}(p^B)=h_{o,B}$.
$\square$

In particular, for root cell $\Omega$ and final singleton cells let
$q_v(c)=p^{\{c\}}_v$ at active sums. Equivalently
$q_{v,j}(c)=m_j r_j(c)/\sum_i m_i r_i(c)$. Then

$$
C_o-H_o=\sum_{v\ {\rm sum}}\rho_v(p^\Omega)
      \sum_{\substack{c\in\Omega\\e_v(c)=1}}
      \mu_c D_2(p^\Omega_v\Vert q_v(c)).                            \tag{3}
$$

This is an exact decomposition at the **spectral** optimal policy, rather
than the mean interpolation reach in [#64][pr64]. The pointwise optimal
policies in (3) use the children's cut ranks, not their integrated costs.
Each contribution, even a single cut at one node, is a lower bound on the whole gap.

## 3. Exact cut compatibility and strict examples

A partition reaches $C_o$ if and only if for every cell $B$ and
every reachable sum $v$, all the $q_v(c)$ for *active* cuts in
$B$ coincide. Equivalently the vectors of child ranks must be
pairwise proportional there. This can be checked by integer cross
products; neither exact semiperimeter comparisons nor floating-point
log ranks are needed once the positive-mass cuts are known.

For necessity, take $\mathcal Q$ to be singleton cells in (2).
Every reachable node has strictly positive reach under $p^B$,
so exactness forces a common $p^B_v=q_v(c)$ at every active cut.
Conversely, if the cut policies coincide when active, use that
common policy at each sum; where no cut is active choose freely.
This policy attains each individual cut score simultaneously, so
the cell attains the cut integral. Zero-mass cuts impose no conditions.

An equivalent description: connect two positive-mass cuts when some
sum is active on both and has different cut policies there.
The exact cells are precisely the sets containing no such pair.
Thus compatibility with one another is a pairwise condition for each
cell, but pairwise compatibility is **not transitive** on all cuts:

- Put four sites at $0,1,3,4$ on a line. On the first three sites take
  the full-block sum of the two consecutive binary wires, each padded
  to those three sites. Lift the result to all four sites.
- The three gap cuts have masses $1,2,1$. On cuts 1 and 2, the sum is
  active and has policies $(2/3,1/3)$ and $(1/3,2/3)$. On cut 3
  it is inactive. Hence both $\{1,3\}|\{2\}$ and
  $\{1\}|\{2,3\}$ are exact, but the one cell is not.
  There is no coarsest exact partition in this example. Once every
  reachable sum is active on every positive cut, in contrast, equality
  of the full policy signature is an equivalence relation, and its
  classes give a unique coarsest exact partition.

There are also *strictly intermediate* values. Put four sites at
$0,1,3,6$ and full-block sum the binary wires on the first and last
gaps, padding both to all four sites. The gap masses are $1,2,3$,
and the three child rank pairs are $(2,1),(1,1),(1,2)$. By (1),
the one-cell score, the score when cuts 1 and 2 share a cell, and the
singleton score are respectively

$$
6\log_2(2^{1/6}+2^{1/2}),\qquad
3\log_2(2^{1/3}+1)+3\log_2 3,\qquad
4\log_2 3+2.
$$

Both inequalities are strict by the equality conditions of (2):
the singleton containing cut 3 has policy $(1/3,2/3)$, whereas
the one-cell coarse Gibbs odds are $2^{-1/3}$, not $1/2$.
The first two cut policies differ from each other as well.

A binary cut observation does **not** bound the gain by its binary
Shannon entropy times the root mass. The consecutive-wire example from
[ATG §2][atg] already proves this: use two unit gaps and dimension
$d$ on each wire, one in each full-block summand. The singleton score
is $2\log_2(d+1)$, the one-cell score is $2+\log_2 d$, and their
nonnegative difference tends to infinity with $d$. The observed cut
has one bit of Shannon entropy and root mass 2 in every example.
This does not contradict a mutual-information inequality: (3) uses a
coarse-to-fine **reverse KL** with a spectrally optimal coarse policy,
not forward KL to the arithmetic average policy.

## 4. Common-scale polynomial form and global KL

Assume $a=a(S_o)>0$ and **every reachable block-sum node** has scale
$a$. Primitive diagonals, products and lifts need not share this
scale. Since a cut active at a descendant is active at the root
and all masses are nonnegative, every sum is active on every
positive-mass root cut. Equal hulls suffice for the scale assumption;
for a general finite weighted cut model the stated mass condition
is enough.

Give primitive diagonal leaves symbols $z_i$. Interpreting product and
power as multiplication and exponentiation, lift as identity, counted
sum as addition with multiplicity, and unit as 1, gives a polynomial
$P(z)=\sum_\gamma b_\gamma z^\gamma$ with positive integer coefficients
on its (finite) support. Shared subexpressions may be kept factored
rather than expanded. This is a scalar normal form, not a claim that
rank data classify placed tensors. In planar geometry actually equal
hulls allow distributing trivial extensions past full sums without
changing the *score* (see [#57][pr57]); this still need not give
isomorphic tensors or the same declared local dimensions.

Write $R_i(c)$ for the primitive ranks on cut $c$ and
$G_i=2^{\mathbb E_c\log_2 R_i(c)}$, where
$\mathbb P(c)=\mu_c/a$. With $R(c)=(R_i(c))_i$, induction gives

$$
2^{H_o/a}=P(G),\qquad r_o(c)=P(R(c)).
$$

The common scale is what permits one exponential normalization
through all sum nodes. Put $p_\gamma=b_\gamma G^\gamma/P(G)$ and
$q_{c,\gamma}=b_\gamma R(c)^\gamma/P(R(c))$. Then

$$
(C_o-H_o)/a = \mathbb E_c\,D_2(p\Vert q_c).                        \tag{4}
$$

To prove it, expand the logarithm in $D_2$; averaging cancels
the terms $\log_2 G^\gamma-\log_2 R(c)^\gamma$ for each monomial.
The remaining term is the stated difference. Thus in this regime
exactness is equivalent to the vectors of monomial rank contributions
being proportional across all positive cuts. One may use the global
monomial formula (4) or the compressed local formula (3); expanding a
large polynomial can be much more expensive.

The scale assumption cannot simply be dropped. A full-block sum of
two units at sites $0,1$, then lifted to $0,1,3$, has spectral
value $1$, not $3\log_2 2=3$. On the second gap it has rank $1$,
not the common-scale polynomial value $2$. The general hierarchy
handles this by a zero local active mass there.

## 5. Why fixed cut reweighting cannot remove the gap

Suppose a fixed signed linear combination of all nontrivial unordered
cut log ranks, with coefficients $w_{A|S\setminus A}$, agrees with
spectral cost on **every binary copy tensor** on a nonempty subset of
a fixed root site set $S$ of size at least 2. Those inputs force the
coefficients to equal the canonical cut masses. This is an application
of [Bryant–Tupper Proposition 10][bt]; the following elementary inverse
also handles zeros and signed coefficients.

Indeed, those copy tensors give the values
$s(I)=\sum_c w_c\,\mathbf1_{\{c\text{ splits }I\}}$; let $W=s(S)$.
For every proper $B\subsetneq S$, define $g(B)=W-s(S\setminus B)$.
A nonsplitting cut has exactly one side contained in $B$, so
$g(B)=\sum_{\varnothing\ne A\subseteq B}w_{A|S\setminus A}$.
Including $g(\varnothing)=0$, finite inclusion-exclusion gives

$$
w_{B|S\setminus B}
  =\sum_{A\subseteq B}(-1)^{|B|-|A|}g(A)
\qquad(\varnothing\ne B\subsetneq S).
$$

The geometric masses have those same $s(I)=a(I)$, so no alternative
coefficients remain, including coefficients on cuts not realized
with positive geometric mass. The strict example in §3 therefore
rules out any fixed linear reweighting that evaluates *all* such
expressions on that placement while retaining every primitive cost.
Matching pairwise wires alone is not the stated hypothesis. This
obstruction says nothing against nonlinear evaluation from the
expression, or against an expression-dependent choice of weights.

## Reproduce and scope

Run `python3 experiments/structured-spectral-theory/verify.py`. The
standalone exact-integer and high-precision checks do not import the
production evaluator. They cover collinear examples, inactive cuts,
a factored shared DAG, coarse/fine policy loss, the common-scale
polynomial identity, and recovery of signed and sparse cut weights.
The rank and score identities above are proved for the explicit
grammar; the computations are cross-checks, not formal proofs,
interval certificates, or production performance claims. The algebraic
reach and ranks are exact, but the checks use 90-digit Decimal for
transcendental functions and a tolerance, not directed rounding. Exact
positive cut support is required for the equality test: a tiny positive
mass must not be rounded to zero. This note does not presume binary64
can distinguish such cuts or certify identities near equality.

[egt]: https://github.com/openai/math/blob/25d68c071b4859f800ddbe07a3d51f37830104d2/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/paper.pdf
[atg]: https://github.com/openai/math/blob/25d68c071b4859f800ddbe07a3d51f37830104d2/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf
[bt]: https://arxiv.org/abs/1312.5408
[ct]: https://doi.org/10.1002/047174882X.ch2
[pr57]: https://github.com/uberfap/adelica/pull/57
[pr52]: https://github.com/uberfap/adelica/pull/52
[pr62]: https://github.com/uberfap/adelica/pull/62
[pr64]: https://github.com/uberfap/adelica/pull/64
