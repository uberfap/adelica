# The spectral foundations of placed expressions

Audit for #46 and milestone #19. The reference experiment is [PR #41][pr41]
at `0b6029a6e13a54b5ece6c4156300fa7cc251e4c9`. This is a mathematical
audit of that expression language, not an endorsement of unrestricted
spectral evaluation or a floating-point certification. The release base
for this note is v0.2.0-alpha.3.

## 1. What the primary sources supply

Let a *placement* be a nonempty finite set $S$ of points of a Euclidean
plane. For now the points are distinct. A placed tensor is complex and
has one grouped local factor at each point. A restriction is a separate
linear map at each point. For $I\subseteq S$, write $L_I^S$ for the
extension that inserts one-dimensional unit factors at all points of
$S\setminus I$.

Write $a(S)$ for normalized mean width, which in the plane is the hull
semiperimeter (segment length for a segment, zero for a point).
Write $D_S(d)$ for the diagonal sharing a single $d$-valued label
at every point of $S$. A diagonal declared on $I$ and inserted into
$S$ is (L_I^S D_I$d$), not $D_S(d)$.

The external inputs to the audit are:

- [Euclidean geometry in the asymptotic spectrum of tensors][eg] (EG),
  Theorem 1.1 and §§2.1–2.2: a compatible price system on a whole plane
  exists; on $S$ of positive diameter the price is
  $H_S=a(S)\log_2\phi_S$ for an ordinary spectral point on the fixed
  grouped placement. The point preserves the zero and unit, is
  restriction-monotone, multiplies on grouped tensor products, and
  adds on full local block sums on that same placement. Trivial
  extensions preserve the **logged price** $H$.
- EG §5.2, Theorem 5.3: for every isometric spectral embedding of the
  whole Euclidean flat, $H_S(D_S(d))=a(S)\log_2 d$. The theorem assumes
  the flat, not just a collection of wire-price measurements on one
  finite set. It is not necessary to assume that the chosen system on
  arbitrary tensors is homogeneous under dilation.
- [Arithmetic tensor geometry][atg] (ATG), Theorem 1.1 and §§3.1–3.2:
  this is the ordinary complex spectral normalization appropriate to
  the planar setting. Its supremum ranges over whole-plane compatible
  systems. ATG §16, Eq. (16.1), explicitly records agreement for
  products of shared labels with overlaps and repeated supports.

The result below uses these statements as theorems; it does not reprove
existence. We keep the ordinary complex scope of ATG. For the later cut
comparison we also use the planar projection expression for $a$,
given in ATG §2 and EG §5.2.

**Change of scale is essential.** For $I\subseteq S$ and positive
$a(I),a(S)$, compatibility gives
$$
  \phi_S(L_I^S T)=\phi_I(T)^{a(I)/a(S)} .
$$
This follows by equating the two logged prices. It is not the assertion
that inserting trivial factors preserves the unlogged spectral value.
In particular, one cannot add unlogged child values taken at different
scales. EG §2.2, “Normalization on subsets,” justifies a spectral point
on a subset after normalization: its binomial-power argument is needed
because a block sum on the subset and a block sum on the larger set
separate blocks at different points. Our use of compatibility assumes
the cited whole-plane theorem, not an additive unlogged lift.

If $a(I)=0$, $I$ is one physical point. A nonzero local vector has
price zero, and its lift to a positive-scale placement has unlogged
value one. This statement does **not** make the constant-one function
on nonzero vectors into an additive spectral point. At zero scale the
price of every nonzero tensor is zero; the zero tensor has price
$-\infty$, not zero. The expression class below excludes zero by
construction, so no $0\log_2 0$ convention is needed.

## 2. Exact evaluation of the explicit class

Consider finite expressions whose nodes carry their full declared
placement:

1. a unit, or a shared diagonal with positive integer cardinality;
2. a trivial lift from a nonempty subplacement;
3. a sitewise product of children after lifting them to a common
   placement, including the empty product;
4. a positive tensor power at its child's placement;
5. a nonempty full-block sum of children at exactly the node's
   placement, optionally specifying a positive integer number of copies
   of each child.

Here “full-block” means that each site gets a separate local block for
each copy of each summand, even when its local factors in the summands
are one-dimensional. Copies in a product or sum are actual copies,
not aliases, identified index labels, or scalar coefficients.
Overlapping placements in a product are allowed: at a common point,
form the ordinary local tensor product of its child factors.

**Proposition 1 (agreement and recursion).** Every whole-plane system
above gives the same price on every such expression. On a node at
positive scale $a$, the common price is the following:

| Construction | Price in exact real arithmetic |
| --- | --- |
| unit | $0$ |
| diagonal of cardinality $d$ at the declared placement | $a\log_2 d$ |
| trivial lift | the child's price |
| grouped product | the sum of child prices |
| $n$-fold power, $n\ge1$ | $n$ times the child price |
| full-block sum of child prices $h_j$, $m_j\ge1$ copies | $a\log_2\sum_j m_j2^{h_j/a}$ |

At zero scale every node is nonzero and has price zero. The
whole-plane supremum agrees with this common value on the class.

**Proof.** Fix one system. The unit and diagonal use the normalization
in §1. In a product, extend every child to the node's placement; this
preserves the logged child price. Local tensor multiplication at each
site produces the stated grouping, without a disjointness assumption.
Multiplicativity of the spectral point then sums those logged prices
and proves the power rule. In a full-block sum, additivity of the
spectral point applies to actual summands at that placement, and
repeating a child $m_j$ times adds its spectral value $m_j$ times
before taking the logarithm. All operations here preserve nonzeroness,
including a full direct sum of positive length. At a single physical
point every such nonzero tensor is a nonzero vector. These facts give
induction on a finite expression, or on a topologically sorted DAG
where node reuse means repeated occurrence. The computed values are
independent of the choice of system, and the set of systems is
nonempty by EG. ∎

In particular the common value on this class is homogeneous under a
common positive dilation of the geometry: every $a$ scales by that
factor, and each operation in the table scales its output when both
lengths and child prices are so scaled. It also depends only on the
labeled geometry up to rigid motion. This does not assume or prove
that each individual system has those properties on arbitrary tensors.

**Co-located abstract IDs.** Distinct abstract sites may share a
physical coordinate mathematically. To apply the preceding proof,
group their local factors at each coordinate as required by EG
§2.2 and ATG §3.2. Products commute with this grouping by reordering
local factors. In a full-block sum, the product of the abstract
local direct-sum spaces at a single coordinate has slots indexed by
tuples of summand labels. The tensor has no component in a slot
whose labels disagree. Projection to the slots with equal labels
gives the full direct sum of the grouped summands, and local
inclusion reverses this on the tensor. Thus grouping and summing
commute **up to mutual restriction**, not as equality of ambient
dimensions. For example, with two abstract sites at the same point
and two summands having one-dimensional factors at both sites, the
grouped full ambient dimension is $(1+1)(1+1)=4$, while its
synchronized occupied blocks have dimension $1\cdot1+1\cdot1=2$.
In general these are the product of the local sums of dimensions
versus the sum of the synchronized products. This particular
projection removes only zero coefficients, but the count of **all**
ambient entries changes. Format-dependent statistics (including
$D_Y$ in ATG's two-error theorem) must not silently use the reduced
format for a tensor declared in the full one.

Trivial extension at an already occupied coordinate inserts a
one-dimensional factor at that point. A placement whose
coordinates all coincide has zero price for every nonzero node,
regardless of the number of abstract IDs.

This grouping argument gives a mathematical extension of the audit.
It does not imply that the experiment must accept coincident inputs.
Rejecting them as an explicit scope restriction is sound. Silently
discarding abstract local factors to deduplicate coordinates is not
the same as grouping.

## 3. Valid rewrites; when padding may commute

At a fixed placement, block sums and grouped tensor products have
the usual associative, commutative and distributive rewrites up to
local changes of coordinates. In particular a sum of $m$ identical
full blocks of $T$ is equivalent to $D_S(m)\otimes T$: at every
site identify its $m$ local copies of the factor with a label space
tensored with that factor. Its price increases by $a(S)\log_2 m$,
not by a coefficient-dependent price of $mT$. Repeating in a
product is instead a power. A trivial lift commutes with products
and powers, because all previously unused local factors are units;
nested lifts compose. Consecutive block sums may flatten at the
**same** placement. These rewrites do not claim a unique normal form
for all tensor restrictions.

For equal-price children sought at one fixed placement, the
unlogged arithmetic can equivalently use multiplication, addition
and positive integer powers. With mixed placements, insert the
power $a(I)/a(S)$ at each positive-scale lift before using it
as an unlogged operand. This is a scalar expression representation,
not an algorithm for finding tensor isomorphisms or evaluating a
general spectral point.

**Proposition 2 (exact padding criterion).** Let $I\subseteq S$
have $b=a(I)\le a=a(S)$. For $N=\sum_j m_j\ge1$ nonzero summand
copies on $I$, with finite child prices $h_j$, padding each child
first and summing on $S$ costs $F(a)$; summing first on $I$ and
then padding costs $F(b)$, where
$$
 F(t)=t\log_2\sum_j m_j2^{h_j/t}\quad(t>0),\qquad
 F(0)=\max_j h_j .
$$
Here $b=0$ forces all $h_j=0$, so the second endpoint formula
matches the degenerate tensor interpretation. Then
$$
 0\le F(a)-F(b)\le(a-b)\log_2 N .
$$
If $a>b$ and $N\ge2$, the difference is strictly positive.
For $a>b$ the upper bound is attained exactly when all child
prices are equal (including the vacuous one-child case).
In particular, commuting padding with a nontrivial full-block sum
preserves the price exactly when the two placements have the same hull.

**Proof.** For $t>0$ put $Z=\sum_j m_j2^{h_j/t}$ and assign each
of the $m_j$ individual copies in group $j$ probability
$p_{j,k}=2^{h_j/t}/Z$. Differentiating gives
$$
 F'(t)=\log_2 Z-\sum_{j,k}p_{j,k}h_j/t
      =-\sum_{j,k}p_{j,k}\log_2 p_{j,k}.
$$
This entropy is in $[0,\log_2 N]$, is positive for $N\ge2$, and
equals its upper bound exactly for the uniform distribution.
Factoring the largest $h_j$ out of $F(t)$ shows it is between
that maximum and that maximum plus $t\log_2 N$. This proves
continuity at zero; integrate the derivative, starting above zero
and taking a limit if necessary.

Finally $a$ is monotone under hull inclusion by integrating widths.
For compact convex hulls $K\subseteq K'$, their support functions
satisfy $s_K(u)\le s_{K'}(u)$ at every direction. If inclusion is
strict, separate any point in $K'\setminus K$ from $K$, which
makes that inequality strict in some direction and, by continuity,
on an open arc. Its contribution to the width integral is positive.
Thus equality of $a$ under inclusion means equality of hulls,
including degenerate hulls. ∎

The same argument gives a useful scalar stability bound. With fixed
multiplicities, changing the $h_j$ by at most $\varepsilon$ changes
$F(t)$ by at most $\varepsilon$ (monotonicity and translation
equivariance). Changing $t$ by at most $\eta$ changes it by at
most $\eta\log_2 N$. This bounds perturbations of the exact scalar
operation, not all floating-point errors of an implementation.

**Price equality is weaker than tensor equivalence.** Take a fresh
distinct physical point $x\in S\setminus I$ and $N\ge2$ nonzero
copies. The pad-after-sum tensor is a restriction of the sum-after-pad
tensor: at each new point map each block's inserted vector to the
same unit. The reverse is impossible. Flatten across $x$ versus
the other points. The rank is one in the pad-after-sum tensor but
$N$ in the sum-after-pad tensor, since the nonzero complementary
block vectors lie in distinct local block sectors and are linearly
independent. Rank cannot increase under local restrictions. This
obstruction persists if $x$ is inside the old hull and the prices
agree. It does not apply to a new abstract ID grouped at an existing
physical point.

For example, on the line put $I=\{0,1\}$, $S=\{0,1,3\}$, and
choose two units at $I$. The respective prices are 1 and 3;
the same two operations with a point inserted at $1/2$ both
cost 1 but still give tensors with different cut ranks. Replacing
full blocks by entrywise addition can lower the price even without
padding: adding two equal simple tensors in the same complex
format gives a nonzero simple tensor, while their full-block sum at
two sites a unit distance apart costs 1. Cancellation in an
ordinary sum can even produce zero.

## 4. A cut-integral upper bound and exact equality criterion

For a nonzero tensor on $S$, write $r_T(C)$ for the ordinary
flattening rank across a cut $C$, with rank 1 for a trivial cut.
We use only these ranks on the explicit class. For each
$\theta\in[0,\pi)$ put $u_\theta=(\cos\theta,\sin\theta)$.
Find cuts by comparing $u_\theta\cdot x$ to a real threshold $t$.
Define $\mu_S$ on cuts by passing $\frac12\,d\theta\,dt$ over
thresholds strictly between the extreme projections to their
induced cuts; assignments at the finitely many thresholds on sites
have zero measure. Thus $\mu_S$ counts only nontrivial cuts on
$S$. Cuts are unordered bipartitions: complements have equal ranks.
The total mass is
$$
 \mu_S(\mathrm{all})=
 \frac12\int_0^\pi \operatorname{width}_{u_\theta}(S)\,d\theta=a(S).
$$
For a hull polygon, twice its projected width is the sum of the
absolute projected edge lengths, and the integral of each such
edge length over a half-turn is twice its length. This proves the
mass formula (also directly for segments and points). This angular
form is the planar version of the Gaussian threshold integral of
ATG §2.

Define
$$
 \mathcal C_S(T)=\int\log_2 r_T(C)\,d\mu_S(C).
$$
The integrand takes only finitely many values. A nontrivial cut
has positive mass exactly when the convex hulls of its two parts
are disjoint: strict separation gives an open set of directions
and an open interval of thresholds, while outside threshold ties
every realized cut is strictly separated. This criterion applies
after grouping coincident sites, if any. No cut weights need be
estimated to state the exact equality test below.

**Proposition 3 (cut upper bound and equality).** On every nonzero
expression of §2,
$$
  H_S(T)\le\mathcal C_S(T).
$$
Units and diagonals always give equality. A lift preserves the gap;
a product adds child gaps; a positive power multiplies the gap by
its exponent. At a positive-scale full-block sum there is equality
if and only if

1. every child has equality, and
2. the exact rank vectors $(r_{T_j}(C))_j$ are proportional across
   all cuts $C$ of positive $\mu_S$-mass.

At zero scale both values are zero for every nonzero expression.

**Proof.** A unit has rank 1 on every cut. A diagonal has rank
$d$ exactly on cuts splitting its occupied sites and rank 1
otherwise; this follows by arranging the $d$ disjoint matching
labels as independent rows and columns. Its integral is
$a(S)\log_2 d$ on its own placement. Inserting a unit at a site
does not change a cut's rank after deleting new sites. When the old
sites are all on one side, both flattened ranks are 1. Thus the
integral of a lift is unchanged (integrate over all $t$ with
trivial cuts contributing zero). On any cut a product's flattening
is a Kronecker product up to permutations, so ranks multiply.
This follows also by reducing each matrix to its rank normal form.
Taking logs and integrating proves the product and power assertions.

A full-block sum across a **nontrivial** cut is block diagonal
after row and column permutations, hence its rank is
$\sum_j m_j r_{T_j}(C)$; a trivial cut instead still has rank 1.
For $a>0$ make $\mu_S/a$ a probability measure and put
$u_j(C)=\log_2 r_{T_j}(C)$. Write
$f(u)=\log_2\sum_j m_j2^{u_j}$. Then
$$
  \mathcal C_S(\oplus T_j)=a\,\mathbb E f(u)
      \ \ge\ a f(\mathbb E u)
      \ =\ a f((\mathcal C_S(T_j)/a)_j)
      \ \ge\ a f((H_S(T_j)/a)_j)
      \ =\ H_S(\oplus T_j).
$$
The first inequality is Jensen's; the second uses induction and
strict monotonicity of $f$ in every input (all $m_j>0$).
For a direction $v$, the second derivative of $f(u+tv)$ at
zero is $\ln 2$ times the variance of the components of $v$
under the strictly positive probabilities
$m_j2^{u_j}/\sum_i m_i2^{u_i}$. It vanishes exactly when $v$
is constant across $j$. Hence $f$ is strictly convex modulo
addition of a multiple of the all-ones vector (such addition
shifts $f$ by that common amount). On the finite support of the
cut measure, equality in Jensen holds exactly when every difference
$u_j-u_1$ is constant across the positive-mass cuts. Exponentiating
gives the stated proportionality. Equality in the second inequality
requires every child gap to vanish. ∎

This supplies a recursive **exact test in principle**, not a
complexity promise: once positive-mass cuts are known, the ratio
condition can be checked without floating logarithms by cross
multiplying the exact ranks relative to one reference cut and child.
Identical cut ranks are sufficient, not necessary. For example,
$T$ and $T\otimes D_S(2)$ are proportional on all nontrivial
cuts, even when $T$'s cut ranks vary; if $T$ has equality then
their full-block sum has equality. If there are only two distinct
points, there is only one nontrivial cut up to complement and
every expression passes the test. This agrees with the direct
matrix calculation: local invertible maps reduce a nonzero matrix
of rank $r$ to a diagonal of size $r$, so its price is the
site separation times $\log_2 r$.

**Strict example.** Put three sites at 0, 1 and 3 on a line.
The two binary wires on the consecutive pairs have prices 1
and 2. On their two proper threshold intervals the cut rank
profiles are $(2,1)$ and $(1,2)$; the intervals have total
geometric masses 1 and 2, respectively. Their full-block sum
therefore has integral $3\log_2 3$, but by Proposition 1 its
price is $3\log_2(2^{1/3}+2^{2/3})$, strictly smaller.
ATG §2 (“Why the integral does not suffice for a trace”) already
gives the related equal-spacing example; what is derived here
is the Jensen upper bound and exact equality criterion for
this restricted expression language. This makes no claim about
whether any such result is new in the literature. ATG Appendix A
treats a different larger class for which a cut formula is exact;
that result is not used or extended here.

## 5. Experiment audit and implementation limits

The recurrences in [PR #41][pr41] at the stated commit agree with
Proposition 1: the lift copies the logged scalar, product groups
over subsets, power uses the same placement, and block sum requires
exactly matching site sets. Rejecting empty placements, zero-cardinality
diagonals, empty block sums, and coincident coordinates is consistent
with its stated nonzero distinct-site contract. Disregarding unused
nodes for numeric evaluation after validating their structure does
not change the mathematical value of the final node.

For a subsequent API, the consequences are:

- Store or validate the **declared** placement of a sum, including
  sites trivial in each summand. The set of active supports or just
  its hull is not a substitute for its local blocks. Different
  placements with the same hull can agree in price but have different
  ranks or dimensions. Compare exact placement IDs/sets for operations;
  compare exact hulls, not rounded scales, when justifying the scalar
  padding rewrite.
- Positive integer multiplicity means block copies at that placement;
  a positive power means copies in a product. A common new coordinate
  branch or identical repeated node does not equate independent labels.
  Do not infer ordinary addition, contraction, or block overlap from
  a numeric equality.
- For a positive scale use max-shifted log-sum-exp, not absolute
  unlogged values. Integer counts may themselves need logarithmic
  handling; keep exact integer structure separate from estimated
  logs. At zero scale return zero for the admitted nonzero class
  without division. Supporting the zero tensor later would require
  an explicit semantic state that preserves $H(0)=-\infty$, not
  conflation with either zero price or an arithmetic error.
- The exact cut upper bound and equality test are mathematical
  statements, not inequalities between two rounded outputs.
  Do not use near-equality of binary64 logarithms, estimated widths,
  or a cut sample as an equality or certification test.
- The proof says nothing about identifying a general spectral point,
  arbitrary dense tensor evaluation, undoing restrictions from a
  scalar value, or inferring the hypotheses of ATG's two-error theorem.
  The two-site dense oracle in the experiment is a useful check of the
  rank-normal-form special case, not evidence for arbitrary placements.

The propositions above are proved for the explicit class; the
interpretation of IEEE binary64 errors, production integration,
and extending the class beyond these operations are not covered by
those proofs. No unresolved mathematical assertion is needed for the
stated nonzero expression evaluator.

[pr41]: https://github.com/uberfap/adelica/tree/0b6029a6e13a54b5ece6c4156300fa7cc251e4c9/experiments/placement-circuits
[eg]: https://github.com/openai/math/blob/25d68c071b4859f800ddbe07a3d51f37830104d2/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/paper.pdf
[atg]: https://github.com/openai/math/blob/25d68c071b4859f800ddbe07a3d51f37830104d2/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf
