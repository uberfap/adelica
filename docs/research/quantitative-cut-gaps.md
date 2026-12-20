# Quantitative cut gaps for placed spectral expressions

Isolated 0.3.0 research for #61. No changes to the production API or
release scope.

## Setup and relationship to prior work

Use the nonzero structured class and planar spectral price established
in the [foundations audit][foundations]: units, independent shared
diagonals, trivial extensions, grouped products and positive integer
powers, and nonempty fully blocked direct sums with positive integer
multiplicities. At a full-block sum every summand has the same declared
placement, including sites where its factors are trivial. We work with
distinct physical sites, or with coincident legs already grouped there.
No claim concerns arbitrary tensor evaluation or rank solving.

Fix a nonempty finite planar placement $S$. Write $a(S)$ for the
semiperimeter of its convex hull (its length for a segment and zero for
a point). The positive measure $\mu_S$ on unordered nontrivial cuts
is the pushforward of $\frac12\,d\theta\,dt$ on the angular sweep:
$\theta\in[0,\pi)$, with the threshold $t$ strictly between the
extreme projections. Its total mass is $a(S)$. Let

$$
  C_S(T)=\int\log_2 r_T(c)\,d\mu_S(c),\qquad G_S(T)=C_S(T)-H_S(T),
$$

where $r_T(c)$ is the flattening rank and $H$ is the common ordinary
planar spectral price on the explicit class. For nonzero tensors take
the trivial-cut rank to be 1. At zero scale the cut measure is zero
and every admitted tensor has price zero, so its gap is zero.

[Euclidean geometry in the asymptotic spectrum of tensors][EG],
Theorems 1.1 and 5.3 and §2.2, supplies the normalized compatible
spectral systems; [Arithmetic tensor geometry][ATG] (ATG),
Theorem 1.1 and §§2–3, gives the planar setting and explains why the
integrated log rank does not obey the required sum rule. ATG §2
already exhibits the equal-length consecutive-wire example;
its Appendix A proves an exact cut formula for a class broader
than copy products, not a superset of the circuits here. The underlying mean-width cut representation
is also in [Bryant and Tupper][BT], Propositions 7 and 9.
The log-partition/Bregman correspondence is standard
([Banerjee–Merugu–Dhillon–Ghosh][BMDG], §4.3); we derive the
specialized base-two identity explicitly. [PR #52][entropy] varies
block-sum scale and placement. Here the local variance is instead
over cut profiles at one fixed placement. The results below are
deductions for this scope, not claims of priority.

## 1. Exact mass of one planar cut

For a nontrivial cut $A\mid B$ of $S$, write $P=\operatorname{conv}A$,
$Q=\operatorname{conv}B$, and put $D=P+(-Q)$, the Minkowski difference
body. Write $a(K)$ also for the semiperimeter of a convex polygon $K$,
including degeneracies. Then

$$
  \boxed{\quad\mu_S(A\mid B)
       =a(\operatorname{conv}(D\cup\{0\}))-a(D).\quad} \tag{1}
$$

**Proof.** Write $h_D(u)=\max_{x\in D}u\cdot x$. In direction $u$,
the interval of thresholds placing all of $A$ below all of $B$ has
length $[-h_D(u)]_+$, because
$h_D(u)=\max_{x\in P}u\cdot x-\min_{y\in Q}u\cdot y$.
The reverse orientation has length $[-h_D(-u)]_+$. Integrating
their sum over the half-turn gives
$\frac12\int_0^{2\pi}[-h_D(u_\theta)]_+\,d\theta$. The support
function of $\operatorname{conv}(D\cup\{0\})$ is
$\max(h_D,0)$. Integrating support functions with this prefactor
gives the semiperimeter, by the projection width formula.
This proves (1). ∎

In particular the mass is positive exactly when $0\notin D$, or
equivalently the two hulls are disjoint. With intersecting hulls
the increment is zero; for disjoint hulls strict separation
exposes a positive gap on an open arc of directions. Touching
hulls thus have zero mass. A floating subtraction of two rounded
semiperimeters is **not** a certificate of a small positive mass
or of its vanishing.

**Exact example.** For the corners of a $3\times4$ rectangle, the
vertical split has difference hull a segment of length 8; adjoining
the origin produces an $8,5,5$ triangle. Formula (1) gives mass
$9-8=1$. The horizontal split has mass $8-6=2$ by the analogous
$6,5,5$ triangle calculation. Each corner-versus-rest split has
mass $7-6=1$; the opposite-diagonal split has mass zero.
These seven masses sum to 7, the rectangle's semiperimeter.

## 2. A local entropy-divergence identity

Let $S$ have $a=a(S)>0$. For children $T_j$ of a full-block sum
with positive integer multiplicities $m_j$, use the probability
law $\nu=\mu_S/a$ on its positive-mass cuts. Define

$$
  x_j(c)=\log_2 r_{T_j}(c),\qquad
  \bar x=\mathbb E_\nu x,\qquad
  f(z)=\log_2\sum_j m_j2^{z_j},\qquad
  p_j(z)=\frac{m_j2^{z_j}}{\sum_k m_k2^{z_k}} .
$$

Write $D_2(q\|p)=\sum_jq_j\log_2(q_j/p_j)$ for the divergence in
bits, with zero terms omitted. All $p_j(z)$ here are positive.
The **local gap** at this sum is

$$
 \boxed{\quad J=a\{\mathbb E_\nu f(x)-f(\bar x)\}
       =a\,\mathbb E_\nu D_2(p(\bar x)\,\|\,p(x(c))).\quad} \tag{2}
$$

It is the gap added at this node **before** accounting for any
pre-existing gaps in its children. The divergence orientation is
essential. More precisely, for every probability vector $q$,

$$
 \mathbb E_\nu D_2(q\|p(x(c)))
   =D_2(q\|p(\bar x))+J/a. \tag{3}
$$

Thus $J/a$ is the minimum expected reverse divergence, uniquely
attained at $p(\bar x)$, the normalization of the componentwise
geometric means of the $p(x(c))$. This is not the divergence to
the arithmetic mixture.

**Proof.** The log of $p_j(z)$ is $\log_2 m_j+z_j-f(z)$.
Taking expectations in the divergence formula gives (3); setting
$q=p(\bar x)$ gives (2). Equivalently the one-cut Bregman
remainder is

$$
 f(x)-f(y)-p(y)\cdot(x-y)=D_2(p(y)\|p(x)).
$$

Nonnegativity and the equality condition of $D_2$ follow from
strict concavity of the log applied on the support of $q$
(with equality only at $q=p$). Consequently $J=0$ precisely
when $p(x(c))$ is constant over positive-mass cuts, or when
all relative profiles $r_{T_i}(c)/r_{T_j}(c)$ are constant
there. This recovers the local component of the earlier
proportionality test. ∎

## 3. Quantitative witnesses and sharp cases

For $i\ne j$, bound the log odds over positive-mass cuts by

$$
 L_{ji}=\min_c\{\log_2(m_j/m_i)+x_j(c)-x_i(c)\},\qquad
 U_{ji}=\max_c\{\log_2(m_j/m_i)+x_j(c)-x_i(c)\}.
$$

With
$\underline p_i=(1+\sum_{j\ne i}2^{U_{ji}})^{-1}$ and
$\overline p_i=(1+\sum_{j\ne i}2^{L_{ji}})^{-1}$, the entire
convex hull of the cut vectors satisfies
$\underline p_i\le p_i(z)\le\overline p_i$. Put
$V_{ij}=\operatorname{Var}_\nu(x_i-x_j)$.
The gap satisfies

$$
 \frac{a\ln 2}{2}\sum_{i<j}\underline p_i\underline p_j V_{ij}
 \ \le J\ \le
 \frac{a\ln 2}{2}\sum_{i<j}
    \min(\overline p_i\overline p_j,1/4)\,V_{ij}. \tag{4}
$$

Another upper bound, sometimes smaller, is

$$
 J\le\frac{a\ln 2}{8}\,
        \mathbb E_\nu\!\left[\operatorname{osc}_j(x_j-\bar x_j)^2\right],
 \qquad \operatorname{osc}(v)=\max_jv_j-\min_jv_j. \tag{5}
$$

**Proof.** Differentiating $f$ twice gives
$f''_z[v,v]=\ln 2\sum_{i<j}p_i(z)p_j(z)(v_i-v_j)^2
=\ln 2\operatorname{Var}_{p(z)}v$.
Apply the integral Taylor remainder along
$\bar x+t(x-\bar x)$, average over cuts, and use
$\int_0^1(1-t)\,dt=1/2$. The first-order term averages to zero.
Use the probability bounds above, and $p_ip_j\le1/4$, for (4).
For (5) use the midpoint of the range as a trial center in the
variance, giving $\operatorname{Var}v\le\operatorname{osc}(v)^2/4$.
∎

For example two cuts $c,c'$ and children $i,j$ witnessing different
rank ratios give the explicit positive lower bound

$$
 J\ge
 \frac{a\ln 2}{2}\underline p_i\underline p_j\,\nu(c)\nu(c')
 \left[\log_2\frac{r_{T_i}(c)r_{T_j}(c')}
                    {r_{T_j}(c)r_{T_i}(c')}\right]^2. \tag{6}
$$

Indeed $V_{ij}$ is the sum over unordered cut pairs of their
probability products times the squared contrast difference.
The witness contrast is different from zero exactly when two
integer cross products differ; floating logarithms are unnecessary
for that decision. Formulae (1) and (6) separate geometric cut
mass, exact rank-ratio mismatch, and spectral weighting.

**Two children.** Let
$\eta(c)=\log_2(m_1/m_2)+x_1(c)-x_2(c)$ and
$g(t)=\log_2(1+2^t)$. Then $J/a=\mathbb Eg(\eta)-g(\mathbb E\eta)$.
For $\eta\in[L,U]$, it is bracketed by
$\frac12\operatorname{Var}(\eta)$ times the minimum and maximum
of $g''$ on that interval, because $g''(t)=\ln 2\,2^t/(1+2^t)^2$.
The minimum is at the endpoint farther from zero; the maximum
is at the point nearest zero. In particular
$J/a\le(\ln 2/8)\operatorname{Var}(\eta)$.

**Sharpness inside the supported class.** On three equally spaced
collinear sites take products of two consecutive wires whose cut
rank vectors are $(d+1,d)$ and $(d,d+1)$, one copy apiece. The
absolute contrast on both cuts is
$\epsilon=\log_2((d+1)/d)$, with opposite signs. Thus
$\operatorname{Var}(\eta)=\epsilon^2$ and

$$
 J/a=\log_2\frac{2d+1}{2\sqrt{d(d+1)}}
     =\log_2\cosh\!\left(\frac{\ln2}{2}\epsilon\right).
$$

As positive integer cardinalities $d$ increase,
$J/(a\epsilon^2)\to\ln2/8$. The universal coefficient is
therefore sharp in the model with unrestricted finite integer
cardinalities. In fact it stays sharp using only binary and
ternary wire factors. Replace $d+1,d$ by $2^p,3^q$, respectively,
and use products of repeated binary or ternary wires to realize
them. The same calculation gives $\log_2\cosh((\ln2)\epsilon/2)$
with $\epsilon=|p-q\log_2 3|$. The latter can tend to zero through
positive differences: $\log_2 3$ is irrational by unique prime
factorization, and the pigeonhole principle applied to the
$N+1$ fractional parts of its first $N+1$ multiples gives two
within $1/N$. Their difference yields positive $p,q$ at large
$N$ and the desired approximation. Thus sharpness does not rely
on a single implemented cardinality exceeding a machine bound.
These families also rule out a uniformly positive gap from a
mismatched profile based only on arity, site count and placement.

**Why a lower bound needs saturation data.** Keep two consecutive
binary wires on the same three sites, but use multiplicities
$(M,1)$. The contrast variance is unchanged as $M$ grows.
After subtracting the first branch's affine term,
$f(x)-(\log_2M+x_1)=\log_2(1+2^{x_2-x_1}/M)$ tends uniformly
to zero on the fixed finite cut support and its mean. Thus
$J/a\to0$: there is no positive multiplicity-independent
lower coefficient on contrast variance, even with fixed ranks
and geometry. Conversely ATG's fixed-geometry adjacent-wire
example, with ranks $(d,1)$, $(1,d)$ and unit multiplicities,
has $J/a=\log_2(d+1)-\log_2(2\sqrt d)$, unbounded as $d$ grows.
These are limitations of proposed universal estimates, not
of (4).

## 4. Gap propagation through an expression DAG

At a positive-scale full-block sum write $h_j=H_S(T_j)$,
$g_j=G_S(T_j)$, $y_j=h_j/a$, and $d_j=g_j/a$. By induction
$g_j\ge0$. Nontrivial cut ranks add across the full local blocks;
multiplicities count independent repeated blocks. Consequently

$$
 G_{\rm sum}
   = J + a[f(y+d)-f(y)]
   = J + \sum_j w_j g_j,\qquad
 w_j=\int_0^1p_j(y+td)\,dt. \tag{7}
$$

Here $\bar x=y+d$, $w_j>0$, and $\sum_jw_j=1$.
This is the fundamental theorem of calculus applied to $f$,
not a replacement of nested block sums by a single sum. For
example the propagation term is bounded more tightly by
$p(y)\cdot g$ and $p(y+d)\cdot g$ on the lower and upper sides,
respectively, by convexity. In fact (2)'s Bregman identity gives
the exact difference from each bound.

Units and diagonals have gap zero. A trivial lift preserves
the gap, a product adds the gaps (one per occurrence), and an
$n$-fold power multiplies by $n$. These follow from the
cut-rank recurrences and the identical operations on price.
A zero-scale sum has zero gap; because all its reachable
subplacements also have zero scale, it may be treated as a
terminal zero for propagation. Equations (2) and (7) then
give a nonnegative DAG decomposition:

$$
 G_{\mathrm{root}}=\sum_b W_{\mathrm{root},b}\,J_b, \tag{8}
$$

summing over the reachable positive-scale block-sum nodes.
Here $W_{\mathrm{root},b}$ is the sum of products of edge
weights over occurrence paths from the root to $b$, including
the empty path if appropriate. Edges have weight 1 for lifts
and each product occurrence, $n$ for a compressed power, and
$w_j$ for a counted branch term of a positive-scale sum (the
multiplicity is already in $p_j$). Repeated use of a DAG node
means repeated occurrences, so it contributes once along
each path. Formula (8) follows by substituting the recurrences
in reverse topological order; its weights depend on the
particular child data.

Thus every local mismatch contributes without cancellation.
The root gap is zero exactly when each reachable positive-scale
sum has proportional cut profiles on its own placement.
For a nonzero witness (6) at node $b$, multiplying it by any
positive root-to-$b$ path weight also lower-bounds the root gap.
These exact weights do not make a binary64 traversal a certified
gap calculator; the formula explains which comparisons and
modeled widths a certificate would have to bound.

## 5. Collinear copy products: a discrete criterion

Suppose the full placement is the increasing collinear list
$s_1,\ldots,s_n$ with $n\ge2$ distinct points. All positive-mass
cuts are consecutive gaps, each with mass $|s_{k+1}-s_k|$.
For a child that is a product of independent shared indices,
let $r_j(k)$ be its rank at gap $k$. Each index of size $D$
contributes $D$ to exactly the gaps between the two extreme
sites of its support. Singleton indices contribute nothing.
Define $L_j(k)$ and $R_j(k)$ as the products of dimensions of
nonsingleton indices whose support starts and ends at $s_k$,
respectively. Then at each interior site

$$
 r_j(k)/r_j(k-1)=L_j(k)/R_j(k).
$$

It follows that the children have proportional profiles if and
only if these **endpoint ratios agree across the children at
every interior site**. Indeed the consecutive ratios of
$r_i(k)/r_j(k)$ are then all 1, and conversely. This is a
condition on exact integer products, independent of the
positive lengths of the gaps. It does not impose equality of
the original supports or placement formats. At the two
outer sites there is no equation: the adjacent trivial-cut
ranks are not part of the proportionality comparison.

Conversely, an arbitrary vector of positive integer ranks per
gap is realizable by a copy product: use one wire of that
cardinality on each consecutive pair, omitting unit wires.
If a concrete engine bounds the size of one label, this
converse in that engine applies to ranks factoring into
allowed cardinalities: use multiple wires on a gap instead.
Any finite positive weighting of consecutive gaps can be
realized by their lengths in exact real geometry. The proof
is the immediate crossing rule since each such wire crosses
exactly its own gap. This explains why general finite-law
behavior in (2)–(5) can already occur within the explicit
model, even without noncollinear sites.

## 6. Reproduction and limits

From the repository root, run

~~~sh
python3 experiments/cut-gap/verify.py
~~~

The standalone standard-library program checks the rectangle
cut masses both by difference hulls and an independent
angular quadrature; positive and zero profiles; the
reverse-divergence identities, covariance bounds and sharp
binary examples at high Decimal precision; exact collinear
endpoint ratios; and a reused-node DAG instance with
independent numerical integration of the propagation weight.
Deterministic numerical checks are separate from the proofs
and do not certify float outputs.

No production evaluator, cut enumeration budget, arbitrary
tensor-spectrum theorem, or numerical certification is proposed
here. Cuts and ranks in the statements are exact mathematical
objects; using a finite sample of cuts, rounded scales, or
an approximate rank-ratio comparison changes what can be
concluded. The cut test is about the admitted structured tensors,
not a definition of $H$ on other classes.

[foundations]: https://github.com/uberfap/adelica/blob/a0c6241e891e6c5268e499467f3947aa05d6d2a8/docs/research/spectral-foundations.md
[entropy]: https://github.com/uberfap/adelica/pull/52
[EG]: https://github.com/openai/math/blob/25d68c071b4859f800ddbe07a3d51f37830104d2/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/paper.pdf
[ATG]: https://github.com/openai/math/blob/25d68c071b4859f800ddbe07a3d51f37830104d2/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf
[BT]: https://dmtcs.episciences.org/articles/2080/download
[BMDG]: https://www.jmlr.org/papers/v6/banerjee05b.html
