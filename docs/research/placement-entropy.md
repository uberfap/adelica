# Weighted placement entropy

Refs [#47](https://github.com/uberfap/adelica/issues/47) and the
[placement-circuit experiment at 0b6029a6][circuits].
Research note, not a production API, novelty claim, Lean formalization,
or certified floating-point analysis.

## Scope and normalization

A node is a nonempty full block-disjoint direct sum. All blocks have the
same explicit planar placement, including the sites on which a block is
trivial. Let h_j be the logged price of block j, let m_j be its positive
integer multiplicity, and let t be the placement half-perimeter. The
positive-temperature notation below treats the h_j and t as independent
scalar inputs before specializing to geometry.

This is the weighted extension of the unweighted padding calculation
in [the experiment][circuits]. [Arithmetic tensor geometry][ATG],
Theorem 1.1 and §§3.1–3.2, supplies the normalized planar value, full-block
additivity before logarithms, and repeated-block notation. [Euclidean
geometry in the asymptotic spectrum of tensors][EG], Theorems 1.1 and
5.3, supplies compatible Euclidean spectral prices and the mean-width
normalization. In the plane the scale is the half-perimeter, with
length for a segment and zero for a point. These inputs already give
the scalar formula; the calculus below does not establish a new
spectral point or evaluate a general tensor.

All logs below are base two except ln. Put L = ln(2), M = Σ_j m_j,
h* = max_j h_j, and M* = Σ_{j:h_j=h*} m_j. For t > 0 write

```text
Z = Σ_j m_j 2^(h_j/t),       F(h,t) = t log₂ Z,
p_j = m_j 2^(h_j/t)/Z,       μ = Σ_j p_j h_j,
E(p) = −Σ_j p_j log₂(p_j/m_j).
```

The distribution on individual copies gives each of the m_j copies
probability p_j/m_j. Thus E is its Shannon entropy, equivalently
H₂(p) + Σ_j p_j log₂ m_j. All sums can be taken over the listed groups;
expanding the copies is not needed. An empty sum is outside this note
(the zero tensor has price −∞). Fixed positive real weights give the
algebraic differential identities as well, but the individual-copy
interpretation refers to integer counts.

## Variational principle and derivatives

For any group probability vector q, set 0 log₂ 0 = 0. Direct substitution
gives

```text
F(h,t) − [Σ_j q_j h_j + t E(q)] = t D₂(q || p) ≥ 0.
```

Here D₂(q || p) = Σ_j q_j log₂(q_j/p_j), nonnegative by concavity
of the log, with equality only at q = p. Consequently F is the maximum
of the affine expressions on the left bracket. This gives joint
convexity in (h,t) for t ≥ 0 once F(h,0) = max h is included. It also
gives coordinatewise monotonicity in h and t, since E(q) ≥ 0 for
positive integer counts.

Differentiation at t > 0 for fixed counts gives

```text
∂F/∂h_j = p_j,
∂F/∂t = log₂ Z − μ/t = E(p),
∂p_j/∂t = −(L/t²) p_j (h_j−μ),
∂²F/∂t² = (L/t³) Var_p(h).
```

In particular, at positive t, the second derivative vanishes exactly
when all h_j agree. For simultaneous height increments u and scale
increment v, differentiating p in that direction gives
p'_j = (L/t) p_j (x_j − Σ_i p_i x_i), where x_j = u_j − vh_j/t.
Also E'(p) = −Σ_j p'_j h_j/t by Σ_j p'_j = 0. Hence the full
directional second derivative is

```text
D²F[(u,v),(u,v)] = (L/t) Var_p(u−vh/t).
```

It vanishes exactly when u_j − vh_j/t is independent of j. Along a
segment with positive endpoint scales, convexity is strict unless
h_j/t and h'_j/t' differ by one common constant across j: the numerator
of u−vh/t along the segment is t u − v h, which is constant there.
The null directions include a common shift of all heights and positive
homogeneous rescaling of (h,t).

## Zero scale, ties, and sharp padding bounds

The value extends continuously from t > 0 by F(h,0) = h*. This follows
from factoring out 2^(h*/t):

```text
F(h,t) = h* + t log₂ M* + t log₂(1+r(t)),
r(t) = Σ_{j:h_j<h*} (m_j/M*) 2^{−(h*−h_j)/t}.
```

If there are nonmaximal blocks, let g > 0 be the smallest gap and M_g
the total multiplicity at that gap. Then
(M_g/M*)2^(−g/t) ≤ r(t) ≤ ((M−M*)/M*)2^(−g/t).
With x = r(t) ≥ 0, the inequalities x/(1+x) ≤ ln(1+x) ≤ x
give an explicit exponentially small correction at fixed h. The upper
bound on r is exact if all nonmaximal gaps equal g; with no nonmaximal
blocks r = 0. In the geometric circuit a fully collapsed placement
has all child heights zero, so its cost is zero, not an arbitrary h*.

At fixed heights, the limiting individual-copy distribution as t goes
down to zero is uniform on the M* highest copies. As t goes to infinity
it is uniform on all M copies. By continuity of Shannon entropy and
the nonnegative second derivative, the right derivative at zero is
log₂ M*, and for finite 0 ≤ b ≤ a,

```text
(a−b) log₂ M* ≤ F(h,a) − F(h,b) ≤ (a−b) log₂ M.
```

Sharper endpoint bounds replace the two logs by E(p(b)) and E(p(a)),
interpreting b = 0 by the top-copy limit. If a > b, both endpoint
inequalities are strict when some heights differ, and are equalities
when every height agrees. The upper universal bound is attained by
equal heights; for a prescribed top multiplicity the lower universal
bound is approached by taking the nonmaximal gaps to infinity. In
particular, increasing a true block-sum scale strictly increases its
price whenever M > 1, but extending a node to sites inside its existing
hull has scale increase zero.

Examples: at t = 1, h = (0,1), and m = (2,1), one has F = 2,
individual-copy probabilities (1/4,1/4,1/2), F' = 3/2, and F'' =
ln(2)/4. The group entropy alone is only one bit. For h = (2,2,1)
and m = (3,5,7), the zero-scale right derivative is log₂(3+5) = 3,
not zero and not log₂ 15.

## Finite perturbations and sensitivity

Let (h₀,t₀) and (h₁,t₁) be two scalar inputs for the same counts, with
increments u = h₁−h₀ and v = t₁−t₀. Take p₀ and p₁ to be the variational
maximizers at the endpoints. At zero scale any probability vector
supported on the maximizing groups is suitable. The variational
formula bounds the finite difference from both sides:

```text
p₀·u + E(p₀)v ≤ F(h₁,t₁)−F(h₀,t₀) ≤ p₁·u + E(p₁)v.
```

At positive endpoint scales, the lower gap is exactly t₁ D₂(p₀ || p₁);
the upper gap is exactly t₀ D₂(p₁ || p₀). This follows by evaluating
the variational identity at the opposite endpoint. At t₁ = t₀ = t > 0
one also has the exact exponential tilt

```text
F(h₀+u,t)−F(h₀,t) = t log₂ Σ_j p₀,j 2^(u_j/t).
```

In particular the difference is between min u and max u, and for
positive t each bound is an equality only if the u_j agree. This
proves 1-Lipschitz continuity in the sup norm, including at t = 0.
Combining with the scale bound gives, for any nonnegative scales,

```text
|F(h₁,t₁)−F(h₀,t₀)| ≤ ‖u‖∞ + |v| log₂ M.
```

The two constants cannot be reduced: take a common height shift or
take equal heights, respectively. If the component and scale errors
have independent interval bounds, coordinatewise monotonicity gives
an exact scalar enclosure over that box by evaluating F at its lower
and upper corners (clip a lower scale to zero).

For a second-order bound with both scales positive, put g = t₀u−vh₀
and R = max g−min g. Along the segment, the full Hessian identity gives
F''(s) = L Var_{p(s)}(g)/t(s)^3. A variable in an interval of length R
has variance at most R²/4, since its mean minimizes the squared
distance and the interval midpoint has mean squared distance ≤ R²/4.
Integrating the Taylor remainder and using
∫₀¹(1−s)/(t₀+sv)^3 ds = 1/(2t₀²t₁) gives

```text
0 ≤ F(h₁,t₁)−F(h₀,t₀)−p₀·u−E(p₀)v ≤ L R²/(8t₀² t₁).
```

The constant 1/8 is sharp in the local limit: use two unit weights,
equal starting heights, fixed positive scale and opposite infinitesimal
height changes. There cannot be a uniform quadratic bound down to
zero scale. For example, with two unit counts and h = (0,0), a height
increase ε in only one slot changes F(h,0) by ε, not the ε/2 suggested
by the positive-scale gradient at the tie.

For a simultaneous one-sided departure from t = 0, let J* be the
maximizing groups of h and use increments su, sv as s ↓ 0 with v ≥ 0.
Factoring out 2^(h*/(sv)) if v > 0, or using the maximum if v = 0, yields

```text
lim_{s↓0} [F(h+su,sv)−h*]/s =
    v log₂ Σ_{j∈J*} m_j 2^(u_j/v)     if v > 0;
    max_{j∈J*} u_j                    if v = 0.
```

Only the old maximizers survive in this first-order formula. Thus
log₂ M* is the pure-scale derivative, not a simultaneous perturbation
law when the tied heights also move.

A complementary large-scale estimate is available. Write w_j = m_j/M,
μ_w = Σ w_j h_j, and R_h = max h−min h. For all t > 0,

```text
0 ≤ F(h,t)−t log₂ M−μ_w ≤ L R_h²/(8t).
```

Indeed G(s) = log₂ E_w 2^{s(h−μ_w)} has G(0) = G'(0) = 0 and
0 ≤ G''(s) ≤ L R_h²/4 by the same variance bound, and the difference
is tG(1/t). Expanding at s = 0 gives the leading correction
L Var_w(h)/(2t) at fixed heights. This also shows sharpness of 1/8
in the limit for two equally weighted endpoint heights.

## Geometry perturbations

Keep the site labels and supports fixed, and move x_i to y_i = x_i+δ_i.
For a placement J write Δ(J) for its half-perimeter. A projected width
is the maximum over coordinate differences in that direction, so the
triangle inequality for those maxima gives

```text
|width_u(y_J)−width_u(x_J)| ≤ width_u(δ_J).
```

Integrate with the planar mean-width normalization from [EG, §5.2][EG].
Writing w(θ) for the full width in orientation θ,
Δ = (1/2)∫₀^π w(θ)dθ, hence

```text
|Δ(y_J)−Δ(x_J)| ≤ Δ(δ_J)
  ≤ inf_c Σ_{i∈J} ‖δ_i−c‖₂,
Δ(δ_J) ≤ π inf_c max_{i∈J} ‖δ_i−c‖₂.
```

For the first upper bound, a list's projected range is at most the sum
of absolute projected deviations from any c; half the integral of
each absolute projection is its Euclidean length. For the second,
every width is at most twice the radius of a disk around c. A common
translation gives Δ(δ_J) = 0. The coefficient one on displacement
half-perimeter is attained already by x_i = δ_i, y_i = 2δ_i on any
noncollapsed placement. These are geometry estimates, independent
of a spectral point choice; compare the more general leg-transport
inequality [ATG, Eq. (3.1)][ATG].

A diagonal of size d on support J consequently changes by at most
Δ(δ_J) log₂ d. A product of fixed diagonals changes by at most the
sum of those support-specific bounds. For a block sum at S the
new term is at most Δ(δ_S) log₂ M plus the maximum of the child
bounds. A pure trivial extension changes no logged price and adds
no hull term, even if its own placement grows. The two endpoint
entropy bounds and the finite variational bounds above can be applied
instead when endpoint heights and scales are available. The bound
depends on relative, not absolute, displacements. No binary64
implementation has been certified to enclose these quantities.

## Nested padding and flattening

Consider an outer full block sum at scale a > 0. Group g has outer
multiplicity n_g, and consists of a full block sum of heights h_g
and counts m_g on an inner subplacement of scale b_g ≤ a. Let
H_g = F(h_g,b_g) be the value of padding after each inner sum. Moving
the padding before the inner full block sum instead yields H_g + d_g,
where d_g = F(h_g,a)−F(h_g,b_g). This describes a **different**
tensor construction. Once all scales agree, repeated full block sums
associate by additivity before logs, multiplying the counts n_g m_g,j
when flattening. At different scales this simplification is invalid:
for b_g > 0, an extension to a changes an unlogged value q to
q^(b_g/a). At b_g = 0 there is no unlogged scale-zero value; the
logged extension still preserves the child price.

Let P_g be the outer Gibbs probability of group g, including n_g
but computed with the original H_g. The total price increase is
exactly

```text
a log₂ Σ_g P_g 2^(d_g/a).
```

This is between Σ_g P_g d_g and max_g d_g, by Jensen and
monotonicity. With lower and upper estimates l_g ≤ d_g ≤ u_g,
plugging l_g or u_g into this expression gives the corresponding
monotone bounds, often sharper than max_g u_g. In particular
one can use (a−b_g) log₂ M_g* and (a−b_g) log₂ M_g for each group.
If any positive-multiplicity group has a > b_g and more than one
inner copy, the increase is strictly positive. If all b_g = a,
the increase is zero.

A basic counterexample to flattening at different scales is two
unit blocks on a segment of length one, then trivially extended
to a collinear placement of span three. Summing first costs one;
extending each unit first and then adding in full blocks costs three.
The new site's two distinct blocks account for the difference; merely
padding the already summed tensor does not create that label there.

## Shared expression DAGs: finite errors and exact adjoints

Use the nonzero expression language in [#41][circuits]. All operations
act on stored real logged heights. A product has one input edge per
occurrence, not per distinct child; a power with exponent n may
represent n such occurrences by a single edge of weight n. Unit, copy
diagonal, extension, product, power, and block sum are the only
operations considered. Restriction, cancellation in an ordinary sum,
and general tensor spectra are outside the DAG.

**Global construction-level displacement bound.** Fix the combinatorial
circuit with no externally supplied heights. Its continuously extended
height H(X) is a seminorm on the vector X of matched labeled planar
coordinates, including coincident sites or displacements. The statement
is about the scalar extension, not whether a distinct-site API accepts
every vector in that domain.
Indeed, Δ(X_J) is itself a seminorm: its width formula gives
subadditivity, homogeneity and reflection invariance. A diagonal is
thus convex. Inductively, extensions keep the child's function,
products and powers use nonnegative linear combinations, and a block
rule composes a jointly convex, coordinatewise nondecreasing function
with convex child heights and a convex placement scale. This preserves
convexity, also at coincident placements via F(h,0) = max h. Every
rule preserves nonnegative homogeneity and invariance under simultaneous
reflection of all sites. Convexity at the midpoint and homogeneity
give subadditivity, so on the entire circuit

```text
|H(Y)−H(X)| ≤ H(Y−X).
```

This bound uses the **same circuit on the displacement coordinates**,
not the separately bounded errors of its nodes. Its coefficient one is
sharp for every nonzero such seminorm by taking X = D and Y = 2D with
H(D) > 0. For a binary wire and a unit in separate full blocks on a unit
displacement segment, the displacement circuit costs log₂ 3 while
the per-node max-plus bound is 1 + log₂ 2 = 2. The known geometric
joint-convexity laws [ATG, Lemma 3.2][ATG] and [EG, §2.3][EG]
are consistent with this circuit-level derivation.

The nullspace has a direct description. Take the hyperedges to be
all reachable diagonal supports with d > 1, plus all reachable
full-block placements with total copy count M > 1. Then H(X) = 0
exactly when the coordinates are constant on each connected
component of this hypergraph. For a nonnegative vector of child
heights, F ≥ max h, and if M > 1, F ≥ t log₂ M; thus a root of price
zero forces every reachable contributing height and every active
scale to vanish. Conversely, when every listed hyperedge has scale
zero, structural induction gives price zero. Count-one block nodes
and trivial extensions add no new hyperedge. Isolated labels can
move independently in the nullspace. If external heights are fixed
rather than computed from the placement, the seminorm result need
not hold; the scalar interval and DAG estimates below still apply.

**Static propagation.** Assign a magnitude e_v to the uncertainty of
each node, nonnegative local additive arithmetic uncertainty η_v, and
a scale error bound r_v if the node uses a scale. From the scalar
inequalities, safe forward recurrences are

| Node | Output error bound (in addition to η_v) |
| --- | --- |
| Unit | 0 |
| Diagonal of size d | r_v log₂ d |
| Trivial extension | e_child |
| Sitewise product | Σ over edges e_child |
| n-fold power | n e_child |
| Full block sum | max over groups e_child + r_v log₂ M_v |

A shared child is evaluated once but its error is counted once per
relevant use by these rules. In particular, n copies as tensor
**factors** magnify a child's error by n. The same n copies as full
**blocks** give F(h,t) = h + t log₂ n and magnify a common child error
by just one. The rules remain valid at zero scale with the scalar
extension of F, and bound real arithmetic plus any independently
justified local errors. They do not purport to supply the η_v for
binary64.

For an exact interval hull over a relaxed rectangular primitive
domain, propagate lower endpoints through every real operation and
add −η_v, and propagate upper endpoints and add +η_v. Count repeated
edges as above; use each shared primitive parameter's same corner
everywhere. Every operation is nondecreasing in its height and scale
inputs, so these two simultaneous corner evaluations attain the lower
and upper results over that box, even with repeated uses. This refers
to independently bounded primitive scalars and local additive errors;
actual site moves couple different interval coordinates, so the box
is generally an over-approximation of geometric realizability.

**Exact sensitivity.** At positive scales, a local edge from parent
v to child w has derivative a_vw: one for an extension or one
occurrence in a product, n for a power, and p_j for the block sum's
group j. The local scale derivative b_v is log₂ d at a diagonal,
E(p) at a block sum, and zero otherwise. Initialize the root adjoint
λ_root = 1 and all others zero. Traverse edges from parents toward
children in reverse topological order, accumulating

```text
λ_w += λ_v a_vw    for each edge occurrence.
```

Each λ_w is the sum of products of edge derivatives over paths to w;
this follows by recurrence and does not require unrolling the DAG.
The formula for a differentiable one-parameter path is

```text
dH_root/ds = Σ_v λ_v b_v t'_v
            + Σ_{primitive heights and local additive inputs v} λ_v z'_v.
```

If multiple nodes read the same scale, their terms add for that one
primitive. Repeated block groups pointing to one child add their
probabilities to its adjoint. Integration gives the exact finite
difference between endpoints, along paths of positive scales with
fixed positive integer multiplicities. When a scale hits zero only at isolated
parameters, continuity and the finite Lipschitz bounds extend the
integral across them. For an affine site-motion path, the geometric
scales are Lipschitz by the displacement bound and differentiable
almost everywhere; a placement is either always collapsed or hits
the fully collapsed state at most once. On a valid always-collapsed
geometric node the price is the constant zero, and it contributes
no adjoint source. This distinguishes exact, path-dependent
sensitivity from a universal finite error budget and keeps the
geometry argument independent of arithmetic implementation.

As a check, let a shared leaf have height h, use it in a block node
A = F_t((h, c); (3,1)), and also in B = 4h. Let the root be
F_t((A,B); (2,1)) using the same scale t. If p is the probability
of the h group in A and P that of the A group at the root, then

```text
∂H_root/∂h = Pp + 4(1−P),
∂H_root/∂t = E_root + P E_A.
```

The multiplicity two of A is already in P. Multiplying its adjoint
by two again would double-count the repeated blocks.

## Independent numeric spot checks

From the repository root, run:

```sh
python3 experiments/placement-entropy/check.py -v
```

The standard-library script works at 100 decimal digits. Its checks
include exact integer dyadic rank sums, hand-computed weighted
entropy, centered differences for the joint Hessian and shared
adjoints, the finite KL gaps, simultaneous departure from zero,
large-scale variance, 100 seeded displacement-hull examples, and 40
seeded checks of the full circuit displacement bound.
A mixed-placement case checks both the exact outer tilt and its
agreement with explicitly flattened counts once the scales match.
These checks exercise examples and constants; they do not prove
the identities or certify the production crate's binary64 outputs.

[ATG]: https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf
[EG]: https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/paper.pdf
[circuits]: https://github.com/uberfap/adelica/blob/0b6029a6e13a54b5ece6c4156300fa7cc251e4c9/experiments/placement-circuits/RESEARCH.md
