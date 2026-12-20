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

[ATG]: https://github.com/openai/math/blob/main/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf
[EG]: https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/paper.pdf
[circuits]: https://github.com/uberfap/adelica/blob/0b6029a6e13a54b5ece6c4156300fa7cc251e4c9/experiments/placement-circuits/RESEARCH.md
