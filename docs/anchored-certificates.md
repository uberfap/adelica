# Exact lower-bound certificates for anchored placement

Scope: [#95](https://github.com/uberfap/tensor-geometry/issues/95),
[#98](https://github.com/uberfap/tensor-geometry/pull/98). This verifier is separate
from the 0.4.0-alpha.1 explicit-tensor release. It does not search for a witness
or add a placement optimizer.

## Contract

The input arena fixes a checked planar expression, its label IDs and its DAG.
The arena's stored binary64 coordinates are placeholders for this query.
A list of rational anchors instead fixes those coordinates exactly. All
other root labels are free throughout the plane. The result is a rational
lower bound on the anchored infimum; it does not assert equality, existence
of a minimizer, or an exact spectral value on arbitrary explicit tensors.

The domain used in the proof is the continuous scalar extension of the
structured spectral cost. It permits geometric collisions without
identifying their labels or tensor factors. The checked result is therefore
also a lower bound when one additionally requires all labeled points to
be distinct. With pairwise distinct anchors and no other restrictions,
distinct labeled placements are dense in the affine anchor slice. The
two infima agree by continuity, but attainment can differ. The API checks
anchor labels and rational coordinate distinctness and will not produce an
arena at a colliding minimizer.

Supply one certificate entry per reachable node, in the order of
`ExpressionPlan::node_ids()`. Reusing the same node along several paths adds
the corresponding masses. A block entry contains one rational probability
and one log bound per *listed* term, even if a term has many counted copies.
The optional local force is zero (empty arcs) or a complete upper-semicircle
rational arc partition. A weight-zero component is still structurally and
arithmetically checked; its contribution is zero. Only the combined force
must balance at free sites.

## Soundness review

Fix a placement X. Let D_J(X) be its half-perimeter on support J. The
width formula, with the point and segment limits included, is

    D_J(X) = (1/2) ∫₀^π (max_i u(θ)·X_i − min_i u(θ)·X_i) dθ.

For an arc [θ₀,θ₁] choose any *fixed* local pair i₊, i₋. Pointwise
the selected width cannot exceed the true width. Integrating gives
a force at i₊ equal to
((sin θ₁−sin θ₀)/2, (cos θ₀−cos θ₁)/2), and the negative force at i₋.
The sum of these arc forces therefore evaluates below D_J(X) for
every X, not just for a construction-time placement. A unit circle
point with y ≥ 0 is uniquely located on the upper semicircle; strictly
decreasing x is equivalent to strictly increasing angle there. Unit norm,
domain and order can all be checked in rational arithmetic. The first
point is fixed at (1,0) and the last must be (−1,0). Reversed label
choices are allowed; reversed or incomplete arcs are not.

The full-block rule at scale D>0 is the log-sum-exp perspective. A fixed
grouped probability vector q gives the lower bound

    Σ_j q_j h_j + D Σ_{j:q_j>0} q_j log₂(m_j/q_j).

One way to see the inequality is Jensen's inequality for log applied
to the partial sum over q_j>0, with missing positive terms restored
afterwards. Equality is exactly the Gibbs policy for D>0. At D=0
the weighted child heights are at most their maximum, so the inequality
also holds in the scalar extension. The diagonal rule is
D_J(X) log₂(cardinality), while lift, product and power impose nonnegative
deterministic coefficients. All local coefficients are nonnegative:
m≥1, 0<q≤1. Thus the rational substitutions can decrease them safely.

For nonnegative s/t, the verifier checks s/t ≤ log₂(m/q) by comparing
(m q_den)^t and 2^s (q_num)^t exactly. It rejects rather than guesses when
the exponent, limb or work budget is exceeded. A zero lower bound is
valid directly, since the argument is at least one.

Starting at the root and visiting parents before children, substitute
the local inequalities. The coefficient on a shared child is the sum of
all reached terms; addition is valid because they are nonnegative exact
rational weights. This gives a global linear force functional dominated
by the true cost. Convex combinations preserve dominance without
needing components to balance separately. If the combined force on a
free site is nonzero, its infimum over that site's motion is −∞ and
the checker rejects the witness. If every free force is zero, the
linear functional is the anchor work computed by the checker, independent
of the placement of free labels. This proves soundness without invoking
a strong-duality or density result.

The stronger [#98](https://github.com/uberfap/tensor-geometry/pull/98) completeness
argument uses [Sion's minimax theorem][Sion] on the compact dual force
body and the affine slice. It also checks a subtle extra step: density
of rational forces in the unconstrained body alone does not imply
density on its exact free-balance slice. A spanning set of signed
rational support transfers provides a small correction in the linear
span, so exact balance can be obtained after mixing. The present finite
verifier can express such mixtures, but its fixed-width rational and
limb/work limits do not promise finite acceptance or arbitrarily sharp
certificates under fixed settings. No claim is made about certificate
search complexity, a stable API, or an automatically certified
primal-dual gap. An independent verified upper bound at an admissible
primal placement would be needed for such a gap.

## Fixtures and reproduction

- **22 attained, uniquely.** Anchor A=(0,0), C=(8,0), let B vary, and use
  three binary AB summands and one eight-valued BC summand. The certified
  policy (3/4,1/4) makes the wire coefficients both 3/4, and entropy
  coefficient 2. Positive horizontal forces telescope through B and
  together with the anchor-scale force prove (3/4+2)·8=22. At B=(6,0)
  the heights are both 6 and the Gibbs policy is precisely (3/4,1/4),
  proving attainment. Equality in the scale lower bound requires B to
  lie on segment AC (the triangle inequality for the two wire distances).
  On that segment equal heights require x=3(8−x), hence B=(6,0).
- **16 is an unattained distinct-site infimum.** Use two binary wires
  with multiplicities (1,2). The policy (1/2,1/2) balances the force on B
  and proves (1/2+3/2)·8=16. Equality again requires B on AC; there the
  Gibbs log-odds of the first term are −1+(x−(8−x))/8. They vanish only
  at x=8, i.e. B=C. The collision is forbidden in the production arena,
  but B→C along the segment gives the stated infimum.
- **110 through sharing.** Two occurrences of the first block plus
  a threefold power of that same node give total reach 5. The certified
  work is 110 without expanding the DAG or its counted copies.
- **Rotated direction.** On an edge of exact displacement (3,4), an
  arc endpoint at (−4/5,3/5) supplies the exact unit force (3/5,4/5).
  For a ternary diagonal, log₂3≥3/2 passes and log₂3≥8/5 fails.

Run `cargo +1.85.0 run --locked --example anchored_certificate` to see both
anchor cases. The example prints the verified lower bounds separately from
the floating-point primal estimates; the exact equality arguments are above.

Run `cargo +1.85.0 test --locked --test anchored_certificate`. The
suite checks valid and corrupted witnesses, both optimum cases, shared
reach, exact balance after mixing, typed work/overflow failures and anchor
ownership. The input proof size is counted, not its expanded form. Verifier
scratch is linear in the bounded reachable node and root site counts;
anchor uniqueness uses pairwise work charged against the same budget.
Per-site support membership and force lookup are binary searches over
canonical site lists. Arbitrarily large rational denominators may need
a future bounded big-rational representation; this implementation never
silently converts a failed exact check to floating point.

[Sion]: https://msp.org/pjm/1958/8-1/pjm-v8-n1-p14-p.pdf

## Paired placement replay

`verify_anchored_placement_gap` checks the lower witness unchanged and
recomputes an upper bound at a proposed rational placement. Supply exactly
one coordinate for each free root label. Anchors are supplied only once to
the shared problem, so the upper witness cannot move an anchor. The distinct
domain rejects coincident labels; the relaxed domain evaluates the same
expression at a collision without merging its tensor factors.

For diagonals the upper evaluator constructs the convex hull with checked
rational predicates. Perfect-square distances and power-of-two logarithms
are exact. Other square roots are rounded up to a binary grid; the upper
logarithm uses the bit length of the exact 32nd power. The remaining supported
nodes only add, lift, or multiply by positive integers. One reachable counted
direct sum supports exact dyadic accumulation or an outward-rounded grid;
a second counted direct sum returns an unsupported-node error. Arithmetic and resource errors produce no
bound; an ordinary floating-point estimate is never substituted.

The resulting interval brackets the infimum, and its width bounds the
suboptimality of the supplied placement. Exact equality of its endpoints
proves attainment in the requested domain. Positive width does not certify
that the placement is suboptimal or that it attains the infimum.

### Check a proposed placement

Run the repository example (this uses the replay API on the development branch):

```sh
cargo run --locked --example placement_gap
cargo run --locked --example placement_gap -- 2 1/2
```

The example fixes A at (0, 0) and C at (4, 0), with one binary wire on each
of A–B and B–C. Only B is free. The first command checks two rational
placements:

- (2, 0) returns lower = upper = 4 and proves attainment.
- (2, 3/2) returns lower = 4, upper = 5, and a certified gap bound of 1.
  The midpoint independently attains 4, so the off-axis placement really
  does cost 1 extra. A positive gap alone would not prove that.

Coordinates supplied after `--` are integers or fractions such as `1/2`.
A collision with an anchor is rejected in this example's distinct-site
domain. Results are printed as exact rationals; the upper endpoint can be
a conservative bound rather than the placement's exact cost.
