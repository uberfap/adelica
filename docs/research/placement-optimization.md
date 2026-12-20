# Generating anchored placement certificates

Refs [#95][95], [#98][98] and [#100][100]. Research only. The generator is
separate from the production verifier explored in [#107][107]. It does
not change the Rust crate or supply a general optimizer.

## Two separate witnesses

An exact lower witness proves a bound for **all** placements with the
fixed rational anchors, even when the candidate search is local. It is
a normalized convex mixture of the force certificates from #98. An
upper witness is instead an explicitly admissible rational placement;
only this path requires distinct labels. Its directed score is an upper
bound on the optimum over such placements. The lower proof, the upper
proof, and the coordinate-search heuristic are separate.

Inputs here are the fixed planar shared-index expression grammar:
positive integer cardinalities/multiplicities, full common-placement
disjoint blocks, and nonnegative deterministic operations with explicit
lifts. A site may be unused. None of the formulae concern arbitrary
dense-tensor spectral values. Scalar costs extend continuously across
collisions without identifying labels. Existence of an optimum in that
extension does not imply attainment in an actual distinct-site arena.

## Proposing a lower witness and repairing its balance

Given reference coordinates, calculate approximate grouped Gibbs weights
and round each node's vector to rational probabilities with exact sum
one. Draft log lower bounds are verified by integer inequalities, as
in #98. For each active support, near its projected-order crossing angles,
partition the upper semicircle using rational unit points. For a selected
pair on each arc, the integrated projection is a lower linear support
force. The generator takes the extremal pair at an intermediate rational
direction; optional exact-tie directions express a chosen approach to a
collision. Wrong arc labels or probabilities only cost sharpness: supplied
arcs, positivity, logs and forces are checked independently by #98.

The trial force p will usually not be exactly balanced at free sites.
Merely rounding the residual to zero would be incorrect. The following
construction gives an exact repair, with a quantitative cost.

1. For each root-reachable diagonal with d>1 and block with total
   multiplicity >1, connect the labels of its support by a star. Keep
   the generating support on each edge. Singletons contribute no edge.
   On each connected component, choose a spanning tree rooted at an anchor
   if it contains one.
2. There is a common rational certificate policy, uniform at block groups,
   giving each active node a strictly positive rational coefficient from
   log lower bounds and positive reach. At the support of a tree edge e
   this yields the point force body witnesses ±c_e times a coordinate-axis
   unit transfer, with c_e>0; put zero force on all other supports.
   These are exact complete certificates. For x transfers split the
   upper semicircle at (0,1) and switch the pair sign across the split.
   For y transfers use the same pair on the complete half-turn.
3. Put demand p_i at each free label and zero at an anchor. For a tree
   edge joining v to its parent, sum the demands in v's subtree into R_v.
   Add a transfer of −R_v at v and +R_v at the parent, coordinate by
   coordinate. Demands now cancel at all non-root free labels. A component
   without anchors has total force zero: every local force transfers
   between labels of that component. So a free root also balances.
4. Use nonnegative coefficient |R_{v,k}|/c_e for the signed complete
   witness on edge e and coordinate k. Add these witnesses to p and
   divide by one plus the sum of their coefficients. This turns the
   signed force adjustment into a convex mixture of **valid complete
   certificates**, with exact free-site balance. No cone projection,
   optimization solver, or rounded cancellation enters verification.

For any finite fixed support forest and coefficient choices, the
unnormalized correction mass τ satisfies
τ ≤ Σ_e Σ_k |R_{v,k}| / min_e c_e. In particular it goes to zero
whenever the free residual goes to zero. At most 1+2(s−c) complete
certificates are used for s labels and c support components.
The numerical loss is not bounded by the residual in machine float;
the code reports the exact work of the resulting normalized mixture.
With a poor primal reference or tiny c_e it can be much weaker than
the best proof. For these fixtures, the 256-step log grid is fixed and
the #98 verifier may reject proofs beyond its arithmetic budget.

## Independently recomputed upper witness

The packet gives a rational candidate. The point checker matches anchors,
requires distinct labeled points, and validates support edges before it
scores the candidate. A rational monotone-chain hull computes the exact
perimeter topology. For a squared length s≥0 and precision b, integer
square root determines floor(2^b √s) exactly by first flooring 2^(2b)s.
A non-square gets the next dyadic endpoint; a true square on the grid
keeps it. Sum the upper lengths and divide the perimeter by two
(including both traversals of a segment).

The positive-scale block perspective is monotone in each height and
the scale because of its nonnegative entropy representation (#98).
Substitute the upper scale t and heights h_j, put M=max h_j, and
evaluate M + t log₂(Σ m_j exp₂((h_j−M)/t)) outward. The shifted
sum is at least one, so only nonnegative logarithms are needed. For
ln(y), 1≤y≤2, let z=(y−1)/(y+1). The positive odd-power series
has remainder ≤ 2 z^(2n+1)/((2n+1)(1−z²)) after n terms.
Reduce other arguments by exact powers of two and divide by a
directed interval for ln 2. For exp₂, separate the integral power
of two and apply the positive exponential Taylor series to a rational
upper natural exponent in [0,1]. After degree n its tail is at most
the next term divided by 1−x/(n+2), by the geometric estimate on term
ratios. Round upwards on the declared dyadic grid. If the shifted
exponent is less than −b, the bounded tail is replaced by 2^−b, not
zero. A scale of zero is evaluated by maximum. Log and exponential
arithmetic in this path never calls platform transcendental functions.

This is a numerical proof for reported coordinates, not claim that the
rounded coordinate proposal is exact geometry in some other API. Given
a consumer graph and anchors, match them against the proof packet
before use. The fixture reader is a research interchange format, not a
hardened untrusted-input or stable serialization interface.

## Convergence: conditional practical path, unconditional density

If admissible rational proposals X_n approach a differentiable scalar
minimizer X*, and their draft support forces p_n satisfy
H(X_n)−p_n·X_n → 0, exact repair makes the lower bounds converge to
H(X*). Indeed the checked force body K is compact. Every cluster
point of p_n lies in the support face at X* by continuity and the
support gap assumption. This face is a singleton at a differentiable
point and its free coordinates vanish by affine first-order optimality.
The repair mass tends to zero, its normalization perturbs the force by
o(1), and balanced forces evaluate to their anchor work. With upper
precision tending to infinity the independent rational intervals also
converge, by the explicit tails, continuity and finite DAG size.

One way to meet the support-gap assumption is to increase probability
precision, log precision and arc endpoint precision, with Gibbs
approximations accurate enough for the current placement. That is a
condition, not a guarantee of the fixed binary64 search or fixed budgets
in this executable. At a nonsmooth limit, the conclusion also follows
if the draft forces converge to a member of the support face with
zero free coordinates, but an arbitrary limiting selection need
not balance. The collision fixture deliberately uses an inward tie
direction. A general fallback exists in principle: dovetail over rational
admissible coordinates, rational arc/flow certificates and budgets. #98
proves balanced rational certificate density, and rational distinct
placements are dense in the affine slice when anchors are distinct.
The resulting extrema of certified bounds converge in this unlimited
enumeration, but no runtime or finite certificate size is guaranteed.
The fallback is not implemented.

## Reproduce

From the repository root, fetch the exact independent #98 checker:

    git fetch origin research/geometric-optimization
    git show 5b3a44df7bd17be503568383c237278bc04f98f6:experiments/anchored-placement-dual/check.py > /tmp/adelica-anchored-reference.py
    python3 experiments/placement-optimization/check.py --reference /tmp/adelica-anchored-reference.py

The existing #98 checker validates the proposed lower components.
The independent upper evaluator reruns from a rational point without
access to the proposal search. Add `--json hard` to emit a proof
packet, then invoke a separate checker with `--verify --bits 36`
and that packet on standard input. For the other packets use
`--bits 44`. Export does not require the #107 compiler branch;
compatibility with the production verifier's bounded rational
denominators has not been established.

Measured on Linux x86_64, Python 3.12.16; decimal endpoints below
are rounded outwards, not point estimates:

| Fixture | Certified range | Meaning |
|---|---:|---|
| Two wires with asymmetry | [22, 22] | Candidate B=(6,0) attains it; uniqueness uses the #98 analytic proof. |
| Colliding scalar optimum | [16, 16.000000002583] | Lower 16 comes from a scalar dual trial; upper uses distinct B=(32767/4096,0). The distinct-site infimum equals 16 but is not attained, by #98's proof and the admissible sequence. |
| Six labels, two free sites, noncollinear anchors, nested and shared blocks | [138.383321600467, 138.489712684780] | Original draft fails exact balance. Four signed repairs plus its draft verify a global lower bound, but the positive gap does not prove optimality of the heuristic placement. |

The hard case uses multiple counted blocks, one reached by two paths,
and two free labels with separately verified x/y balance. The smoke
run took under a second, not a benchmark of convergence or of the Rust
verifier. The suite also compares 144 elementary upper/lower function
bounds and 24 planar upper bounds against independent 80-digit Decimal
controls. Exact packet round trips reproduce each pair of bounds,
and negative controls reject a moved anchor, collided upper point,
and unbalanced lower proof.

[95]: https://github.com/uberfap/adelica/issues/95
[98]: https://github.com/uberfap/adelica/pull/98
[100]: https://github.com/uberfap/adelica/issues/100
[107]: https://github.com/uberfap/adelica/pull/107
