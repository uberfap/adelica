# Anytime certified anchored placement proposals

Refs [#95][95], [#116][116] and [#98][98]. Isolated research only. No
Rust, workflow, package or release changes. Keep this experiment distinct
from the production lower verifier in [#107][107].

## Same optimization problem, sharper independent proofs

An anchored planar expression has independent shared-index diagonals,
nonnegative deterministic operations and common-placement disjoint blocks.
We use its exact spectral-height recurrence, not a purported evaluator for
arbitrary dense tensors. All labels, anchors and edges are fixed for a
run. The lower witness is valid globally on the affine anchor slice in
the continuous scalar extension. The upper witness is a **distinct,
rational placement** on that slice; it uses #116's directed rational
geometry and series evaluator. A collision used on the lower side is
not an admissible upper point.

For the six-label, two-free, nested/shared fixture from #116, on Linux
x86_64/Python 3.12.16 the final bracket is

    [138.489712683937633, 138.489712683942110] (rounded outwards)

with underlying rational gap approximately 4.4760254e−12. The previous
width approximately 0.106391 is about 2.3769e10 times larger. The new
upper point has an independently evaluated 90-digit score beginning
138.48971268394210992172897… . That checks a point, not the exact
unknown optimizer or equality with the lower endpoint.

| Stage | What changes | Certified gap |
|---|---|---:|
| 0 | Exact #116 point, policy and 1/256 log-proof grid | 0.106391 |
| 1 | Same point, tighter rational policy, angles and logs | 7.54147e−5 |
| 2 | One local proposal refinement | 3.82010e−5 |
| 3 | Tighten proof precision and approach stationarity | 3.82023e−8 |
| 4 | Further precision and proposal stages | 2.65399e−10 |
| 5 | Final default precision | 4.47603e−12 |

These are fixture results, not complexity or convergence-rate guarantees.
The default smoke experiment took about 0.3–0.4 seconds on the recorded
Linux host. Timings include search and verification, not only the
production verifier.

## Where the old gap came from

For one stage, write p for its draft force, L for its repaired, replayed
anchor bound, X for its admissible upper point and U for its proved upper
value. Insert the frozen-policy objective with its true entropy
coefficients, then the same objective with rational log underestimates.
This partitions U−L into policy/upper slack, log slack, local arc slack
and signed repair work p·X−L. For the middle terms the diagnostic uses
directed brackets for every length and logarithm, not approximate
subtraction. The last term is exactly rational and is not presumed
nonnegative in general. This decomposition belongs to a **stage pair**:
the anytime ledger may retain a better endpoint from another stage.

At stage 0 the log slack is about 0.0985466 and the signed repair work
about 0.00784442. Arc choices account for about 4.84e−9; the remaining
policy/upper term is about 1.91e−8. Simply refining the perimeter arc
mesh would therefore miss the dominant loss. Fixing proof precision
shifts the principal loss to residual repair until the reference moves
closer to stationary. At the final stage the log and repair
contributions are about 3.18e−12 and 1.30e−12, respectively.

## Proposal, verification and budgets

The proposer first tries numerical Gibbs policy selection and rational
support arcs at the #116 reference. A damped Newton **heuristic** with a
finite-difference model of the hull-gradient can propose later points.
It only searches the rational placements represented by its machine
coordinates; neither gradient quality nor local descent enters proof
validity. #116's rational support-forest transport corrects the free
residual exactly and produces one normalized convex mixture.

The new replay path independently evaluates the proposed lower packet.
It computes node reach, rational arc forces, all nonnegative mixture
weights, free-label force balance and rational anchor work. It checks a
new log-proof format: an integer log lower bound is verified by exact
power-of-two comparison. Otherwise, to prove b≤log₂(r), write b=k+x
with k integral and 0<x<1, and bound exp(x ln 2) **above** using a
positive Taylor polynomial plus its geometric-tail cap. The exact
rational ln 2 upper endpoint comes from the atanh series at 1/3 and
its geometric tail. This reverses the expensive huge-integer power
proof for finely gridded b, without trusting the proposer's log
interval implementation. A zero or nonclosing interval is never
treated as equality. The stage-0 result was also checked by the older
independent #98 integer-power verifier.

The ledger updates L only by max of replayed lower bounds and U only by
min of replayed upper bounds. The endpoint artifacts can arise from
different stages. Rejection cannot replace an incumbent; contradictory
accepted bounds are an explicit mathematical error. Termination is on
a nonnegative exact tolerance or stage budget; the experiment bounds
stages to six, limits proposed Newton steps, and caps proof topology,
arc counts, precision, exponent and rational sizes. These are operation
and representation caps for trusted fixtures, not a wall-clock limit,
untrusted JSON guarantee or production interoperability statement.

The outcome semantics are separate:

- **Attained:** a singleton accepted bracket and its admissible upper
  point. The asymmetry fixture still gives [22,22] at B=(6,0).
- **Tolerance met, attainment not proved:** positive gap no larger
  than the requested tolerance. This is the hard fixture's result.
- **Budget exhausted, unresolved:** positive gap not within tolerance
  (or no two-sided bracket); preserve whichever endpoints verified.
- **Known unattained distinct-site infimum:** a separate analytic
  conclusion, not inferred from a near-closed bracket. For the binary
  AB/BC example with multiplicities (1,2), #98 proves value 16 and
  equality only at B=C. The tested B=(32767/4096,0) remains admissible
  and has certified upper value below 16.000000002583, but the
  colliding point is rejected. The approach sequence and #98 proof,
  not a bracket endpoint comparison, establish nonattainment.

## Convergence conditions

An accepted ledger has nondecreasing L and nonincreasing U, each still
on the correct side of the global anchored infimum. This is an
unconditional anytime soundness statement, not unconditional contraction.
Suppose admissible proposed coordinates approach a scalar minimizer
X*, upper precision tends to infinity, and the proposed exact draft
forces become asymptotically support-tight. If H is differentiable at
X*, compactness of the force body then gives draft forces tending to the
unique supporting gradient there. Its free coordinates vanish at an
affine minimum. For any fixed positive-capacity support forest the
correction mass is bounded by a fixed multiple of the free residual,
so normalization changes anchor work by o(1). The independently verified
upper values then tend to H(X*) by continuity and the enclosure
precision. Thus the unlimited accepted-gap sequence tends to zero
under these conditions (provided the proof caps are enlarged enough).
At a nonsmooth limit it suffices to converge instead to a **balanced**
member of the support face, but the heuristic need not find one.
The fixed machine precision and fixed-stage budget here make no
promise of arbitrary tolerance or a convergent primal search.

## Reproduction and validation

From a checkout of this research branch, extract the two pinned
antecedent experiments. These exact refs are recorded so the replay
does not silently follow a changed draft:

    git fetch origin research/geometric-optimization research/placement-optimization
    tmp=$(mktemp -d)
    git archive 608022989903375722857d3878e2f519fe69d665 experiments/placement-optimization | tar -x -C "$tmp"
    git show 5b3a44df7bd17be503568383c237278bc04f98f6:experiments/anchored-placement-dual/check.py > "$tmp/reference.py"
    export PYTHONPATH="$tmp/experiments/placement-optimization"
    script=experiments/anytime-placement
    python3 "$script/anytime.py" --reference "$tmp/reference.py"
    python3 "$script/verify_experiment.py" "$tmp/reference.py" -v
    python3 "$script/anytime.py" --reference "$tmp/reference.py" --json > "$tmp/packet.json"
    python3 "$script/anytime.py" --reference "$tmp/reference.py" --replay < "$tmp/packet.json"

The tests compare exact stage-0 bounds with the prior verifier, verify
nonworsening accepted brackets and varied stopping semantics, check
the candidate upper against an independent 90-digit closed evaluation,
cross-check 96 exact-log tests with independent integer powers, and
reject altered logs, weights, unbalanced forces and a moved anchor.
The runtime packet is a small internal research interchange form.
Consumers must match a packet's graph/anchor claim with their intended
problem before treating the replay values as relevant.

[95]: https://github.com/uberfap/adelica/issues/95
[98]: https://github.com/uberfap/adelica/pull/98
[107]: https://github.com/uberfap/adelica/pull/107
[116]: https://github.com/uberfap/adelica/pull/116
