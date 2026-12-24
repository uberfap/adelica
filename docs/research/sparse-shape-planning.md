# Shape-capped sparse contraction planning

The [lattice partition case study](lattice-partition-benchmark.md) found a
concrete weakness in the released support-aware planner: on a 4×6
three-coloring lattice it emitted 365,850 matched pairs, versus just 2,034
for dimension-first planning. This development experiment delivers a separate
opt-in function, `plan_sparsity_aware_network_with_shape_cap`, with tighter
conservative join estimates and an explicit ambient shape cap. Existing
`plan_tensor_network`, `plan_sparsity_aware_network` and executor defaults are
unchanged. This new API is not part of the published 0.14.0 archive.

## What the estimate proves

For a pair of operands, let s be the product of the cardinalities of all
their shared labels, a and b the products of their respective private
(nonshared) label cardinalities, and L and R upper bounds on their numbers
of stored entries. Their ambient volumes are as and bs; the output volume
is ab. A private or shared empty label set has volume one.

An exact sparse join emits one product per matching pair of stored
coefficients. The original upper bound is LR. Fixing a left entry fixes every
shared coordinate. Since canonical COO coordinates do not repeat, there are
at most b possible matching right entries, one for each assignment of the
right private labels. Conversely a fixed right entry can match at most a
left entries. Thus a valid tighter bound is

```text
J ≤ min(LR, Lb, Ra).
```

The two private-axis products are each bounded by the checked dense
multiplication count abs because L≤as and R≤bs. Saturating LR at u128::MAX
preserves the upper bound when the dense count fits u128. No approximation
of coefficient values or support overlap is involved. For two original
inputs the planner still computes their exact matching-product count using
the existing projected-key grouping algorithm. For an unevaluated
intermediate, the number of stored output entries is no greater than the
join count or its ambient volume; the next support upper bound is therefore
min(J, ab). Starting from the exact input support sizes, induction shows
these bounds hold at every step, including cancellations, all-zero inputs,
multiple shared labels, scalar tensors and outer products.

The opt-in heuristic rejects an input exceeding the cap, skips candidate
output volumes exceeding the cap or representable usize shape, then uses
the original shared-label preference and deterministic ordering by
(join upper bound, resulting support bound, ambient volume, tensor IDs).
It retains the original separate logical work/storage limits. The cap adds
no new array proportional to ambient volume. A successful plan obeys the
cap for *each* input, intermediate and output. It does **not** imply a bound
on resident allocation, cumulative execution work, arithmetic overflow or
the join buffer, all of which retain independent executor checks.

## Practical admission

A reasonable starting point when the dense-model dimension schedule fits
your problem is to keep that checked schedule, then try the tighter support
plan without allowing a larger single-tensor ambient volume. Here is the
pattern for an already validated labeled signed sparse network:

```rust
use tensor_geometry::network_plan::{
    SparsityAwarePlanningError, SparsityAwarePlanningLimits,
    plan_sparsity_aware_network_with_shape_cap, plan_tensor_network,
};
// indices: &[NetworkIndex], inputs: &[LabeledSparseTensor<'_>]
let limits = SparsityAwarePlanningLimits::default();
let labels: Vec<_> = inputs.iter().map(|operand| operand.labels).collect();
let dimension = plan_tensor_network(indices, &labels, limits.topology)?;
let cap = dimension.cost.peak_tensor_entries;
let alternative =
    plan_sparsity_aware_network_with_shape_cap(indices, inputs, cap, limits);
match alternative {
    Ok(report) => {
        // Both candidate schedules are available. Choose explicitly and
        // apply the ordinary sparse execution admission limits.
        assert!(report.plan.cost.peak_tensor_entries <= cap);
    }
    Err(SparsityAwarePlanningError::ShapeCapExhausted { .. }) => {
        // The support-guided greedy path got stuck. The original dimension
        // schedule is still available, subject to execution admission.
    }
    Err(other) => return Err(other.into()),
}
```

This snippet illustrates policy, not an automatic fallback. For a known
application-specific cap, pass that directly instead of calculating the
dimension route. Pass u128::MAX to test only the tighter private-axis
estimates. Even when a dimension schedule fits the cap, another greedy path
may dead-end. The error `ShapeCapExhausted` does not prove that no admissible
schedule exists; no partial plan is returned. The 5×6 lattice below is a real
example of this. The `InputShapeCap` error instead identifies an input above
the cap, which no pair ordering can fix. Topology, shape representability,
support-accounting and work-limit errors remain distinct. No default
ordering or admission behavior is changed.

## Reproduce

From the development source checkout:

```sh
cargo run --locked --release --example lattice_partition -- --compare-shape-plans --repeat 5 > planner.tsv
python tools/lattice_partition_oracle.py planner.tsv --compare-shape-plans
cargo test --locked --release --test shape_capped_network -- --nocapture
```

The existing three-route and wide CRT demonstration still runs unchanged
without the comparison flag. The independent Python row-transfer oracle
checks every output, residue, CRT threshold, cap relative to the measured
dimension peak and logical counter stability across repetitions. The signed
wide overflow remains expected.

The [raw five-repeat sample](sparse-shape-planning-sample.tsv) is from a Linux
x86_64 Rust 1.85.0 release build, source base
`7c9b01db49f78a8fe3468ae296d0cd38922b27cd` with this feature. All 45 exact
partition values, 210 successful route outputs and ten explicit failures
passed the independent oracle. The ten failures are five expected wide
signed arithmetic overflows and five shape-cap exhaustion reports on the
5×6 support-greedy path. Metrics below are actual matched products, charged
execution work, maximum single-tensor ambient entries, and median local
plan / numerical contraction times in microseconds. The capped route
includes computing a fresh dimension plan to obtain its cap. All timings
exclude constructing inputs and wide scalar formatting; they are not
end-to-end or cross-machine speed guarantees.

| Fixture | Plan | Actual products | Execution work | Ambient peak | Local plan / execute (µs) |
| --- | --- | ---: | ---: | ---: | ---: |
| 3×4 coloring | Dimension | 681 | 18,503 | 81 | 145 / 56 |
| 3×4 coloring | Original support | 534 | 14,770 | 243 | 145 / 45 |
| 3×4 coloring | Private axes | 546 | 14,993 | 243 | 148 / 45 |
| 3×4 coloring | Shape capped | 690 | 18,746 | 81 | 249 / 50 |
| 4×6 coloring | Dimension | 2,034 | 55,427 | 243 | 853 / 151 |
| 4×6 coloring | Original support | 365,850 | 13,099,595 | 177,147 | 1166 / 21724 |
| 4×6 coloring | Private axes | 6,330 | 166,735 | 2,187 | 1221 / 340 |
| 4×6 coloring | Shape capped | 2,334 | 61,455 | 243 | 2149 / 171 |
| 5×6 coloring | Dimension | 6,222 | 160,834 | 729 | 1876 / 391 |
| 5×6 coloring | Original support | 52,638 | 1,486,525 | 6,561 | 2295 / 2368 |
| 5×6 coloring | Private axes | 11,628 | 352,368 | 2,187 | 2367 / 595 |
| 5×6 coloring | Shape capped | Exhausted | — | cap 729 | — |
| 3×4 weighted | Dimension | 284 | 8,755 | 16 | 117 / 36 |
| 3×4 weighted | Original support | 320 | 9,577 | 32 | 140 / 36 |
| 3×4 weighted | Private axes | 328 | 9,665 | 32 | 162 / 35 |
| 3×4 weighted | Shape capped | 328 | 9,571 | 16 | 270 / 33 |

On 4×6 the exact count remains 379,602 proper colorings (no
contraction-order optimality claim). The capped support plan reduces
matched products by a factor of about 156.7 relative to the original
support heuristic and ambient peak by a factor of 729. However, the
dimension heuristic still emits fewer products, uses less execution work,
and costs less to plan in this sample. On 3×4 the original uncapped support
heuristic is the work winner; enforcing the dimension cap removes that
advantage. For 5×6 the tightened uncapped route makes fewer products but
still loses to dimension-first; the capped route exhausts its greedy path
at step 71 although a feasible dimension schedule is known. The explicit
strip schedule remains the application-specific baseline in the raw sample.
There is no universally dominant strategy.

## Independent non-lattice controls

The separate Rust integration test enumerates every assignment of small
networks directly, with signed integer coefficients and no contractions
in its global oracle. It independently enumerates compatible coordinate
pairs in each reported step and checks exact input counts, intermediate
upper bounds and support bounds, then compares the final full tensor with
the global sum. It includes dense chains, empty joins, cancellations,
scalars and disconnected networks, and 160 seeded small networks over
multiple shared labels, varied physical axis order and extents 1–3. All 160
were admitted with the dimension-based cap in this corpus. Every admitted
schedule is independently shape-replayed and its actual sparse product
count checked. Representative exact observed product counts are:

| Fixture | Dimension | Original support | Private axes | Shape capped |
| --- | ---: | ---: | ---: | ---: |
| Known empty join | 16 | 0 | 0 | 0 |
| Cancellation-sensitive chain | 8 | 20 | 20 | 20 |
| Dense 4×4 matrix chain | 128 | 128 | 128 | 128 |
| Disconnected factors and scalar | 5 | 5 | 5 | 5 |

The cancellation fixture deliberately demonstrates that a better
structural bound cannot predict cancellation-dependent cost. Admission
tests check exact inclusive input/output caps, output-only cap exhaustion,
invalid binding, zero cap on a scalar, exact support work and byte limits,
one-credit / one-byte-short rejection, and topology work exhaustion. The
older support tests retain their precise default-order and budget expectations.
These are bounded regression and application results. They do not prove
global contraction optimality or unrestricted feasibility within a cap.
