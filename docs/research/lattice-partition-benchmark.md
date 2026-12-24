# Exact lattice partition functions and graph colorings

This application case study uses the **tensor-geometry 0.14.0** public APIs:
sparse labeled tensor networks, checked shape/schedule replay, support-aware
planning, full-width prime fields, bounded integer CRT and wide rational
network execution. No new core algorithm or dependency. The example is in
the development source checkout, not the already-published 0.14.0 archive.

```sh
cargo run --locked --release --example lattice_partition > partition.tsv
python tools/lattice_partition_oracle.py partition.tsv
cargo test --locked --example lattice_partition
```

## Model and exact encoding

For an undirected graph G=(V,E), positive integer q, and nonnegative integer
edge weights a (equal spins), b (different spins), evaluate the finite spin sum

`Z_G(q,a,b) = Σ_{s:V→{0,…,q−1}} ∏_{uv∈E} w(s(u),s(v))`,

where w(i,j)=a when i=j and b otherwise. This is a finite Potts-type
partition function (see R. B. Potts,
[*Some generalized order-disorder transformations*](https://doi.org/10.1017/S0305004100027419),
1952). With (a,b)=(0,1), the sum counts proper q-colorings.
With q=2 and (a,b)=(2,1) it is a weighted two-state, zero-field spin model.
No thermodynamic-limit or physical temperature claim is made.

Use a distinct label for each endpoint of every edge, of cardinality q.
The tensor at vertex v is the sparse copy tensor on its incident half-edges:
one entry of value one for each assignment where all its legs equal a common
spin, and zero otherwise. For an isolated vertex use scalar q (not q duplicate
empty coordinates). The rank-two tensor on each edge has entries w(i,j).
Every half-edge label joins exactly one vertex and one edge tensor and is
summed once. For every non-isolated vertex, a nonzero assignment of the copy
tensor specifies one spin. Thus each surviving assignment to all labels
corresponds to one global spin assignment, with weight exactly the product of
the edge interaction entries; the scalar contractions of isolated vertices
multiply by q. The closed contraction is precisely Z.

The fixtures are rectangular square-lattice graphs with free boundaries.
An explicit row-major strip schedule grows the processed set one vertex at a
time, then absorbs outgoing edge tensors. After each step, the live labels of
the accumulated component represent edges crossing the processed/unprocessed
frontier. Contracting a new vertex consumes the incoming frontier labels,
and absorbing an outgoing edge factor replaces that vertex endpoint with
the future endpoint. At most width+1 edges cross such a row-major cut; the
dense shape volume of this sequential strip schedule is at most
q^(width+1), including original factors. This is a bound for this schedule
on these rectangular lattices, not an optimality certificate for general
contraction planning.

Two other schedules are evaluated for each small instance: the existing
dimension-only greedy planner and the existing conservative support-aware
heuristic. Every selected schedule is validated by the executor. The actual
number of nonzero products is measured by the sparse execution kernel; dense
multiplication counts and maximum single-tensor ambient volume are only shape
statistics. The support heuristic may help, do nothing, or choose a worse
order. It can also return a typed resource failure; a failure is reported
rather than substituting a hidden order.

## Independent count oracle

The accompanying standard-library Python oracle enumerates only a single
row's possible spin strings, not full global assignments and not the tensor
contraction schedule. For a row state t, let H(t) be the product of its
horizontal interaction weights. Let V(s,t) be the product of vertical
weights between aligned states. Start with D(t)=H(t) for the first row and
repeat

`D_new(t) = H(t) Σ_s D(s) V(s,t)`.

Summing the last row gives the exact integer partition function, using
Python integers without a machine-width cap. The oracle checks every emitted
count for every successful route, both residues in the wide case, the CRT
bound and reconstruction, and stability of all logical work/size counters
across repeated measurements.

| Fixture | Width × height | q | (a,b) | Exact Z |
| --- | --- | ---: | --- | ---: |
| Isolated vertex | 1×1 | 3 | (0,1) | 3 |
| Four-vertex path | 1×4 | 3 | (0,1) | 24 |
| Square cycle | 2×2 | 3 | (0,1) | 18 |
| Grid | 3×4 | 3 | (0,1) | 1,122 |
| Grid | 4×6 | 3 | (0,1) | 379,602 |
| Grid | 5×6 | 3 | (0,1) | 6,204,438 |
| Weighted small | 3×4 | 2 | (2,1) | 4,387,122 |
| Zero interactions | 2×2 | 2 | (0,0) | 0 |
| Weighted wide | 5×8 | 2 | (2,1) | 1,049,257,364,108,748,551,093,826 |

The path value is independently q(q−1)³; the four-cycle value is
(q−1)⁴+(q−1). The larger values are independently checked by the transfer
oracle. These are finite reference fixtures, not a claim of new counts.

## Certified reconstruction of the wide integer

The 5×8 weighted fixture has V=40 vertices and E=67 edges. There are exactly
2^40 assignments, each weighted by a product of 67 numbers in {1,2}.
Consequently 0 ≤ Z ≤ B=2^107. Integer sparse contraction on the standard
signed-i64 path returns a typed arithmetic-overflow error rather than a
narrowed answer.

For the same checked strip schedule, contract the two reductions modulo
p₁=18446744073709551557 and p₂=18446744073709551533. Both are validated
distinct prime fields. The exact product M=p₁p₂ is strictly greater than
2B, so if Z and Z′ both lie in [−B,B] and agree modulo both primes, their
difference is divisible by M but has magnitude smaller than M. Hence they
are equal. The CRT routine verifies this strict threshold, reconstructs the
unique signed bounded value, and replays its exact residues. The example
checks that the value is positive and larger than i64::MAX. An insufficient
one-prime reconstruction is rejected. A separate direct wide-rational
network over canonical exact integers as fractions independently returns
the same numerator and denominator one; the transfer oracle separately
confirms the finite count and both residues. This is not a claim that two
primes suffice for arbitrary lattices or coefficients.

## Reproducible benchmark

```sh
cargo run --locked --release --example lattice_partition -- --repeat 5 > partition-bench.tsv
python tools/lattice_partition_oracle.py partition-bench.tsv
```

The sample [raw measurements](lattice-partition-sample.tsv) were collected
locally on Linux x86_64, Rust 1.85.0 release mode, on source base
`e9f4ef7501169edb7b4886ce6acf9c7e517b6ee4` with this example. The example
reports actual matched products, cumulative execution work and requested
bytes, verified dense-model multiplication/peak counts, planning
time and contraction time. For the wide routes the one strip plan is reused;
its recorded planning time is not an additional plan per field. The prime
row below aggregates both field contractions, rather than a full CRT run.
Timings
exclude input construction/conversion, CRT reconstruction and scalar
formatting, and so are **not** end-to-end speedup estimates. The direct wide
rational result reports separately the integer work/bytes for its execution.

| Fixture | Route | Actual products | Execution work | Dense peak entries | Median plan / contraction (µs) |
| --- | --- | ---: | ---: | ---: | ---: |
| grid3x4 | strip | 1,191 | 31,962 | 81 | 16 / 72 |
| grid3x4 | dimension | 681 | 18,503 | 81 | 122 / 55 |
| grid3x4 | support | 534 | 14,770 | 243 | 145 / 45 |
| grid4x6 | strip | 8,643 | 255,861 | 243 | 39 / 373 |
| grid4x6 | dimension | 2,034 | 55,427 | 243 | 918 / 159 |
| grid4x6 | support | 365,850 | 13,099,595 | 177,147 | 1104 / 22117 |
| grid5x6 | strip | 32,781 | 1,055,438 | 729 | 54 / 1356 |
| grid5x6 | dimension | 6,222 | 160,834 | 729 | 1789 / 346 |
| grid5x6 | support | 52,638 | 1,486,525 | 6,561 | 2165 / 2222 |
| weighted_wide | prime_strip | 6,438 | 177,010 | 64 | 60 / 299 |
| weighted_wide | wide_rational_strip | 6,438 | 195,138 | 64 | 60 / 4686 |

All three planners agree on the exact signed counts on these fixtures,
but support-first is not uniformly beneficial. In the 3×4 grid it emits
fewer matched products than dimension-first; in the 4×6 grid it emits far
more. The conservative intermediate support model may overestimate overlap
or miss the best contraction structure; it does not promise optimality.
This is a concrete workload for future planner evaluation, without changing
production defaults. See the [subsequent shape-capped planning comparison](sparse-shape-planning.md)
for a tighter intermediate join bound, an explicit shape cap, a concrete
greedy failure, and additional workload controls.

## Limits

The application accepts only its bounded built-in lattice domain:
width 1–5, height 1–8, q in 2–3, integer weights 0–2, at most seven
benchmark repetitions. It is not a general graph or spin-model parser.
The explicit topology limits are 128 tensors, 256 labels and 12,000,000
logical planning work units. Execution and the optional support pass
each admit 32 axes, 1,000,000 entries per buffer, 64 MiB cumulative
requested allocation bytes and 50,000,000 logical work units.
Wide coefficient/reconstruction arithmetic uses a separate shared
32-limb, 100,000,000-work-unit and 64 MiB cumulative allocation budget.
No output is returned on a failed contraction or insufficient congruence
bound. These are logical resource caps, not peak memory or wall-clock
guarantees. The raw sample compares finite workloads on one machine;
a different graph, ordering, field or resource budget may behave differently.
