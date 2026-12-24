# Exact weight enumerators of binary and ternary linear codes

This reproducible coding-theory application uses the existing
**tensor-geometry 0.14.0** linear-code trellis, sparse matrix network and
bounded wide-rational APIs. It does not add a core algorithm, dependency or
decoder. The example is in the development checkout, not in the published
0.14.0 archive.

For a prime alphabet q, a linear code C of length n and dimension k, define

```text
A_C(z) = Σ_{c∈C} z^wt(c) = Σ_{w=0}^n A_w z^w.
```

Here wt is Hamming weight (the number of nonzero coordinates). A_w counts
distinct words, not generator messages; A_0=1 and Σ A_w=q^k. For a nonzero
linear code the smallest positive w with A_w>0 is its minimum distance.
For the zero code this minimum is undefined. These statements concern
the presented code only and do not give a new bound for any open
optimal-code parameter.

## Two exact routes without materializing words

The fixed-order trellis from `LinearCode::trellis` has designated first and
last state 0 and exactly one path for each codeword. Each edge has a from-state,
alphabet symbol and to-state. If D_i(s,w) is the number of paths reaching
state s after reading i symbols with weight w, then

```text
D_0(0,0)=1,
D_{i+1}(s', w+[a≠0]) += D_i(s,w)
   for each edge (s,a,s') in layer i,
A_w = D_n(0,w).
```

Induction over the layers proves this recurrence: extending a path adds
exactly one symbol, increases weight by one if the symbol is nonzero, and
creates exactly one longer path. A path has a unique previous edge and
weight. The example computes the counts with checked u128 addition in
two successive bounded state/weight tables. It also checks the total
against the code's factored support q^k.

A second route expresses the recurrence as a closed chain of sparse
transfer matrices, without performing the path-count recurrence when
constructing the matrices. At boundary i combine (state, weight) into the
index s(i+1)+w, where the stored state count is S_i and the ambient index
extent is S_i(i+1). For each transition (s,a,s') and each w∈{0,…,i}, add one
to the sparse entry

```text
M_i[s(i+1)+w, s'(i+2)+w+[a≠0]] .
```

Distinct alphabet symbols giving the same weighted-state transition must
be summed, not deduplicated. For instance, the free ternary one-symbol
code gives the row [1,2], not [1,1]. Multiplying the M_i in their natural
chain order sums exactly over all intermediate states and weights.
Because S_0=S_n=1, the result has shape 1×(n+1), the required full weight
enumerator. The example constructs distinct boundary labels, checks the
explicit left-to-right schedule, and executes the stored sparse matrices
using the ordinary sparse network executor. It does not contract an open
symbol tensor of ambient volume q^n. The construction permits repeated
symbol transitions and handles a one-factor network.

The transfer route is deliberately subject to a cumulative preflight cap
on Σ_i(i+1)|E_i| before constructing its factors; large trellises may fit the
path route but not the transfer route. No failure is treated as an answer.

## Independent validation

The standard-library Python oracle is independent of trellis construction
and tensor arithmetic. It enumerates distinct generator images for small
codes; for the binary Hamming code it additionally imposes the independent
binary parity constraints on all 2^7 words. For the large direct sum it uses
a product-polynomial identity instead of enumerating messages.

It checks the complete reported state and transition profiles by incremental
column elimination on the supplied generators. Let P_i consist of coordinates
before boundary i in the requested order, F_i its complement, and r(S) be the
rank of the columns in S over F_q. The code dimensions supported entirely
on P_i and F_i are k−r(F_i) and k−r(P_i), respectively. Quotienting the code
by those two supported subcodes leaves a state space of dimension
r(P_i)+r(F_i)−k. Thus a minimal fixed-order trellis has
S_i=q^(r(P_i)+r(F_i)−k) states at boundary i. For transition layer i the
corresponding supported subcodes lie strictly before or after its coordinate,
so the transition count is q^(r(P_{i+1})+r(F_i)−k). These formulas are checked
for every reported boundary and layer; the oracle never reimplements the
crate's minimal-span reduction.

The oracle separately checks orthogonality and dimension of binary Hamming/
simplex, extended binary Hamming (self-dual), the two Reed–Muller codes,
and the ternary Hamming code (self-dual). Substituting x+(q−1)y and x−y
into the homogeneous primal enumerator and dividing by |C| gives the dual
enumerator. Expanding this identity with integer binomial coefficients
verifies the entire dual distributions in both directions. The oracle
rejects missing routes, altered counts or profiles, invalid stated caps,
and failures inconsistent with its exact profile or histogram.

## Reference codes and outcomes

The structured examples are defined directly by the checked generator
constructions in the example and independent oracle.

| Fixture | q | [n,k,d] | Codewords |
| --- | ---: | --- | ---: |
| Zero subspace | 2 | [4,0,–] | 1 |
| Free single symbol | 3 | [1,1,1] | 3 |
| Repetition with redundant generators | 3 | [4,1,4] | 3 |
| Binary Hamming | 2 | [7,4,3] | 16 |
| Binary simplex | 2 | [7,3,4] | 8 |
| Extended binary Hamming | 2 | [8,4,4] | 16 |
| First-order Reed–Muller (four variables) | 2 | [16,5,8] | 32 |
| Second-order Reed–Muller (four variables) | 2 | [16,11,4] | 2,048 |
| Ternary Hamming | 3 | [4,2,3] | 9 |
| Three independent ternary Hamming blocks | 3 | [12,6,3] | 729 |
| Shortened quasi-cyclic construction | 3 | [29,9,13] | 19,683 |
| Twenty-five ternary Hamming blocks | 3 | [100,50,3] | 717,897,987,691,852,588,770,249 |

### Reproducing a published [29,9,13] baseline

The [public code table](https://www.codetables.de/BKLC/BKLC.php?q=3&n=29&k=9)
maintained by Markus Grassl lists a length-30, dimension-10 degree-three
quasi-cyclic construction credited to T. A. Gulliver, shortened at
coordinate 30. The generator consists of all ten right cyclic shifts of
three blocks; ascending-degree coefficients are
`1120020022`, `1212221012`, `1122111200`. The Rust example eliminates the
final coordinate and removes one pivot row. The independent Python oracle
instead enumerates all 3^10 parent messages by cyclic convolution, keeps
those with the last coordinate zero, and drops that coordinate; it finds
exactly 19,683 distinct words. Both tested trellis orders give the same
distribution as independent enumeration:

| Weight | Count | Weight | Count |
| ---: | ---: | ---: | ---: |
| 0 | 1 | 21 | 2,622 |
| 13 | 266 | 22 | 1,768 |
| 14 | 448 | 23 | 1,112 |
| 15 | 740 | 24 | 538 |
| 16 | 1,212 | 25 | 282 |
| 17 | 1,776 | 26 | 78 |
| 18 | 2,654 | 27 | 6 |
| 19 | 2,950 | 28 | 2 |
| 20 | 3,228 | | |

All omitted coefficients are zero. This reproduces the known lower-bound
construction, not a [29,9,14] code, a novel code or a nonexistence proof.
Both exact trellis path runs execute; direct transfer factor construction
would require 4,133,385 candidate entries before deduplication, exceeding
the chosen example cap of 250,000, so that route is explicitly skipped.

### Wide exact coefficients and fixed-order sensitivity

The ternary [4,2,3] Hamming code here has enumerator 1+8z³. Independent
blocks multiply enumerators because their Hamming weights add. Twenty-five
blocks have enumerator (1+8z³)^25, whose largest coefficient at weight 69 is
177,088,743,107,611,695,513,600, well beyond signed i64. Its natural block
order has just nine peak trellis states, 600 total transitions and a
maximum individual path table of 891 cells. The signed transfer execution
fails with the checked ArithmeticOverflow error (no narrowed answer).
The wide-rational sparse executor admits the same transfer schedule and
independently agrees with checked-u128 path counting and the exact binomial
formula; its result has denominator one for every nonzero coefficient.

Interleaving the first coordinates of all blocks, then all second
coordinates, and so on, leaves enormous simultaneous active support. The
factored state profile reports a peak of 3^50, even though no state table is
allocated. Trellis materialization rejects the first boundary with more
than 20,000 states (boundary 10, exactly 3^10=59,049), before enumerating
transitions. The smaller three-block example's interleaved path is admitted,
providing a measured order-sensitivity control. These are fixed-order
results, not an optimal coordinate ordering algorithm.

## Reproduce the benchmark

```sh
cargo run --locked --release --example code_weight_enumerator -- --repeat 5 > weights.tsv
python tools/code_weight_enumerator_oracle.py weights.tsv
cargo test --locked --release --example code_weight_enumerator
```

The [raw five-repeat sample](code-weight-enumerator-sample.tsv) used Linux
x86_64 Rust 1.85.0 release mode, source base
`5ef9e54c486f4c27ded9767ee58fcedf06bd269b` plus this example. The independent
oracle checked 75 exact trellis profiles, 185 full histograms, 15 explicit
skips, ten expected checked failures, and four MacWilliams dual pairs.
The skips are the wide direct enumeration and the two excessive public-code
transfer-factor routes; the failures are wide signed overflow and wide
interleaved trellis admission. Counters were deterministic across repeats. A separate clean Rust 1.85
registry consumer using the exact published 0.14.0 package also passed all
three example tests, 15 profiles and 37 complete histograms.

| Fixture / order | Peak states | Total transitions | Nonzero path updates | Actual transfer products | Transfer ambient peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| Binary Hamming, natural | 8 | 36 | 62 | 60 | 960 |
| Reed–Muller second order, natural | 16 | 252 | 708 | 706 | 33,792 |
| Three ternary blocks, natural | 9 | 72 | 147 | 144 | 3,564 |
| Three ternary blocks, interleaved | 729 | 2,184 | 2,368 | 2,365 | 9,920,232 |
| Shortened [29,9,13], natural | 19,683 | 275,559 | 306,590 | skipped | — |
| Shortened [29,9,13], interleaved | 19,683 | 275,559 | 305,822 | skipped | — |
| 25 ternary blocks, natural | 9 | 600 | 7,825 | 7,822 (wide) | 267,300 |
| 25 ternary blocks, interleaved | 3^50 | 3·(3^50−1) | rejected | rejected | — |

Actual products count matched stored coefficient pairs in the checked
contractions, not dense-model multiplications. Path updates count the
nonzero prefix entries extended along transitions. The transfer ambient
peak is the size of one largest tensor including factors, not allocated
memory. The two counts need not coincide: transfer matrices aggregate
symbol multiplicities, and the first factor is not itself a contraction
join. The raw sample also gives charged work, requested bytes and wide
integer execution accounting; the large natural-order wide execution
charged 718,621 logical execution credits and 1,897,756 requested tensor
bytes, plus 438,700 integer arithmetic credits and 736,688 arithmetic bytes
for the contraction call (not conversion/formatting).

Illustrative local median measured times (microseconds):

| Fixture / order | Direct image | Trellis build | Path count | Transfer setup | Transfer execution |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reed–Muller second order, natural | 1,340 | 16 | 6 | 137 | 59 |
| Three ternary blocks, natural | 209 | 3 | 9 | 27 | 18 |
| Three ternary blocks, interleaved | same image | 138 | 30 | 1,231 | 222 |
| Shortened [29,9,13], natural | 16,864 | 26,864 | 18,654 | skipped | skipped |
| Shortened [29,9,13], interleaved | same image | 28,325 | 19,188 | skipped | skipped |
| 25 ternary blocks, natural | skipped | 71 | 66 | 1,950 | 14,980 (wide) |

The image enumeration uses a straightforward deduplicating set, not an
optimized coding-theory kernel. Direct enumeration is performed once per
fixture; profile timing is separate; code construction, table printing
and final oracle evaluation are excluded. Wide route timing includes
converting to wide rational coefficients and formatting its returned
integers; its execution counters exclude those stages. Times are local
measurements rather than promises of a universal speedup. The public
quasi-cyclic example is notably faster to enumerate directly in this
implementation, even though the direct-sum examples benefit strongly
from a good trellis order.

## Limits

Only these built-in binary/ternary fixtures are admitted; there is no
untrusted input parser. The direct message cap is 100,000, path-table
cap is 1,000,000 cells per boundary, and path term cap (including
zero prefixes) is 20,000,000. The checked trellis admits at most 20,000
states per boundary, 400,000 total states and 1,000,000 transitions.
Sparse transfer setup admits at most 250,000 transition/weight terms before
deduplication and uses n≤100 rank-two factors. Ordinary tensor calls
independently cap entry buffers, work and requested allocation bytes.
The wide route uses bounded 32-limb integer arithmetic, and this example
converts the final exact counts to u128. These are explicit bounded workload
caps, not a resident memory guarantee or a general arbitrary-size weight
enumerator. The existing public library, planner defaults and release
metadata remain unchanged.
