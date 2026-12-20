# Bounded exact sparse cycle rank

This is an isolated continuation of [#119](https://github.com/uberfap/adelica/pull/119),
on the released alpha.2 base 01d16d2da1133e2a38eacd528a268681d62e6f33.
The built-in exact sparse-rank implementation is unchanged from the
alpha.1 comparison base. No production API, version or release changes.

## Proof and scope

Build the bipartite graph of rows and columns, including edges only for
coefficients nonzero in the chosen field. After removing degree-one
pivots as in the original experiment, dispatch to the cycle method
only when a connected residual component has degree two at every
vertex. Sparse offsets are unique, so this is a simple even cycle,
not a multigraph.

Choose alternating row/column order around that cycle of length 2n.
Row i has coefficients a_i at column i and b_i at column i+1
modulo n. In a perfect matching, either choice at the first row
forces the subsequent choices around the entire cycle. Thus in this
order its two determinant terms are

    det = product(a_i) + (-1)^(n-1) * product(b_i).

The b matching is an n-cycle permutation, of sign (-1)^(n-1).
Deleting the last row and column leaves a triangular (n-1)-minor
with nonzero diagonal a_0, ..., a_(n-2). The rank is therefore exactly
n unless the two terms cancel, in which case it is exactly n-1.
Changing row or column order only changes the determinant by a sign,
not its zero status.

This also gives an exact path for field-live **pseudoforests**: each
connected component has at most one cycle. The fill-free leaf pivots
remain rank-preserving and cannot introduce graph edges. Any nonempty
residual component without leaves contains a cycle, so an original
unicyclic component either peels away entirely, or leaves only its
cycle. Tree appendages can either preserve or break the cycle
depending on which axes a forced pivot deletes. Unrecognized cores
continue through the existing bounded exact block backend. No
try-an-approximation or modular substitution follows a budget error.

## Field-specific arithmetic and admission

- In F₂ all live coefficients are one, so a recognized cycle loses one
  rank without a product traversal. Recognition itself still scans
  the support graph. In F₃ an alternating pass multiplies the two
  monomials modulo three. Negative i64 coefficients are reduced
  exactly.
- In ℚ use the two term signs, their dyadic valuations and rigorous
  bit-length intervals as early noncancellation witnesses. If the
  resulting odd factor pairs are equal, cancellation is proved
  without storing a product. For an undecided cancellation compare
  the remaining positive odd products exactly. Cancel a pair's
  ordinary common divisor first, then multiply into bounded u64
  limbs with u128 intermediates; there is no modular comparison.
- max_cycle_work is cumulative across all components and charges cycle
  pair processing, Euclidean gcd steps, visited product limbs and
  compared limbs. max_product_bits bounds each materialized product
  separately; max_analysis_bytes includes both product buffers. A
  bounded-out computation returns CycleWork or ProductBits, never
  n-1 as a guess. A shortcut that proves the answer does not need
  materialized-product budget. Graph scans remain subject to the
  explicit analysis entry/vertex/byte limits explained below.
- For a size-n recognized core, traversal takes O(n) plus adjacency
  scans over its field-live axes. The bounded rational fallback uses
  at most two ceil(B/64)-word product buffers for bit cap B, with
  O(n ceil(B/64)) limb updates in the worst case, plus gcd work.
  No dense elimination buffer is admitted on a certified cycle.

## Verification and targeted comparison

Twelve standalone test groups passed native Linux in debug and release
on Rust 1.85.0, with stable strict Clippy and warning-free docs. Six
hundred seeded arbitrary sparse fixtures (three fields, all three graph
strategies, and the built-in backend) plus 450 signed cycle-pattern
fixtures (three fields) use independent minor determinants, 8,550
rank assertions in total. Additional controls cover field-zero edges,
unicyclic cores that survive or break, large cycles without backend
cells, a chorded large cycle that still rejects, cumulative cycle
work, and a rational equal-product fixture wider than 128 bits that
succeeds with a 400-bit cap and rejects at 128 bits.

Synthetic Linux AMD EPYC 9V74, Rust 1.85.0 release; 15 interleaved,
order-rotated warmed samples per mode. Time includes rank scratch and
graph analysis, not tensor construction/flattening. The previous
graph path is #119-style peel plus components without the cycle
shortcut. A typed rejection is not a successful speed baseline.

| Input | Built-in alpha.2 | Previous graph path | Cycle dispatch |
|--|--:|--:|--:|
| 512×512 cycle, F₂ | 162 µs | 240 µs | 50 µs |
| 16,384×16,384 cycle, F₂ | rejects | rejects | 2.63 ms |
| 16,384×16,384 aligned cycle, ℚ | rejects | rejects | 2.90 ms |
| 512×512 permuted odd-weight cycle, ℚ | 2.375 ms | 2.453 ms | 97 µs |
| 512×512 chorded cycle, F₂ | 181 µs | 298 µs | 298 µs |

The large cycles return rank 16,383 with zero dense cells. The
odd-weight rational case compares 3,285-bit products with no dense
cells; it remains exactly rank 511. The chorded control routes to
the fallback safely and remains about 1.65× slower than built-in,
so these results do not establish that default-on analysis is always
desirable. No production dispatch decision is made here.

Standalone validation targets Linux and Windows via
.github/workflows/research-sparse-cycle.yml. The pinned checkout and
per-job working directory exercise the experiment itself, not just
the production tests.

---

# Earlier component and leaf research (#119)

Isolated research for #112. The baseline is the released adelica
0.4.0-alpha.1 commit 0aa0564e82ba4ba87a6cb28517790f2f40f999ca.
No source, API, package or release changes. This compares two graph
preprocessors against the public SparseMatrix::rank method with the
same explicit matrix and field. Both use the unmodified alpha.1 exact
backend for each residual block.

## What preserves rank

Use the bipartite graph on active rows and columns. An edge represents
a nonzero coefficient **in the chosen field**. For example, an even
integer is absent over F₂ but may be present over ℚ and F₃.

1. **Connected components.** Every nonzero is internal to one component,
   so independent row and column permutations yield a rectangular
   block-diagonal matrix, plus all-zero axes. For each block, its column
   span lives in a disjoint row coordinate space. Consequently the
   original rank is the sum of the component ranks.
2. **Fill-free leaf pivot.** Suppose a row has only one nonzero entry
   a at column c. For every other row, subtract its coefficient in
   column c divided by a times the pivot row. These exact field row
   operations clear column c and do not touch any other coefficient.
   The row and column of the leaf pivot isolate a 1×1 rank-one block;
   delete both and add one to rank. Transpose the argument for a leaf
   column. The implementation uses only deletions, not actual division
   or multiplication. Each recurrence applies to the remaining matrix,
   so peeling repeatedly preserves rank independently of traversal order.

The second result deletes *both* pivot axes. It is not simply removal
of degree-one graph vertices followed by ranking a graph 2-core. A
field-dependent reduction can change both the graph partition and the
leaf sequence. The exact rank on successful evaluation is invariant;
typed backend arithmetic overflow can change when a different
elimination order no longer creates the same intermediates.

## Complexity and admission

For e supplied sparse entries, coordinate compression assigns compact
IDs to only field-live vertices; ambient zero axes are never
enumerated. Sorting and binary searches make the analysis and block
assembly O(e log(e+1)) time and O(e) requested buffer space. The
peeling pass itself is linear in support size: graph degrees strictly
decrease on edge deletion, each vertex enters the queue at most once,
and each adjacency list is scanned at most once for a leaf search and
once for a removed neighbor. The union-find pass joins residual edges,
not previously peeled edges.

The experiment caps raw supplied entries, compressed support vertices,
cumulative requested analysis and block-assembly bytes, each block's
logical dense cell count, and the sum of admitted cells. All analysis
buffers are reserved fallibly. The unchanged backend's work and byte
limits apply separately to each residual block. Reported analysis bytes
are the sum of requested graph and assembly buffers, not measured RSS
or a global backend allocation counter. Retaining a single unpeelable
component still requires the alpha.1 exact backend; this is not a
general sparse elimination or arbitrary-precision implementation.

## Validation and measurements

Run from this directory:

    cargo +stable fmt --all --check
    cargo +stable clippy --locked --all-targets -- -D warnings
    cargo +1.85.0 test --locked
    cargo +1.85.0 test --locked --release
    RUSTDOCFLAGS="-D warnings" cargo +1.85.0 doc --locked --no-deps
    cargo +1.85.0 run --locked --release --example bench

Six test groups ran on Linux Rust 1.85.0; strict Clippy ran on installed
current stable. 600 deterministic rectangular matrices were checked
through exact independent minor determinants over ℚ, F₂ and F₃, for
both graph strategies and the unchanged alpha.1 path (5,400 assertions).
Other controls cover field-zero support, interleaved components, entry,
vertex, byte and fill budgets, connected chains vs cycles, and a
near-i64-limit 4×4 rational matrix. The latter has a unique nonzero
determinant term and rank 4; alpha.1 returns ArithmeticOverflow, but
four no-fill leaf pivots return rank 4 without coefficient arithmetic.

The table reports 15 interleaved, order-rotated warmed samples per mode
on Linux AMD EPYC 9V74, Rust 1.85.0 release. Times include graph work
and rank scratch, not tensor construction or flattening. Widths count
active rows and columns, not ambient extents. A rejection is not a
successful baseline and is not used to compute a speedup.

| Synthetic input | alpha.1 | Components | Peel and components |
|--|--:|--:|--:|
| 64 disjoint 8×8 blocks, ℚ | 6.523 ms | 0.531 ms | 0.535 ms |
| 512 disjoint 8×8 blocks, ℚ | rejected | 5.656 ms | 5.747 ms |
| 512×512 open chain, ℚ | 485 µs | 539 µs | 38 µs |
| 16,384×16,384 open chain, ℚ | rejected | rejected | 2.431 ms |
| 512×512 cycle, F₂ | 280 µs | 396 µs | 403 µs |
| 16,384×16,384 cycle, F₂ | rejected | rejected | rejected |

The 512-block input admits only 64 logical backend cells at once
(32,768 across every block) instead of the baseline's 16,777,216-cell
single-block requirement. The large connected chain uses 16,384 leaf
pivots and no backend cells; the 16,384 cycle has no leaf and fails
under the same 1,000,000-cell cap. Smaller cycles show the graph
preprocessor is not a universal win. These are synthetic results,
not evidence for default-on dispatch. Candidate follow-up: choose
dispatch empirically, with a cheap single-component fallback and
independent cross-platform tests. The standalone experiment was not
run natively on Windows.
