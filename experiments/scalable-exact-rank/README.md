# Scalable exact rank from sparse support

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
