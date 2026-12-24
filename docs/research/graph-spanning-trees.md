# Exact weighted spanning trees and critical groups

This application combines checked integral matrices, prime-field
determinants, bounded Chinese remainder reconstruction, Smith normal
form replay and wide rational row-operation replay. It led to a new,
explicitly opt-in determinant bound for validated graph Laplacian minors.
No default rank or determinant behavior, production dependency or release
metadata changes. The example uses the new development API and is not
a demonstration against the already-published 0.14.0 package.

## From graph to exact determinant

For a finite undirected graph with positive integer edge multiplicities w,
its weighted Laplacian has off-diagonal entries −w_ij and diagonal
degrees d_i=Σ_j w_ij. Choose one vertex r as root, then remove its row and
column. The resulting integer matrix A is the reduced Laplacian. The
weighted spanning-tree count is det(A); each tree contributes the product
of its edge multiplicities (parallel-edge choices). A disconnected graph
has zero trees.

Here is the determinant identity used in the example. Orient each edge,
form its incidence column e_i−e_j, and remove the root row. The cofactor
is B W Bᵀ with diagonal positive edge weights W. Cauchy–Binet expresses
its determinant as a sum over all sets of n−1 edges of

```text
det(B_S)^2 × ∏_{e∈S} w_e.
```

If S is disconnected or contains a cycle its reduced incidence columns
are dependent. If S is a tree, leaf elimination computes the determinant
of the reduced incidence matrix as ±1. Thus only spanning trees contribute,
with precisely the stated multiplicity. This is the matrix-tree identity;
no numerical eigenvalue approximation is used.

A spanning tree can be oriented uniquely toward the root. Each nonroot
vertex chooses one of its incident edges (including multiplicities), so
the total tree count is at most B_degree=∏_{i≠r}d_i. Not every choice forms
a tree, which is why this is an upper bound. The graph example computes
this exact integer from the validated edge list, independently of any
purported determinant.

## Checked opt-in matrix bound

The generic `determinant_reconstructed` API safely bounds an arbitrary
integer determinant via a product of row 1-norms. That can be considerably
larger than the weighted degree product for a Laplacian minor.

The new dense and sparse
`determinant_reconstructed_laplacian_minor` methods first validate the
actual integral matrix: square, symmetric, nonnegative diagonal,
nonpositive off-diagonal, and weak diagonal dominance of every row.
There is no caller-supplied magnitude bound. This class includes reduced
weighted graph Laplacians with disconnected components, zero root-edge
weights, implicit zero rows and zero determinants. It does not include
arbitrary positive semidefinite matrices, signed graph Laplacians, or a
nonsymmetric directed graph Laplacian.

To justify the bound directly for every admitted matrix, write
w_ij=−A_ij≥0 for i≠j, and d'_i=A_ii−Σ_{j≠i} w_ij≥0. Then

```text
A = Σ_{i<j} w_ij (e_i−e_j)(e_i−e_j)ᵀ + Σ_i d'_i e_i e_iᵀ .
```

Each summand is positive semidefinite (a nonnegative multiple of a
rank-one Gram term). Therefore A is itself positive semidefinite and is
a real Gram matrix. Hadamard's inequality for Gram matrices gives
0≤det(A)≤∏_i A_ii. This product is exactly the graph degree bound for a
cofactor, and never greater than the generic product of row 1-norms.
A zero diagonal or a missing sparse row implies determinant zero,
but **only after all stored structure has been validated**. The sparse
validator checks transposed offsets in the canonical stored-entry table
with binary search and does not allocate a dense ambient row array.

Both routes use the same validated exact prime-field eliminations, stopping
when the product M of the supplied distinct used primes is strictly above
2B for the proven bound B. If two integers in [−B,B] have all these
residues, their difference is divisible by M and has magnitude at most 2B;
hence they agree. The reconstructed integer is independently reduced
against every retained congruence. A small representative alone or a
single zero modular determinant does not prove the integer answer.

The generic API and resource/error behavior are unchanged. The new route
adds a typed structure/diagonal-dominance failure and returns no fallback
or partial determinant. Sparse matrix validation is stored-entry bounded,
but a nonzero-bound prime determinant may still allocate admitted dense
scratch. Structural checking has its own cost: even fewer prime passes
need not reduce runtime on every matrix.

## What verification establishes

The graph application compares three routes on the same sparse cofactor:
the library's general row-bound route, a graph-derived degree-product
route using the public congruence accumulator, and the library's new
validated Laplacian-minor bound route. They return identical integers. The
last two prove the same bound and retain the same prime congruences.

The application also replays the graph-derived record against the trusted
weighted edge list: rebuild the cofactor, recompute its degree bound,
evaluate each claimed residue again, reconstruct using the freshly
proved bound, and compare the integer and modulus product. This repeats
the prime eliminations; it is **not** a cheap determinant certificate
like verifying a proposed solution to Ax=b. The lower-level
`ModularReconstruction::reconstruct_signed` is conditional on the supplied
bound. For example, det=6 has residue 1 modulo 5. A false bound of 1
selects 1 uniquely inside that false interval and says nothing about the
determinant. The regression explicitly rejects such a fabricated bound,
and also rejects a fabricated congruence under a correct bound, when
replaying the trusted graph. The public opt-in matrix route avoids this
particular risk by deriving its own bound from validated structure.

A prime-field rank can drop below the rational rank: the six-cycle
cofactor has rational rank five and determinant six, but rank is four
modulo both 2 and 3. This is not a rational singularity. For connected
graphs the reduced Laplacian's finite cokernel (the critical group) has
order equal to its spanning-tree count. Smith factors and their
unimodular operation tape are checked against the trusted cofactor on
small fixtures. A disconnected graph may have a free cokernel part as
well as torsion, so the positive Smith factor product need not equal its
zero determinant. The example reports rank and factors rather than
calling its whole cokernel a finite critical group.

## Independent oracle

The accompanying standard-library Python program does not use Rust
matrix reduction, stored prime receipts or the graph-bound computation to
choose its answer. It reconstructs the full weighted Laplacian from the
expected edges, deletes the root row and column, checks every emitted
sparse offset, and computes the exact determinant with fraction-free
Bareiss elimination and integer divisions checked for zero remainder.
For the tiny graphs and both 3×4 lattice cofactors, it also directly
enumerates all candidate edge subsets of size n−1 (25,693 subsets in
the corpus), tests connectivity and sums their edge-weight products.
Tree counts for paths, cycles, complete graphs and the complete bipartite
fixture agree with their standard closed forms.

The oracle separately determines the rational rank as n minus the
number of graph components, evaluates rank over each of 2, 3, 5 and 7
via independent modular elimination, and checks every residue against
the exact integer determinant. For matrices of order at most seven it
computes all nonzero Smith determinantal divisors by GCDs of minors,
independent of the reduction algorithm, then compares the invariant
factors. For each reconstruction it verifies the exact row/degree
product, required strict threshold, minimal prime prefix, insufficient
previous prefix and every retained residue. Wide rational square
reductions on order at most 24 have their row-operation tapes replayed
and exact determinant/rank compared with the Python oracle. These
are small bounded checks, not a general certification of all graphs.

## Known counts and rank controls

| Graph | Vertices | Exact weighted tree count |
| --- | ---: | ---: |
| Six-vertex path | 6 | 1 |
| Six-cycle | 6 | 6 |
| Triangle with edge weights 2, 3, 5 | 3 | 31 |
| Complete K₈ | 8 | 262,144 |
| Complete bipartite K₃,₄ | 7 | 432 |
| Two disjoint triangles | 6 | 0 |
| Triangle plus isolated vertex | 4 | 0 |
| 3×4 grid, corner root | 12 | 2,415 |
| 3×4 grid, interior root | 12 | 2,415 |
| 5×5 grid | 25 | 557,568,000 |
| 6×6 grid | 36 | 32,565,539,635,200 |
| 8×8 grid | 64 | 126,231,322,912,498,539,682,594,816 |
| 10×10 grid | 100 | 5,694,319,004,079,097,795,957,215,725,765,328,371,712,000 |
| Complete K₁₆ | 16 | 72,057,594,037,927,936 |

The 10×10 count is genuinely wider than i128. It uses three distinct
full-width validated primes with the degree bound rather than five with the
row 1-norm bound, without changing the reconstructed count. On the 3×4
grid, the interior root halves the degree bound (93,312 to 46,656) while
preserving the determinant and modular ranks. This fixture has connected
rank eleven, independent of the chosen omitted root.

The finite connected critical groups from exact replay have the following
nonunit invariant factors (an empty list denotes the trivial group):

| Connected graph | Nonunit Smith factors |
| --- | --- |
| Six-vertex path | none |
| Six-cycle | 6 |
| Weighted triangle | 31 |
| Complete K₈ | 8, 8, 8, 8, 8, 8 |
| Complete bipartite K₃,₄ | 3, 12, 12 |

The two disjoint triangles have rank four in an order-five minor,
torsion factors 3 and 3 and one free coordinate; the isolated-vertex
case has rank two in an order-three minor, torsion factor 3 and one free
coordinate. Both determinants vanish.

## Reproduce the comparison

```sh
cargo run --locked --release --example graph_spanning_trees -- --repeat 5 > trees.tsv
python tools/graph_spanning_trees_oracle.py trees.tsv
cargo test --locked --release --test laplacian_determinant_reconstruction --example graph_spanning_trees
```

The [raw five-repeat sample](graph-spanning-trees-sample.tsv) is Linux x86_64
Rust 1.85.0 release mode, source base
`8da16b11030af6efcafd40ceebd7d7c8b7721dda` with this feature.
The oracle verified 70 graph cofactors, 210 exact reconstructions, 265
congruences, 280 prime ranks, 35 Smith tables, 55 rational replay outcomes,
65 insufficient-prefix controls and 50 explicit skips across five repeats.
The skips are the documented small-order caps for Smith and wide-rational
elimination; the CRT routes still compute all large exact counts.

Actual prime passes and illustrative local median reconstruction times
(microseconds) for the routes below:

| Fixture | Generic passes | Graph/Laplacian passes | Generic µs | External graph bound µs | Validated Laplacian µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Complete K₈ | 1 | 1 | 6 | 5 | 6 |
| Complete K₁₆ | 2 | 1 | 34 | 15 | 18 |
| 5×5 grid | 1 | 1 | 23 | 21 | 22 |
| 6×6 grid | 2 | 1 | 74 | 35 | 37 |
| 8×8 grid | 3 | 2 | 269 | 176 | 178 |
| 10×10 grid | 5 | 3 | 1,089 | 621 | 626 |

All three timed routes receive the same sparse matrix; graph construction
and conversion and final decimal formatting are excluded. The external
graph bound uses trusted edge-list degrees already obtained in graph
construction, while the validated Laplacian route checks the actual
matrix. Replaying a graph-derived congruence certificate is a separately
measured task (median 668 µs on 10×10), not included in the comparison.
The sample records BigInt work and requested bytes for each call; these
do **not** include matrix kernel work or resident allocation. In fact the
validated route has higher charged BigInt work on the 10×10 grid (7,964 vs
3,240 generic credits), because it validates all symmetry/dominance,
despite fewer prime-field eliminations. These are local measurements and
logical counts, not a universal wall-clock or memory guarantee.

## Scope and limits

The example uses built-in graphs of at most 100 vertices, at most 500
edges, positive multiplicities 1–16 and one chosen root. It uses six
explicitly validated 64-bit prime fields, a separate per-prime matrix
limit, and shared bounded 64-limb arithmetic per reduction or replay.
Its small Smith and direct rational replay routes deliberately cap order
at seven and 24, respectively. The opt-in library method accepts checked
square dense or sparse integral matrices subject to its structural and
resource checks, and retains the standard integer reconstruction limits.

Production regression tests independently enumerate all 729 three-vertex
weighted-cofactor matrices with six weights in {0,1,2}, and classify all
625 signed 2×2 matrices with entries in [−2,2]. They check direct integer
determinants, dense/sparse parity, exact bounds, residue replay, invalid
signs/asymmetry/dominance, extreme i64 coefficients, insufficient and
duplicated primes, one-credit/one-byte-short budget rejection, and a
10,000×10,000 sparse ambient zero certificate. A missing row does not
permit malformed data elsewhere to evade structural validation. The
generic reconstruction tests remain unchanged.
