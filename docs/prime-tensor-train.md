# Exact tensor trains over prime fields

Use [`explicit::prime_tensor_train`](../src/explicit/prime_tensor_train.rs) to
decompose dense entries along a supplied axis order. The input is a row-major
slice of `u64` entries and positive extents, plus an already validated
`PrimeField`. The library reduces each entry modulo the prime. Convert signed
inputs with `PrimeField::reduce_i64` before calling this API. Core storage is
separate from `DenseTensor` and `SparseTensor`: reading a residue above
`i64::MAX` never narrows it to a signed entry.

Run the complete parity and tree-capacity example:

```sh
cargo run --locked --example prime_tensor_train
```

For six binary axes, the even-parity tensor's ranks across all five path
splits are two. The example verifies every one of its 64 entries from 40
core entries. This ratio describes the fixture, not a general compression or
runtime guarantee. For another placement of the axes the cut ranks may
change; the function does not search for an axis order.

## Exact path decomposition and replay

`decompose_prime_tensor_train` reorders the dense entries, then successively
factors each current flattening \(M=C R\). The columns of \(C\) are original
pivot columns. The nonzero rows of the row-reduced matrix give their
coordinates \(R\). Reshape \(C\) into the next
(left bond, physical axis, right bond) core and proceed with \(R\).

Each prefix factor has full column rank: weakening this property could hide
a larger split rank downstream. Explicitly, if the existing prefix map
\(P\) is injective, so is \(P\otimes I\); multiplying by it preserves
the rank of the next residual flattening, and multiplying it by the next
full-column-rank factor remains injective. For a nonzero tensor, this proves
that every reported bond dimension equals the corresponding original
flattening rank and is minimal for this axis order. Barring caller budget
failure, all those minima are achieved simultaneously. The zero tensor
uses unit bonds, and a scalar has an empty train carrying the single residue.

`reconstruct` performs independent slice contraction, not elimination, and
returns canonical residues in the original row-major order. `verify_against`
uses the same contraction and compares each entry in turn without allocating
the dense output; it binds to the same shape and field and stops at the first
provable mismatch. Both return errors on exhausted budget. Output entries,
scratch buffers, axes, cumulative logical work and requested allocations
use the usual explicit `Limits`; these are not elapsed-time limits.
At any coordinate the replay frontier uses at most two vectors of the
largest bond size. The complete verification still visits the dense input
and can be expensive. There is no partial verified result on exhaustion.

## General trees: admission, not synthesis

With one physical axis per vertex, `analyze_prime_tensor_tree` accepts a
caller-supplied tree and positive edge capacities. It rejects cycles,
duplicate or missing edges, and invalid axes. For each cut that removes one
edge, it computes the bounded exact field rank of the flattening across
the two components. The **capacity test passes** iff every edge capacity
covers that rank (with the positive unit convention for the zero tensor).
It reports shortfalls without claiming a constructive representation.
There is no branching-tree synthesis, graph search, or cycle-graph
feasibility test.

See GPT-6.3 Astra, [*Arithmetic Tensor Geometry*, Vol. I, Theorem 2.6 and
subsequent path example](https://drive.google.com/file/d/1FOS-PoFtr0YxukRdV9SvJzzu4BUJVFJT/view),
revised December 2026. A cut at one tree edge can factor through at most
that bond size, which proves necessity. For sufficiency, root the tree
and take each subtree's flattening image. Its image lies in the tensor
product of the physical factor and its child subtree images: to see this,
choose complementary bases to each child image and observe that entries
outside any child image vanish. Choose bases of those subtree images,
expand into the child bases, and contract from leaves to root. This
justifies the finite admission criterion, not broader claims in the books.
The path algorithm uses the successive factorization above, not the
whole-tree construction.

No external certificate format, rational coefficient backend, approximate
compression, or generic prime-field dense/sparse tensor contraction is
introduced here. The crate's placement and linear-algebra interchange
formats are unchanged.
