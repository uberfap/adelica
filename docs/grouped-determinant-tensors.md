# Grouped determinant tensors and exterior basis multiplication

`explicit::exterior` implements the signed basis products and grouped
determinant tensors of *Arithmetic Tensor Geometry*, Volume I, Definitions
5.12–5.13 and Proposition 5.14, pp. 117–118. It is separate from the APIs
that compute a scalar determinant of a matrix.

```sh
cargo run --locked --example grouped_determinant_tensor
```

- **Exterior basis product:** Both inputs are strictly ascending subsets of
  a common zero-based basis. Their product is zero if they overlap; otherwise
  the coefficient is the sign of the concatenation sorted into increasing
  order, and the basis subset is the union. This operation acts on individual
  basis vectors, not arbitrary sums. Degree zero is the scalar one.
- **Subset indexing:** At fixed size, colexicographic order compares the
  largest differing elements first. The exact zero-based index of a subset
  is the sum of binomial(element, one-based position). The inverse checks
  the index and does not enumerate earlier subsets.
- **Grouped tensor:** The degrees add to the determinant order. A group of
  degree zero still has a one-dimensional axis. Valid overlapping subsets
  yield coefficient zero; disjoint subsets partition the original basis
  and yield a sign. With no groups the tensor is the scalar one.
- **Cut rank:** Sum the degrees on one side and take the corresponding
  binomial coefficient. Distinct unions of subset indices give disjoint
  nonzero rank-one blocks, so this is the rank in every coefficient field,
  including characteristic two. Integer signs become equal in that field;
  the overlapping zero entries do not change.
- **Sparse materialization:** Enumerates only labeled partitions and sorts the
  resulting unique COO offsets. Symbolic queries use bounded exact integers
  and do not narrow to machine dimensions. Explicit storage still requires
  each dimension and the ambient volume to fit `usize`, and the number of
  nonzeros must fit the separate entry cap.

A mutable `ExteriorBudget` charges logical work and requested capacity
cumulatively, including subset, integer and sparse output buffers. Bounds on
the ambient basis dimension, group count, nonzero entries and integer limb
count still apply. Exhaustion and invalid input return no partial result.
This workflow makes no claim about spectral cost or faster general
determinant computation.
