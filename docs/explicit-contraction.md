# Exact contraction of explicit tensors

`DenseTensor::contract` and `SparseTensor::contract` operate on pairs of
tensors using the same storage type. List the paired axes as zero-based
`(left_axis, right_axis)` tuples. Each tuple must match extents, and an axis
can occur at most once per side. Unpaired left axes come first, followed by
unpaired right axes, in their original orders. The order of pairs does not
affect the result.

```rust
use tensor_geometry::explicit::{DenseTensor, Limits};

let limits = Limits::default();
let left = DenseTensor::new(&[2, 3], &[1, 2, 0, 0, -1, 3], limits).unwrap();
let right = DenseTensor::new(&[3, 2], &[4, 0, 1, 5, 2, -1], limits).unwrap();
let projected = left.contract(&right, &[(1, 0)], limits).unwrap();
assert_eq!(projected.shape().extents(), &[2, 2]);
assert_eq!(projected.entries(), &[6, 10, 5, -8]);
```

With no pairs the operation is an outer product. Pairing every axis on both
sides produces one scalar with shape `[]`. An input scalar has shape `[]` and
acts as a multiplier when there are no pairs. Sparse zero scalar results have
no stored entry. Zero-length axes are not valid explicit input shapes.

Arithmetic is over signed integers, not over a finite field. Products are
exact in `i128`; sums use two fixed-width words, so large intermediate terms
can cancel before the final coefficient is converted to `i64`. A coefficient
outside `i64` returns `ContractionError::Storage(Error::ArithmeticOverflow)`.
Axis errors identify the offending side or mismatched pair. Budget or shape
errors return no partial tensor.

The dense path charges for every contracted term. The sparse path groups only
nonzero entries by their contracted coordinate and joins keys in common. It
creates no dense ambient buffer, even for large shapes. Its product buffer has
one entry per matched pair of nonzeros; limits apply before the join, even if
the final output would be small after cancellations. Sparse result offsets are
canonical and zeros are omitted. For mixed storage, explicitly choose and
budget a conversion using `to_sparse` or `to_dense` first.

Run the sparse feature-map example with
`cargo run --locked --example explicit_contraction`.
