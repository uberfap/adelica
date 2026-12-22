# Checked arithmetic on explicit tensors

Dense and sparse explicit tensors support four signed-integer operations.
Call the same methods on either storage type:

| Method | Operation |
| --- | --- |
| `checked_add(&right, limits)` | Sum corresponding entries |
| `checked_sub(&right, limits)` | Subtract each right entry from its left counterpart |
| `checked_hadamard(&right, limits)` | Multiply corresponding entries; this is not contraction |
| `checked_scale(factor, limits)` | Multiply every entry by the same signed integer |

Binary operands must have identical extents in order. There is no broadcasting,
and a length-one vector is not a scalar. The result uses the same storage
type and shape as its input, including [] for a scalar. Use `to_sparse` or
`to_dense` explicitly before combining mixed storage types.

Sparse addition and subtraction merge the stored offsets in a pair of
linear passes: first count the actual nonzero results, then reserve and fill
exactly that count. Hadamard multiplication only evaluates shared nonzero
offsets. Absent entries are zero; cancellations disappear from the result.
Neither path allocates a dense intermediate or scans the ambient volume.
Scaling by zero immediately produces empty sparse storage of the same shape.

All operations are over the integers representable by i64, not a finite field.
Out-of-range coefficients produce
`AlgebraError::CoefficientOverflow { offset }`, where `offset` is the
row-major index of the first invalid coefficient in the arithmetic pass.
Rank mismatches, bad extents, allocation failures and exceeded `Limits`
are also typed. No error returns a partial result or changes an input.
The byte cap accounts for owned shapes and results, whereas the work cap
accounts for the scans of borrowed storage. Sparse entry admission uses
the actual output count, so exact cancellation can fit a tight entry cap.

Run the measurement-correction example with
`cargo run --locked --example explicit_algebra`.
