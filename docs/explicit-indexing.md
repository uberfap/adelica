# Slice and reshape an explicit tensor

Run the exact signed-integer example with:

```sh
cargo run --locked --example explicit_indexing
```

Both `DenseTensor` and `SparseTensor` in `tensor_geometry::explicit` accept
`slice(&selectors, limits)` and `reshape(&extents, limits)`.

Give `slice` exactly one selector for each input axis, in order:

- `AxisSelection::All` leaves the whole axis.
- `AxisSelection::Range { start: 1, end: 3 }` keeps coordinates 1 and 2,
  rebases them to 0 and 1, and keeps that axis.
- `AxisSelection::Index(1)` keeps one coordinate and removes the axis.
  Use a range of length one instead if you need to keep the axis.

Fixing every axis yields a scalar (shape `[]`, volume one). A sparse scalar
may have no stored entries, in which case its value is zero. Empty and
reversed ranges are invalid: explicit storage requires positive extents.

`reshape` keeps the exact row-major offset of every coefficient. For example,
a `[2, 2]` slice reshapes to `[4]` without moving or recomputing its values.
The new volume must equal the old one; this is not an axis permutation.
A unit-volume tensor can reshape to or from a scalar.

Both methods return owned tensors. Dense slicing visits only selected entries;
sparse slicing scans stored nonzeros at most twice and never sorts the result
or allocates the ambient volume. Sparse reshape copies only stored entries.
The source is unchanged. The per-call `Limits` apply to input and output order,
the output entry buffer, cumulative allocated element bytes, and logical work.
Invalid or over-budget calls return a typed `IndexingError` without a partial
tensor.
