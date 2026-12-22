# Exact bipartition profiles for explicit tensors

A profile is useful when comparing the connectivity of arbitrary integral
tensor data, not just shared-index products or checked expression DAGs.
Call `bipartition_rank_profile(field, limits)` on a checked `DenseTensor` or
`SparseTensor` to enumerate every nontrivial axis cut up to complement.
Use `bipartition_rank_extrema` if you only need the minimum and maximum
witnesses, without storing the whole cut table.

Axis zero is always a column axis. Mask 1 flattens axis 1 on the row side;
mask 2 selects axis 2, and so on. Masks increase numerically, the first
mask wins each tie, and unit extents still count as axes. A scalar or
vector has no cuts. A rank of zero is a valid result, including when all
stored values become zero in the selected finite field.

Every rank is exact over the selected Q, F₂ or F₃ if the call succeeds.
`RankProfileLimits` sets an exponential cut-count cap and **one shared**
explicit budget for the entire query: mask enumeration, table allocation
(if requested), flattening and elimination. Bytes are cumulative requested
element bytes, not a resident-memory bound or a wall-clock guarantee;
the input buffers are borrowed. An error yields no partial profile or
claimed extrema. Sparse input does not require the ambient dense tensor,
but the existing field-aware rank kernel may use bounded dense scratch
over the live rows and columns. Rational arithmetic overflow remains
an error; there is no silent switch to a finite field.

```sh
cargo run --locked --example explicit_rank_profile
```

The example finds rank 2 at all seven cuts of a four-axis GHZ tensor,
versus rank 1 across the independent pair split and rank 4 across
some cuts that separate both pairs. It also shows a general 0/1 tensor
whose rank over Q differs from its rank over F₂. This is not a
spectral/geometric cost or a large-order accelerator.
