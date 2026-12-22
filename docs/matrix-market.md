# Matrix Market interchange

Use the coordinate formats from the [NIST Matrix Market specification](https://math.nist.gov/MatrixMarket/formats.html) to bring exact sparse data into tensor-geometry without translating indices by hand:

```sh
cargo run --locked --example matrix_market
```

The example reads a two-by-two matrix, checks exact ranks over ℚ and F₂, solves a rational system, and round-trips the matrix. The same file deliberately has different ranks in the two fields. Use `read_matrix_market` for a `SparseMatrix` ready for rank or solve, or `read_matrix_market_tensor` for rank-two `SparseTensor` operations.

| Input | Meaning |
| --- | --- |
| `coordinate integer general` | signed `i64` values |
| `coordinate pattern general` | one at each listed coordinate |
| `coordinate integer symmetric` | signed values on/below the diagonal; off-diagonal entries are mirrored |
| `coordinate pattern symmetric` | lower-triangle positions and their mirrors are ones |

Indices in the file are one-based; sparse offsets in memory are zero-based and row-major. Banner tokens are case-insensitive. LF and CRLF, ASCII whitespace, blank lines, and full-line `%` comments after the banner are accepted. Each data line supplies one coordinate. The declared count includes explicit zero records, but zeros are omitted from storage. Duplicate coordinates are errors, even if one of the values is zero. Symmetric input must be square and must not list upper-triangle positions. Shapes use the crate’s positive extents and checked machine-size volume.

`write_matrix_market` and `write_matrix_market_tensor` return canonical `coordinate integer general` text with LF endings and sorted nonzeros. They preserve values and shape, not source comments, record order, or symmetry/pattern encoding. Array, real, complex, skew-symmetric, Hermitian, and higher-order tensor encodings are not implicitly converted.

`MatrixMarketLimits` bounds text bytes, physical line length, entry capacity, requested storage bytes and logical work. Import validates counts before reserving record storage and charges actual symmetric expansion, including explicit zeros prior to omission. Direct matrix import also charges the sparse tensor-to-matrix copy; no dense ambient buffer is created. Export validates its exact output size before allocating the string. The API accepts borrowed `&str` and returns in-memory results only, so callers should bound the bytes they read from disk separately. A failed operation does not return a partially parsed or formatted matrix.
