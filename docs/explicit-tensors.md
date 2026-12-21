# Explicit tensors in tensor-geometry

The 0.4.0-alpha.1 integration promotes the bounded ordinary-linear-algebra prototype from #97. The stored entries are signed integers; choosing a rank field is a separate operation. Arbitrary explicit tensors are not inputs to tensor-geometry's spectral functionals.

## Storage contract

- Axis order is explicit. Dense tensors are row-major (the last axis changes fastest). Sparse tensors use sorted, unique nonzero flat offsets in the same order, with absent entries implicitly zero. Duplicate supplied coordinates and explicit zero entries are rejected rather than accumulated or silently removed.
- Extents are positive and their checked product must fit `usize`, even for sparse tensors. A scalar has no axes and has one entry. A permutation lists the old axis for each new axis. A flattening preserves ascending original axis order within its row and column groups; an empty group has dimension one.
- Consumers can choose dense or sparse storage and convert within a per-operation budget. The limits govern order, entry buffers, charged bytes and logical work; they do not promise a wall-clock deadline or account for all process memory.

## Rank and structured conversion

- Exact rank over the rationals, F₂ and F₃ succeeds only under the documented arithmetic and work limits. Rational overflow is an error, never a request to switch fields. Over a finite field, stored integers reduce modulo its characteristic before elimination.
- Structured conversion is opt-in. It preserves the root placement's canonical site order and exact 0/1 basis, without promising that large compressed expressions can be materialized. Expected invariance of structured ranks across fields follows inductively: diagonal identities have field-independent ranks, Kronecker products multiply ranks across a cut, and applicable full-block sums add block-diagonal ranks. A general explicit 0/1 matrix need not share that invariance.
- The laminar minimum-rank solver and anchored placement certificates are separate development tracks. Neither is required to publish alpha.1.

## Integration gates

Review coordinate conventions and typed budget failures; verify cross-field exact ranks against independent elimination/minors, materialization against independent dense constructions, and compatibility with stable 0.3.0 consumers. Require Linux and Windows checks on the exact candidate, Rust 1.85 and current stable Rust, strict formatting/Clippy/rustdoc, packaging, and clean registry installs. Preserve zero production dependencies and no unsafe Rust.
