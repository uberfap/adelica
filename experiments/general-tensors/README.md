# Explicit tensors research prototype

Tracked in #94. This independent workspace explores dense and sparse explicit tensors, preserving the structured-only spectral surface of adelica 0.3.0. No production source, packaging or public API changes belong on this branch.

## Design boundary

- Positive site dimensions and row-major coordinates, with a scalar represented by a zero-order shape.
- Canonical sparse coordinates (implicit zero, reject duplicates), dense or sparse flattening across any axis split, and explicit coefficient-field semantics for exact rank.
- Limits on represented entries, logical work and scratch memory. A failed bound or exact arithmetic overflow is never substituted for a rank result.
- A small materialization bridge out of the structured arena; the explicit representation does not in turn inherit a spectral evaluator.

Implementation, independent rank fixtures and structured conversion checks will follow in the same research workspace.
