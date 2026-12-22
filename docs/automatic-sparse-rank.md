# Automatic sparse-rank reduction (development)

```sh
cargo run --locked --example automatic_sparse_rank
```

The opt-in `sparse_rank::reduce_automatically` and `rank_automatically`
functions combine the existing exact sparse kernels over ℚ, F₂, and F₃:

1. Peel all field-live degree-one pivots.
2. Solve isolated degree-two components exactly and remove them.
3. If residual entries remain and the cubic step budget permits, select and
   replay one representable cubic pivot. Repeat from step 1.
4. Either inspect the result of `reduce_automatically`, or let
   `rank_automatically` solve the remaining components with the existing
   bounded exact backend.

For the requested field,

```text
rank(input) = rank_offset + rank(residual)
```

The residual keeps the same shape. An unchanged residual is borrowed, not
copied. Neither reaching the cubic limit nor finding no candidate means the
residual has rank zero. A reduction report keeps the exact offset and the
residual separate. A full automatic rank report is returned only after the
backend completes.

The runnable example has a degree-one row connected to a shared hub column.
Peeling the row and column frees a cubic pivot that was unavailable before.
With a one-pivot budget the Q rank is 5: offset 2 plus residual rank 3. Raising
the budget to two instead solves the whole example before the dense backend
is needed. These are deterministic examples, not performance or complexity
guarantees.

`AutomaticLimits.analysis` bounds the original input, support vertices,
total support/filtering and fallback graph allocations, exact cycle
arithmetic and the existing per-component backend. Cubic selection and
replay each use `AutomaticLimits.cubic` per call; the step cap bounds how many
times each can run. Resource and arithmetic failures retain their stage
and original typed error; they are not silently replaced by a rank estimate,
another field, or an unbounded strategy. Existing rank entry points retain
their current dispatch.
