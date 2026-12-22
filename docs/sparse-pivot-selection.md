# Choosing one cubic pivot (development)

Run the example with:

```sh
cargo run --locked --example sparse_cubic_choice
```

`explicit::choose_cubic_pivot` uses field-reduced coefficients to score one
admitted pivot without allocating a residual per candidate. For each
degree-three row/column pair sharing a live pivot, it checks the four
Schur targets and discards candidates that would overflow the existing
`i64` residual format. Among admissible candidates it maximizes the net
reduction in field-live entries (`1 + overlaps + cancellations`); ties use
the first row-major position.

This is an opt-in heuristic for *which* elimination to perform, not a rank
estimate. Apply it with `explicit::cubic_pivot`, then add one to the exact
rank of the returned residual. The example visits the 4-by-4 off-diagonal
ones matrix. It picks position [0, 1], removes five live entries and computes
exact rank four over the rationals.

An absent candidate means the search completed and no qualifying
representable pivot was found. A budget failure yields an error: there is no
answer from a partially examined candidate list. Selection and replay have
separate limits. The metadata depends on the number of supplied entries,
not the ambient shape. There are no claims about downstream leaf cascades,
speedup, or multi-step pivot scheduling.
