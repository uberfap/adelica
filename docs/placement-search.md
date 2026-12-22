# Bounded single-site placement search (development)

The opt-in `search_anchored_single_site_gap` API builds on the rational
paired placement verifier. Supply a checked expression DAG and root, rational
anchors, a lower witness, one feasible rational free site, a positive step,
a nonzero evaluation count, a collision policy and per-replay limits.

The heuristic tests four axial neighbors of the current best point in a fixed
order. It keeps only strict improvements of the verified **upper bound** and
halves the step after a round with no improvement. Collisions in the distinct
domain are skipped and count against the budget. A failure of arithmetic or
of the certificate verifier is reported; no approximate fallback is used.

`ProvedAttainment` means the independently verified bounds agree exactly.
`EvaluationLimit` returns the best checked candidate seen within that budget,
not a proof of local or global optimality. The bound is valid even if the
heuristic failed to reach an optimum. The caller must still supply the lower
witness; this does not synthesize witnesses or optimize multiple free sites.
The fixed lower witness is verified once. Each candidate gets a separate
upper check with the same limits; the count bounds upper evaluations,
not aggregate arithmetic work. The result can be replayed independently with
`verify_anchored_placement_gap`.

Run the worked example from the repository with

```sh
cargo run --locked --example single_site_search
```

It uses two binary wires between fixed A=(0,0), C=(4,0) and one
free site B. Starting at (2,2), step 1, the search reaches an on-axis
placement and proves cost 4, using the same lower witness as the triangle
inequality. The regression also tests a one-evaluation run, which reports a positive
certified gap instead.
