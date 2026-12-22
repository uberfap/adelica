# Bounded multi-site placement search (development)

The opt-in `search_anchored_multi_site_gap` accepts a complete exact rational
assignment for all free labels of a checked anchored root, a lower witness,
and `MultiSiteSearchOptions`. Each trial moves one coordinate of one free
site while checking the cost and feasibility of the **entire** assignment.
The chosen domain applies to anchor/free and free/free collisions. Invalid
initial assignments are errors; infeasible neighbors are skipped and consume
one evaluation.

The search tests +x, -x, +y, -y neighbors in site-ID order from a fixed
incumbent for each round. It keeps the best strict improvement in verified
upper bound, preserving the earlier candidate on a tie, and halves the step
when a full round gives no improvement. On budget exhaustion, the best
checked candidate includes improvements found in a partial round. The
verification limits apply independently to the fixed lower check and each
upper check; the supplied evaluation count is not aggregate work.

`ProvedAttainment` means the independently replayable bounds agree exactly.
`EvaluationLimit` does not prove a local or global optimum. Arithmetic,
allocation and replay failures return errors rather than approximate bounds.
The caller supplies the lower witness; this tool does not generate it. The
existing single-site interface and the verifier's supported expression
classes are unchanged.

Run the worked example:

```sh
cargo run --locked --example multi_site_search
```

Two free labels start on opposite sides of the line joining anchors at
(0,0) and (6,0). Three binary wires connect the four labels in sequence, so
the triangle inequality gives an independent lower bound of 6. The example
moves both free labels onto the line, checks the exact range [6,6], and
replays the returned full assignment independently.
