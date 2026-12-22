# Automatic exceptional support discovery

Run the development-branch example:

```sh
cargo run --locked --example automatic_minimum_rank
```

`expression_minimum_rank_almost_laminar_auto` helps callers who know their
expression is close to laminar but do not know which supports cross. Give it a
single-root plan, a small exception-count cap and resource limits. It returns
the same canonical exact objective as the explicit-exception solver and lists
a smallest exception family, deterministically chosen when several exist.
Exceptions remove constraints on the laminarity predicate only; they are
**still included** when evaluating each cut.

The discovery stage scans the effective supports with the same checked
hierarchy code used by the verifier. On a crossing it must remove at least
one of the two named supports, so the search tries both, at increasing depth.
The first successful depth is minimal. The solver then checks the structure
again before evaluating candidates. Discovery can be exponential in the
count cap; it uses no adjacency matrix, and no recursion is needed.

An `ExceptionLimit` result proves that no deletion set fits the supplied cap.
A work or scratch failure is inconclusive, and never returns a partial
optimum. Discovery and solving share one logical work budget; a caller who
already has a valid exception list can use the explicit entry point to skip
discovery. This does not change ordinary cut solver dispatch.
