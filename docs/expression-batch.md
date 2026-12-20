# Expression research and 0.2.0 readiness

Baseline: published adelica 0.2.0-alpha.3, `49b8f7a32fc7278a0e6334dfefe701810a3912be`.
The production release candidate and the expression experiment are separate
decisions. Do not change versions or publish from this branch.

| Track | Issue | Boundary |
| --- | --- | --- |
| Checked spectral expression DAG | #48 | Isolated workspace; reuse #41 only where audited |
| Independent foundations | #46 | Proof and counterexample review independent of engine implementation |
| Weighted entropy and placement sensitivity | #47 | Mathematical research with explicit assumptions and limits |
| Exact expression invariants | #44 | Separate bounded visitor, checked against explicit tensors |
| Scalable evaluation | #45 | Production change only after output equivalence and benchmark gates |
| Adversarial verification | #49 | Independent rank/numerical oracles and cross-platform experiment checks |

## Shared expression contract

Sites have stable identities separate from their coordinates. Each node has a
canonical placement of distinct site IDs. A topological arena uses typed
node IDs and validates ownership and references. Counts and powers use
positive integers, not floating weights. An invariant visitor receives a
read-only node/placement view and separate resource bounds.

Padding inserts unit factors. A product at an overlapping site groups
factors by local tensor product, not by contraction or identifying labels.
A direct sum must have separate blocks at every site in the declared
placement; children may have different local dimensions. A trivial matrix
cut of a nonzero tensor has rank one, even if an expression contains block
sums. A parent cut can restrict to a trivial child cut. Keep that case
distinct from rank additivity across an actual block-diagonal cut.

For now, the experiment must reject or explicitly model coincident sites;
an unexplained geometry quotient must not collapse local factor identities.
Use the primary papers linked from #33 and #46 for spectral normalization
and exact hypotheses. Rounded values are not proof certificates.

## Integration gates

Keep proofs, counterexamples and engine tests independently reviewable.
Run debug/release tests, strict Clippy/rustdoc, numerical oracle checks,
package tests, clean downstream examples, and exact Linux/Windows CI.
Production optimization needs reproducible output-equivalence and performance
evidence. The separate Windows experiment check is not a production feature
promotion. Leave the final release decision separate.
