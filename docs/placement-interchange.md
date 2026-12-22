# Anchored placement certificate interchange v1

The public module `tensor_geometry::expression::placement_interchange`
exchanges a lower force witness and rational free coordinates. It does not
deserialize an arena and does not accept a reported lower bound, upper bound
or gap. A receiver must supply a checked arena, a root, its exact rational
anchors, and a required feasibility domain. `decode_placement_certificate`
returns only witness data; `replay_placement_certificate` also runs the
existing lower verifier and upper cost evaluator independently.

## Exact problem binding

The file records the domain, root site labels, exact anchors, root slot and
every node in the reachable plan. A node records its ordered support, opcode,
and all structural parameters: child slots in declared order,
cardinalities, multiplicities and repeated references. The receiver compares
them directly to the trusted problem before accepting witness data.

Site labels are zero-based arena site indices and must match exactly. Node
slots are zero-based positions in increasing reachable node-ID order, not
process-local IDs. Unreachable nodes and placements are irrelevant. A
consumer can rebuild the graph in another arena, even with different stored
floating-point coordinates, if its reachable relative creation order and
label indices are the same. The existing verifier reads the declared supports
and works from the exact anchored and proposed coordinates, not those
floating-point placeholders. This binds structure, not algebraic equivalence:
different child orders, topological orderings, sharing, or label numberings
need not match, even if they compute the same mathematical expression.

V1 covers units, diagonals, lifts, products, powers and at most one reachable
counted block sum. Multiple reachable counted sums are explicitly unsupported,
matching the current feasible upper evaluator. The caller chooses distinct
or collision-relaxed; a file cannot switch the domain.

## Token grammar

The canonical encoding starts with `tensor-geometry-placement 1`. It uses
ASCII with one space between tokens and a final LF. Readers also accept the
legacy, case-sensitive header `tg-placement 1`; writers never emit it. Both
headers use the same structure and proof semantics. A tighter byte or token
width limit may need adjustment for the longer canonical header.
The reader also accepts ASCII whitespace between tokens, including CRLF. It
rejects additional tokens after the last component. Labels, counts and slots
are unsigned minimal decimal integers, without leading zeroes; unsigned values
fit u128, and actual vector counts fit the receiver's usize. Signed integers
fit i128, use a leading minus only for a negative value, and forbid `-0`,
`+` and leading zeroes. A rational is two signed integer tokens: numerator
then positive denominator, reduced to lowest terms. Zero is `0 1`.

```text
document  := tensor-geometry-placement 1 domain
             sites site-count site{site-count}
             anchors anchor-count assignment{anchor-count}
             nodes node-count root-slot node{node-count}
             free free-count assignment{free-count}
             components component-count component{component-count}

domain    := distinct | relaxed
rational  := numerator denominator
point     := rational rational
assignment:= site point
node      := support-count site{support-count} operation
operation := unit
           | diagonal cardinality
           | lift child-slot
           | product child-count child-slot{child-count}
           | power child-slot multiplicity
           | block term-count (child-slot multiplicity){term-count}

component := weight-rational local-witness{node-count}
local-witness for diagonal := log2-lower-rational arc-count arc{arc-count}
local-witness for block    := (probability-rational log2-lower-rational){term-count}
                              arc-count arc{arc-count}
local-witness otherwise    := (no tokens)
arc       := positive-site negative-site end-point
```

Root sites, supports, anchors and free assignments are sorted by site label.
A free assignment appears for each unanchored root label; anchor and free
labels never overlap. A component follows node slot order even when some
local witnesses have no tokens. Components keep input order and arcs keep
their half-circle order. The format does not canonicalize mathematical
equivalences of different witnesses. Proof conditions on logarithms, force
arcs, mixtures and feasible positions are verified during replay, not trusted
from the parser.

`PlacementInterchangeLimits` covers bytes, tokens, token width, aggregate
witness items and logical parser/writer work. Counts and available tokens are
checked before reserving witness buffers. Rational tokens use fixed-width
integers with no dynamic limb allocation. The checked graph and independent
proof replay have their own graph, site, component, limb and work limits.
Exceeded limits, malformed syntax, unsupported version/schema, problem
mismatches and mathematical replay failures are distinct errors.

## External solver workflow

```sh
cargo run --locked --example placement_interchange -- --emit > placement-certificate.txt
# Change the witness and free coordinates, not the exact problem header.
cargo run --locked --example placement_interchange -- --check placement-certificate.txt
```

The example binds two binary wires from A through B to C, with A=(0,0) and
C=(4,0). Its initial rational point B=(2,3/2) independently certifies lower
4, feasible upper 5, gap at most 1.
