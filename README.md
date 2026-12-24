# tensor-geometry

[![GitHub stars](https://img.shields.io/github/stars/uberfap/tensor-geometry?style=flat-square&logo=github&label=Stars)](https://github.com/uberfap/tensor-geometry)
[![Latest stable release](https://img.shields.io/github/v/release/uberfap/tensor-geometry?sort=semver&style=flat-square&logo=github&label=Release)](https://github.com/uberfap/tensor-geometry/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-0066ee?style=flat-square)](https://github.com/uberfap/tensor-geometry/blob/main/LICENSE)
[![Rust checks](https://img.shields.io/github/actions/workflow/status/uberfap/tensor-geometry/ci.yml?branch=main&style=flat-square&label=Rust%20checks)](https://github.com/uberfap/tensor-geometry/actions/workflows/ci.yml)

[![tensor-geometry on crates.io](https://img.shields.io/crates/v/tensor-geometry?style=flat-square&logo=rust&label=tensor-geometry)](https://crates.io/crates/tensor-geometry)
[![Crate downloads](https://img.shields.io/crates/d/tensor-geometry?style=flat-square&label=Downloads)](https://crates.io/crates/tensor-geometry)
[![Rust API](https://img.shields.io/docsrs/tensor-geometry?style=flat-square&label=Rust%20API)](https://docs.rs/tensor-geometry)

**Exact tensor and linear algebra, planar cut analysis, and placement certificates in Rust**

Slice, reshape, or combine signed tensors; contract dense and sparse
tensor networks with explicitly checked shapes, schedules and output axis
order. Use exact prime-field entries, including unsigned 64-bit residues
larger than `i64::MAX`, or use the fixed-width and
bounded arbitrary-precision rational coefficients. Sparse numeric joins
do not allocate dense ambient arrays.

Compute exact matrix ranks, determinants, inverses and solutions over ℚ
or a validated prime field. Version 0.14.0 adds a complete dense
arbitrary-precision rational matrix workflow: solve rectangular systems,
obtain rank, a particular solution and a nullspace basis or a contradiction,
compute square determinants and inverses, and replay elementary row
operations against the trusted input. Reuse those coefficients directly in
rational tensor contraction. Existing fixed-width and prime-field APIs
remain opt-in and unchanged; they never silently widen or switch fields.

Use bounded signed integers or reconstruct an integer, fraction or
determinant from residues when a sufficient bound is available. Exchange
integer and pattern data through Matrix Market coordinate text and
independently verify existing rank, solve, inverse and placement claims
with their documented witness formats. The new arbitrary-precision row
operation replay is an in-memory interface, not a new text format.

For shared-index tensors, compute ranks and counts without constructing
entries. Supported planar models let you estimate spectral costs, enclose
cut integrals, and exchange rational anchored placement certificates that
a receiver can independently replay.

Compute Smith normal form and replay its integer operations. Reuse the
verified factors to obtain p-adic rank and error profiles or an exact
minimum-rank congruent integral lift. For tensor workflows, construct an exact
prime-field train in a supplied order, build fixed-order linear-code
trellises, or compute symbolic grouped determinant ranks. Conditional
two-error bounds apply to independent shared-index hypergraph tensors.

[API docs] · [Interactive project page] · [Runnable examples] · [Changelog] · [Roadmap](https://github.com/uberfap/tensor-geometry/blob/main/ROADMAP.md)

## Install

Stable release represented by this source:

```sh
cargo add tensor-geometry@=0.14.0
```

Install the exact version after its trusted registry publication; until
then 0.13.0 remains the previously verified stable fallback.

Requires Rust **1.85** or later. No production dependencies or unsafe Rust.
The Cargo package is `tensor-geometry` and the Rust import is `tensor_geometry`.
Versions published under the old name remain in the [adelica release archive].

## New in 0.14.0: exact rational tensor and matrix workflows

This feature release connects arithmetic, tensor execution and dense
exact linear algebra. The following five workflows are added in
0.14.0; the existing signed and prime-field APIs remain unchanged.

| Workflow | Start with | Checked result |
| --- | --- | --- |
| Fixed-width rational pair and network contraction | `RationalDenseTensor`, `RationalSparseTensor` | Reduced `LinearValue` coefficients; exact or intermediate-overflow error. |
| Wider-than-machine fractions and dense contraction | `BigRational`, `BigRationalDenseTensor`, `BigIntBudget` | Canonical signed numerator and positive denominator, independently budgeted limb arithmetic. |
| Sparse wide fractions, labeled networks and einsum | `BigRationalSparseTensor`, `EinsumNetwork` | Same-kind dense/sparse execution, exact cancellations and actual matched-product counts; no dense ambient allocation for sparse inputs. |
| Rectangular systems and complete affine solution sets | `solve_big_rational`, `replay_big_rational_linear_system` | Exact coefficient rank, increasing pivot columns, a particular vector and complete nullspace basis, or a contradiction row. |
| Square determinants and optional inverses | `analyze_big_rational_square`, `replay_big_rational_square`, `verify_big_rational_inverse` | Signed determinant, rank and explicit singularity; inverse in the same tensor storage if requested and nonsingular. |

Choose the explicit coefficient representation rather than relying on
automatic dispatch. The fixed-width rational APIs are useful when reduced
numerators and denominators fit signed i128; for wide data or intermediates
use `BigRational` explicitly. All network operands must have the same
coefficient representation and storage kind. Sparse execution does not
densify, while the planner still uses dense-model shape and operation-count
estimates and representable ambient offsets. The explicit work and buffer
limits are separate from the caller-owned cumulative limb/work/byte
budget. These budgets are not promises about peak memory, wall-clock time or
success for every mathematically valid input. Fraction-free elimination,
mixed storage, sparse linear solving and new certificate text formats
are outside this release.

### Exact fixed-width rational tensor execution

Version 0.14.0 adds `RationalDenseTensor` and `RationalSparseTensor`,
using the existing reduced `LinearValue` (signed i128 numerator and positive
i128 denominator) from the rational solver and inverse API. Pair contractions,
labeled networks and explicit-output einsum retain fractions exactly; sparse
joins omit canceled zeros without densifying. Checked intermediate overflow
returns an error even if a different evaluation order might fit.

[Rational tensor guide](https://github.com/uberfap/tensor-geometry/blob/v0.14.0/docs/rational-tensor-execution.md) ·
[Runnable inverse and solver example](https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/rational_tensor_execution.rs)

The following example contracts exact reduced fractions:

```rust
use tensor_geometry::explicit::{Limits, LinearValue, rational_tensor::RationalDenseTensor};

let q = |n, d| LinearValue::from_ratio(n, d).unwrap();
let limits = Limits::default();
let left = RationalDenseTensor::new(&[2], &[q(1, 2), q(1, 3)], limits).unwrap();
let right = RationalDenseTensor::new(&[2], &[q(2, 3), q(1, 2)], limits).unwrap();
let scalar = left.contract(&right, &[(0, 0)], limits).unwrap();
assert_eq!(scalar.entries(), &[q(1, 2)]);
```

The fixed-width APIs remain exact-or-error; they do not automatically
switch to arbitrary-precision arithmetic. See the separate scalar and dense
pair-contraction API below.

### Arbitrary-precision rational scalars and tensor networks

The checked `BigRational` type stores a reduced signed `BigInt` numerator
and positive denominator. Construct and format canonical decimal parts,
then add, subtract, multiply, divide or compare exactly with one shared
integer budget. Cross-cancellation reduces intermediate growth; numeric
ordering uses continued fractions without cross products.

`BigRationalDenseTensor` and `BigRationalSparseTensor` support checked pair
contraction, exact fixed-width rational lifting, axis permutation, dense/sparse
conversion and labeled network or explicit-output einsum execution. Sparse
joins use only matching stored coordinates and omit canceled coefficients,
without allocating ambient dense arrays. The metadata/buffer limits and
caller-shared integer arithmetic limits remain separate. An exhausted
limb, work or byte allowance returns an error, never a partial or approximate
result. Bounded dense rational linear-system solving is described below;
mixed storage remains future work.

[Arbitrary-precision rational guide](https://github.com/uberfap/tensor-geometry/blob/v0.14.0/docs/big-rational-tensor.md) ·
[Dense example](https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/big_rational_tensor.rs) ·
[Sparse network example](https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/big_rational_network.rs)

This example multiplies a rational coefficient wider than
i128 without narrowing:

```rust
use tensor_geometry::{big_rational::BigRational, bigint::{BigIntBudget, BigIntLimits},
    explicit::{Limits, big_rational_tensor::BigRationalDenseTensor}};

let budget = &mut BigIntBudget::new(BigIntLimits::default());
let limits = Limits::default();
let wide = "340282366920938463463374607431768211456";
let a = BigRational::parse_decimal_parts(wide, "3", budget).unwrap();
let three = BigRational::from_i128(3, 1, budget).unwrap();
let left = BigRationalDenseTensor::new(&[], &[a], limits, budget).unwrap();
let right = BigRationalDenseTensor::new(&[], &[three], limits, budget).unwrap();
let result = left.contract(&right, &[], limits, budget).unwrap();
assert_eq!(result.get(&[]).unwrap().to_decimal_parts(budget).unwrap(), (wide.into(), "1".into()));
```

A sparse network can cancel very wide coefficients without materializing
either dense operand. Here both stored terms contribute and the exact scalar
zero is represented without a stored entry:

```rust
use tensor_geometry::{big_rational::BigRational, bigint::{BigIntBudget, BigIntLimits},
    explicit::{Limits, big_rational_tensor::BigRationalSparseTensor},
    einsum::{EinsumNetwork, EinsumParseLimits},
    network_execute::{SparseNetworkLimits, SparseNetworkOrder}};

let budget = &mut BigIntBudget::new(BigIntLimits::default());
let limits = Limits::default();
let wide = BigRational::parse_decimal_parts("340282366920938463463374607431768211456", "3", budget).unwrap();
let negative = wide.checked_clone(budget).unwrap().into_negated();
let a = BigRationalSparseTensor::new(&[2], &[([0], wide), ([1], negative)], limits, budget).unwrap();
let c = BigRationalSparseTensor::new(&[2], &[
    ([0], BigRational::from_i128(3, 1, budget).unwrap()),
    ([1], BigRational::from_i128(3, 1, budget).unwrap()),
], limits, budget).unwrap();
let notation = EinsumNetwork::parse("i,i->", &[&[2], &[2]], EinsumParseLimits::default()).unwrap();
let result = notation.execute_big_rational_sparse(&[&a, &c], SparseNetworkOrder::Greedy,
    SparseNetworkLimits::default(), budget).unwrap();
assert!(result.tensor.get(&[]).unwrap().is_none());
assert_eq!(result.multiplied_pairs, 2);
```

### Arbitrary-precision rational rectangular systems

Solve a dense rectangular system over ℚ without narrowing to fixed-width
coefficients. The exact coefficient rank and pivot columns distinguish
unique, underdetermined, and inconsistent systems. A consistent result
contains a particular vector and a complete nullspace basis; an
inconsistent result identifies a contradiction row in the reduced system.
Replay checked elementary row operations against the trusted matrix and
right-hand side to independently derive the entire outcome, rather than
trusting a claimed rank or solution.

[Rational linear-system guide](https://github.com/uberfap/tensor-geometry/blob/v0.14.0/docs/big-rational-linear.md) ·
[Runnable solution and tensor multiply-back](https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/big_rational_linear.rs)

This example verifies both a particular solution and
the existence of one free direction in an exact rational system:

```rust
use tensor_geometry::{big_rational::BigRational, bigint::{BigIntBudget, BigIntLimits},
    explicit::{Limits, big_rational_tensor::BigRationalDenseTensor,
        big_rational_linear::{solve_big_rational, replay_big_rational_linear_system,
            BigRationalLinearStatus}}};

let budget = &mut BigIntBudget::new(BigIntLimits::default());
let limits = Limits::default();
let a = BigRational::parse_decimal_parts("1", "340282366920938463463374607431768211456", budget).unwrap();
let two = BigRational::from_i128(2, 1, budget).unwrap();
let twice = a.checked_mul(&two, budget).unwrap();
let matrix = BigRationalDenseTensor::new(&[1, 2], &[a, twice], limits, budget).unwrap();
let rhs = [BigRational::from_i128(3, 1, budget).unwrap()];
let result = solve_big_rational(&matrix, &rhs, limits, budget).unwrap();
let checked = replay_big_rational_linear_system(&matrix, &rhs, &result.operations, limits, budget).unwrap();
assert_eq!(result.outcome, checked.outcome);
assert_eq!(checked.outcome.rank, 1);
let BigRationalLinearStatus::Consistent(solution) = checked.outcome.status else { unreachable!() };
assert_eq!(solution.free_columns, vec![1]);
assert_eq!(solution.particular[0].to_decimal_parts(budget).unwrap(), ("1020847100762815390390123822295304634368".into(), "1".into()));
```

The solver is deterministic, resource-bounded Gauss–Jordan elimination
with independent reduced-form replay. It does not automatically switch
backends, promise fraction-free efficiency, or add a new interchange
format. Compare the replayed outcome with any external claim; the tape
does not encode a trusted problem identifier.

### Arbitrary-precision rational determinants and inverses

Compute the exact signed determinant and rank of a dense square rational
matrix, with an optional inverse in the existing tensor storage. The
checked elementary row-operation tape is independently replayable against
the trusted input. A verified full-rank reduced matrix is the identity:
its determinant is obtained from the swap parity and reciprocal product
of row scales. Replaying the same operations on the identity gives its
inverse. Singular matrices return determinant zero and explicit rank
without allocating an inverse.

[Square determinant and inverse guide](https://github.com/uberfap/tensor-geometry/blob/v0.14.0/docs/big-rational-square.md) ·
[Runnable example](https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/big_rational_square.rs)

This example independently checks the inverse of a nonintegral
matrix whose result exceeds machine-width rational storage:

```rust
use tensor_geometry::{big_rational::BigRational, bigint::{BigIntBudget, BigIntLimits},
    explicit::{Limits, big_rational_tensor::BigRationalDenseTensor,
        big_rational_linear::{analyze_big_rational_square, replay_big_rational_square,
            verify_big_rational_inverse, BigRationalSquareMode, BigRationalSquareInverse}}};

let budget = &mut BigIntBudget::new(BigIntLimits::default());
let limits = Limits::default();
let wide = BigRational::parse_decimal_parts("1", "340282366920938463463374607431768211456", budget).unwrap();
let matrix = BigRationalDenseTensor::new(&[1, 1], &[wide], limits, budget).unwrap();
let mode = BigRationalSquareMode::DeterminantAndInverse;
let result = analyze_big_rational_square(&matrix, mode, limits, budget).unwrap();
let checked = replay_big_rational_square(&matrix, &result.operations, mode, limits, budget).unwrap();
assert_eq!(result.outcome, checked.outcome);
let BigRationalSquareInverse::Invertible(inverse) = checked.outcome.inverse else { unreachable!() };
verify_big_rational_inverse(&matrix, &inverse, limits, budget).unwrap();
assert_eq!(inverse.entries()[0].to_decimal_parts(budget).unwrap(), ("340282366920938463463374607431768211456".into(), "1".into()));
```

All stages share explicit metadata and arithmetic limits. This is a
bounded dense row-elimination workflow, not a fraction-free speed or
sparse-matrix claim. The determinant-only and singular paths allocate no
identity buffer; the direct inverse verifier multiplies the trusted
matrix and supplied candidate exactly without allocating a dense
product. No existing certificate interchange format changes.

## New in 0.13.0: exact prime-field tensor execution

Store, contract and replay finite-field tensors without converting residues
to signed integers. Start with a checked field and either dense or sparse
storage, then use an axis-pair contraction, a labeled network, or an einsum
expression with the intended output order.

[Prime-field tensor API][prime-tensor-api] · [Prime-field tensor guide][prime-tensor-guide] ·
[Runnable inverse and solver example][prime-tensor-example]

`PrimeDenseTensor` stores row-major residues; `PrimeSparseTensor` stores
nonzero residues at sorted flat offsets. Both accept canonical `u64`
coefficients in a validated `PrimeField`, even when the prime exceeds
`i64::MAX`. Use `from_signed` for explicit reduction rather than passing
signed coefficients to a residue constructor.

In this example, the scalar dot product over F₇ is zero because
`2 × 3 + 3 × 5 = 21`. Dense pair contraction stores the scalar zero;
sparse einsum represents the same scalar by omitting the canceled entry:

```rust
use tensor_geometry::{
    einsum::{EinsumNetwork, EinsumParseLimits},
    explicit::{Limits, PrimeField, prime_tensor::PrimeDenseTensor},
    network_execute::{SparseNetworkLimits, SparseNetworkOrder},
};

let limits = Limits::default();
let field = PrimeField::new(7).unwrap();
let left = PrimeDenseTensor::new(field, &[2], &[2, 3], limits).unwrap();
let right = PrimeDenseTensor::new(field, &[2], &[3, 5], limits).unwrap();

let dense = left.contract(&right, &[(0, 0)], limits).unwrap();
assert_eq!(dense.entries(), &[0]);

let left_sparse = left.to_sparse(limits).unwrap();
let right_sparse = right.to_sparse(limits).unwrap();
let notation = EinsumNetwork::parse("i,i->", &[&[2], &[2]], EinsumParseLimits::default()).unwrap();
let sparse = notation.execute_prime_sparse(
    &[&left_sparse, &right_sparse],
    SparseNetworkOrder::Greedy,
    SparseNetworkLimits::default(),
).unwrap();
assert_eq!(sparse.tensor.get(&[]).unwrap(), 0);
assert!(sparse.tensor.entries().is_empty());
assert_eq!(sparse.multiplied_pairs, 2);
```

Use dense or sparse labeled execution for checked greedy, supplied, or
saved contraction orders. Restricted explicit-output einsum instead
preserves the written output order. All operands must share the same
field and storage kind. These prime-field APIs are separate from rational
tensor execution and do not support mixed storage or implicit coercion.
Repeated indices within one input, indices on more than two terms, and
broadcasting are outside the einsum
grammar. Sparse numeric joins do not densify, but the planner still
requires representable dense-model shape and operation-count estimates.
A work or allocation limit returns an error, not a partial tensor.

## Quick start: certify a congruent integral lift

The diagonal matrix with entries 6, 10 and 15 has Smith invariant factors
1, 30 and 30. Exactly one is not divisible by 30, so an integral matrix
with the same residues modulo 30 can attain rational rank one, and cannot
have rank zero.

```rust
use tensor_geometry::bigint::{BigInt, BigIntBudget, BigIntLimits};
use tensor_geometry::explicit::{DenseTensor, Limits, SmithNormalFormLimits};
use tensor_geometry::explicit::congruent_rank::{
    reconstruct_minimum_congruent_lift, verify_minimum_congruent_rank,
};

let limits = Limits::default();
let smith_limits = SmithNormalFormLimits::default();
let mut budget = BigIntBudget::new(BigIntLimits::default());
let matrix = DenseTensor::new(&[3, 3], &[6, 0, 0, 0, 10, 0, 0, 0, 15], limits)
    .unwrap()
    .flatten(&[true, false], limits)
    .unwrap();
let form = matrix.smith_normal_form(smith_limits, &mut budget).unwrap();
let factors = form.invariant_factors();
assert_eq!(factors.iter().map(|x| x.try_to_i128()).collect::<Vec<_>>(),
           [Some(1), Some(30), Some(30)]);
let modulus = BigInt::from_u64(30, &mut budget).unwrap();
let witness = form.congruent_rank_witness();
assert_eq!(verify_minimum_congruent_rank(
    (&matrix).into(), witness, &modulus, smith_limits, &mut budget,
).unwrap(), 1);
let lift = reconstruct_minimum_congruent_lift(
    (&matrix).into(), witness, &modulus, smith_limits, &mut budget,
).unwrap();
assert_eq!(lift.rank(), 1);
```

This is rank over the rationals of an integral representative, not rank
over a composite residue ring. The verifier replays the Smith operations
against the original matrix before using them.

## New in 0.12.0: exact algebra and tensor-network workflows

These six bounded workflows are available in the stable crate. Use the
linked guides or run `cargo run --locked --example NAME` from
the [0.12.0 source checkout](https://github.com/uberfap/tensor-geometry/tree/v0.12.0).

| Workflow | Runnable example | What it checks |
| --- | --- | --- |
| [Smith normal form and operation replay](https://github.com/uberfap/tensor-geometry/blob/v0.12.0/docs/smith-normal-form.md) | [`smith_normal_form`](https://github.com/uberfap/tensor-geometry/blob/v0.12.0/examples/smith_normal_form.rs) | Compute exact integral invariant factors and independently replay checked row and column operations. |
| [p-adic profiles and congruent integral lifts](https://github.com/uberfap/tensor-geometry/blob/v0.12.0/docs/congruent-rank.md) | [`congruent_rank`](https://github.com/uberfap/tensor-geometry/blob/v0.12.0/examples/congruent_rank.rs) | Use verified Smith data for exact valuations, symbolic optimal errors and bounded minimum-rank lifts modulo a supplied integer. No modulus factorization. |
| [Exact prime-field tensor trains](https://github.com/uberfap/tensor-geometry/blob/v0.12.0/docs/prime-tensor-train.md) | [`prime_tensor_train`](https://github.com/uberfap/tensor-geometry/blob/v0.12.0/examples/prime_tensor_train.rs) | Construct minimal bond dimensions in a supplied axis order and independently reconstruct the entries. General tree capacities are checked without synthesizing branching cores. |
| [Linear-code indicators and trellises](https://github.com/uberfap/tensor-geometry/blob/v0.12.0/docs/linear-code-trellises.md) | [`linear_code_trellis`](https://github.com/uberfap/tensor-geometry/blob/v0.12.0/examples/linear_code_trellis.rs) | Compute exact prime-power cut ranks, build a bounded minimal-state trellis in the supplied order, and replay membership or export signed zero-one sparse factors. No decoding or order search. |
| [Grouped determinant tensors and exterior multiplication](https://github.com/uberfap/tensor-geometry/blob/v0.12.0/docs/grouped-determinant-tensors.md) | [`grouped_determinant_tensor`](https://github.com/uberfap/tensor-geometry/blob/v0.12.0/examples/grouped_determinant_tensor.rs) | Compute signed exterior basis products, exact symbolic grouped determinant cut ranks and optional bounded sparse materializations. |
| [Conditional two-error hypergraph cut-rank bounds](https://github.com/uberfap/tensor-geometry/blob/v0.12.0/docs/hypergraph-approximation.md) | [`hypergraph_approximation`](https://github.com/uberfap/tensor-geometry/blob/v0.12.0/examples/hypergraph_approximation.rs) | Compute a conservative lower bound without materializing the reference tensor. The result assumes the stated arithmetic and norm bounds and does not verify a proposed decomposition. |

Separate regression coverage checks bounded integer arithmetic and reads
placement and linear-algebra certificate fixtures from prior releases.
The existing version 1 formats and default algorithms are unchanged.

## Quick start: run einsum directly on sparse inputs

Contract two sparse signed vectors into a scalar. The executor joins their
stored coordinates without allocating dense operands. Here only coordinate
2 matches, so the scalar is `-4 × 5 = -20`.

```rust
use tensor_geometry::{
    einsum::{EinsumNetwork, EinsumParseLimits},
    explicit::{Limits, SparseTensor},
    network_execute::{SparseNetworkLimits, SparseNetworkOrder},
};

let limits = Limits::default();
let left = SparseTensor::new(&[5], &[([0], 3), ([2], -4)], limits).unwrap();
let right = SparseTensor::new(&[5], &[([2], 5), ([4], 1)], limits).unwrap();
let dot = EinsumNetwork::parse(
    "i,i->",
    &[left.shape().extents(), right.shape().extents()],
    EinsumParseLimits::default(),
).unwrap();
let result = dot
    .execute_sparse(&[&left, &right], SparseNetworkOrder::Greedy, SparseNetworkLimits::default())
    .unwrap();

assert!(result.tensor.shape().extents().is_empty());
assert_eq!(result.tensor.get(&[]).unwrap(), -20);
assert_eq!(result.joined_products, 1);
```

See the [sparse einsum example][sparse-einsum-example] for a matrix product
with an explicit output order, or use the
[support-aware planner][sparsity-aware-example] to propose an alternative
order for labeled sparse inputs.

## Quick start: contract a dense network with einsum

This example multiplies two signed matrices and returns the product with the
axes reversed. The shared label `j` is summed; writing `ki` instead of `ik`
sets the output order, not the summation order.

```rust
use tensor_geometry::{
    einsum::{EinsumNetwork, EinsumParseLimits},
    explicit::{DenseTensor, Limits},
    network_execute::{DenseNetworkLimits, DenseNetworkOrder},
};

let storage = Limits::default();
let a = DenseTensor::new(&[2, 2], &[1, -2, 3, 4], storage).unwrap();
let b = DenseTensor::new(&[2, 3], &[5, 0, 2, 1, 6, -1], storage).unwrap();
let network = EinsumNetwork::parse(
    "ij,jk->ki",
    &[a.shape().extents(), b.shape().extents()],
    EinsumParseLimits::default(),
).unwrap();
let result = network
    .execute(&[&a, &b], DenseNetworkOrder::Greedy, DenseNetworkLimits::default())
    .unwrap();

assert_eq!(result.tensor.shape().extents(), &[3, 2]);
assert_eq!(result.tensor.entries(), &[3, 19, -12, 24, 4, 2]);
```

See the [einsum example][einsum-example] for saved-plan replay and scalar
output. If you have sparse operands, use the separate
[sparse network executor][sparse-network-example].

## Quick start: import and invert a sparse matrix

Read a Matrix Market coordinate matrix, compute its determinant, and obtain an
exact inverse. A singular result is relative to the field: this matrix is
invertible over ℚ but singular over F₂.

```rust
use tensor_geometry::explicit::{Field, MatrixMarketLimits, read_matrix_market};

let limits = MatrixMarketLimits::default();
let text = concat!(
    "%%MatrixMarket matrix coordinate integer general\n",
    "2 2 3\n",
    "1 1 2\n1 2 -1\n2 2 3\n",
);
let matrix = read_matrix_market(text, limits).unwrap();
assert_eq!(matrix.determinant(Field::Rational, limits.storage).unwrap(), 6);
assert_eq!(matrix.determinant(Field::F2, limits.storage).unwrap(), 0);

let inverse = matrix.inverse(Field::Rational, limits.storage).unwrap();
let top_right = inverse.get(0, 1).unwrap();
assert_eq!((top_right.numerator(), top_right.denominator()), (1, 6));
```

See the [Matrix Market][matrix-market-example] and
[exact matrix invariants][matrix-invariants-example] examples for canonical
output and modular inverses. Duplicate coordinates are rejected even if a
record has value zero; standalone zeros are omitted from sparse storage.

## Quick start: slice and contract a tensor

Take the first two columns of a signed matrix and contract them against a
weight vector. The product is summed exactly along the paired axes, with one
result per input row.

```rust
use tensor_geometry::explicit::{AxisSelection, DenseTensor, Limits};

let limits = Limits::default();
let data = DenseTensor::new(&[2, 3], &[1, 2, 9, 3, 4, 8], limits).unwrap();
let cols = [AxisSelection::All, AxisSelection::Range { start: 0, end: 2 }];
let selected = data.slice(&cols, limits).unwrap();
let weights = DenseTensor::new(&[2], &[5, -1], limits).unwrap();
let result = selected.contract(&weights, &[(1, 0)], limits).unwrap();

assert_eq!(result.shape().extents(), &[2]);
assert_eq!(result.entries(), &[3, 11]);
```

See the [slicing][indexing-example] and [contraction][contraction-example]
examples for sparse storage, fixed-axis selection, and row-major reshape.

## Quick start: exact rank, two fields

A cut groups tensor axes into the rows and columns of a matrix. The same
integer matrix below has rank **3 over ℚ** and **2 over F₂**. The field is an
explicit part of the calculation, not a fallback chosen by the library.

```rust
use tensor_geometry::explicit::{DenseTensor, Field, Limits};

let limits = Limits::default();
let tensor = DenseTensor::new(&[3, 3], &[1, 1, 0, 1, 0, 1, 0, 1, 1], limits).unwrap();
let matrix = tensor.flatten(&[true, false], limits).unwrap();
assert_eq!(matrix.rank(Field::Rational, limits).unwrap(), 3);
assert_eq!(matrix.rank(Field::F2, limits).unwrap(), 2);
```

## Choose a workflow

| If you want to… | Start with | Try `cargo run --locked --example …` |
| --- | --- | --- |
| Contract fixed-width rational tensors | [`rational_tensor`](https://docs.rs/tensor-geometry/0.14.0/tensor_geometry/explicit/rational_tensor/) | [`rational_tensor_execution`](https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/rational_tensor_execution.rs) |
| Contract bounded wide rational dense/sparse networks | [`big_rational_tensor`](https://docs.rs/tensor-geometry/0.14.0/tensor_geometry/explicit/big_rational_tensor/) | [`big_rational_tensor`](https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/big_rational_tensor.rs), [`big_rational_network`](https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/big_rational_network.rs) |
| Solve/replay exact rectangular rational systems | [`big_rational_linear`](https://docs.rs/tensor-geometry/0.14.0/tensor_geometry/explicit/big_rational_linear/) | [`big_rational_linear`](https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/big_rational_linear.rs) |
| Compute and verify wide rational determinants and inverses | [`analyze_big_rational_square`](https://docs.rs/tensor-geometry/0.14.0/tensor_geometry/explicit/big_rational_linear/fn.analyze_big_rational_square.html) | [`big_rational_square`](https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/big_rational_square.rs) |
| Contract exact dense or sparse tensors over a chosen prime | [`prime_tensor`][prime-tensor-api] or [`einsum`][einsum-api] | [`prime_tensor_execution`][prime-tensor-example] |
| Find and independently check integral Smith invariant factors | [`SmithNormalForm`](https://docs.rs/tensor-geometry/0.14.0/tensor_geometry/explicit/struct.SmithNormalForm.html) | [`smith_normal_form`](https://github.com/uberfap/tensor-geometry/blob/v0.12.0/examples/smith_normal_form.rs) |
| Compute p-adic ranks or a minimum-rank congruent integral lift | [`congruent_rank`](https://docs.rs/tensor-geometry/0.14.0/tensor_geometry/explicit/congruent_rank/) | [`congruent_rank`](https://github.com/uberfap/tensor-geometry/blob/v0.12.0/examples/congruent_rank.rs) |
| Construct or replay a prime-field tensor train and check tree capacities | [`prime_tensor_train`](https://docs.rs/tensor-geometry/0.14.0/tensor_geometry/explicit/prime_tensor_train/) | [`prime_tensor_train`](https://github.com/uberfap/tensor-geometry/blob/v0.12.0/examples/prime_tensor_train.rs) |
| Analyze a linear-code indicator or replay a fixed-order trellis | [`linear_codes`](https://docs.rs/tensor-geometry/0.14.0/tensor_geometry/explicit/linear_codes/) | [`linear_code_trellis`](https://github.com/uberfap/tensor-geometry/blob/v0.12.0/examples/linear_code_trellis.rs) |
| Multiply exterior basis elements or compute grouped determinant cut ranks | [`exterior`](https://docs.rs/tensor-geometry/0.14.0/tensor_geometry/explicit/exterior/) | [`grouped_determinant_tensor`](https://github.com/uberfap/tensor-geometry/blob/v0.12.0/examples/grouped_determinant_tensor.rs) |
| Check a conditional two-error bound on a hypergraph cut rank | [`hypergraph_approximation`](https://docs.rs/tensor-geometry/0.14.0/tensor_geometry/hypergraph_approximation/) | [`hypergraph_approximation`](https://github.com/uberfap/tensor-geometry/blob/v0.12.0/examples/hypergraph_approximation.rs) |
| Execute restricted sparse einsum or choose a support-aware order | [`einsum`][einsum-api] or [`network_plan`][network-plan-api] | [`sparse_einsum_network`][sparse-einsum-example], [`sparsity_aware_network`][sparsity-aware-example] |
| Work with bounded large integers or reconstruct an exact value from residues | [`bigint`][big-integer-api] or [`modular_reconstruction`][modular-reconstruction-api] | [`bounded_big_integer`][big-integer-example], [`modular_reconstruction`][modular-reconstruction-example] |
| Independently check a linear-algebra or exact rank claim | [`explicit`][explicit-api] | [`linear_algebra_certificate`][linear-algebra-certificate-example], [`rank_certificate`][rank-certificate-example] |
| Compute exact matrix invariants or solve over a chosen prime | [`PrimeField`][prime-field-api] | [`prime_field_linear_algebra`][prime-field-example] |
| Execute a pairwise sparse signed tensor network | [`network_execute`][network-execute-api] | [`sparse_network_execute`][sparse-network-example] |
| Write a dense contraction with explicit index notation | [`einsum`][einsum-api] | [`einsum_network`][einsum-example] |
| Replay an anchored placement certificate from another program | [`placement_interchange`][placement-interchange-api] | [`placement_interchange`][placement-interchange-example] |
| Add, subtract, scale, or multiply tensors entry by entry | [`explicit`][explicit-api] | [`explicit_algebra`][algebra-example] |
| Compute a determinant or inverse in a chosen field | [`explicit`][explicit-api] | [`exact_matrix_invariants`][matrix-invariants-example] |
| Import or export sparse Matrix Market data | [`explicit`][explicit-api] | [`matrix_market`][matrix-market-example] |
| Execute a labeled dense tensor network or replay its plan | [`network_execute`][network-execute-api] | [`tensor_network_execute`][network-execute-example] |
| Slice, reshape, or contract a dense or sparse tensor | [`explicit`][explicit-api] | [`explicit_indexing`][indexing-example], [`explicit_contraction`][contraction-example] |
| Compute a tensor's cut ranks or their min/max | [`explicit`][explicit-api] | [`explicit_rank_profile`][rank-profile-example] |
| Solve a system or find its nullspace basis | [`explicit`][explicit-api] | [`linear_solve`][linear-solve-example] |
| Compare tensor-network contraction orders without allocating entries | [`network_plan`][network-plan-api] | [`tensor_network_plan`][network-plan-example] |
| Measure and compare weighted wires on a finite metric | [`metric_wires`][metric-wires-api] | [`metric_wires`][metric-wires-example] |
| Flatten an explicit tensor and compute its exact rank | [`explicit`][explicit-api] | `explicit_flattening` |
| Reduce a sparse matrix before exact elimination | [`sparse_rank`][sparse-api] | `automatic_sparse_rank` |
| Compute ranks and counts without materializing entries | `TensorProduct` or an [`expression::Arena`][expression-api] | `expression_triangle` |
| Find a minimum-rank cut or bound its value | [Cut search](#minimum-rank-cuts) | `laminar_materialized_rank`, `automatic_minimum_rank`, `terminal_minimum_rank` |
| Measure planar cuts or explain a spectral gap | [Planar analysis](#planar-cuts-and-certified-geometry) | `certified_cut_mass`, `certified_planar_rank`, `explain_spectral_gap` |
| Check or improve a proposed anchored placement | [Placement certificates](#placement-certificates-and-search) | `placement_gap`, `multi_site_search`, `automatic_wire_lower` |

## Placement and cut workflows added in 0.7.0

| Workflow | API and guarantee |
| --- | --- |
| [Multi-site placement search][multi-site] | `search_anchored_multi_site_gap` checks nearby rational assignments against a supplied lower witness. A positive gap or an exhausted evaluation budget does not prove optimality. |
| [Automatic sparse-rank reduction][sparse-auto] | `sparse_rank::rank_automatically` tries leaves, cycles and bounded cubic pivots, then calls the bounded exact backend as needed. Ordinary rank dispatch is unchanged. |
| [Certified planar cut-rank integration][planar-integral] | `certified_planar_rank_integral` combines exact per-cut ranks with outward bounds on their Crofton masses and on the total for 2–64 distinct i32-coordinate sites. It does not certify spectral cost or a spectral gap. |
| [Terminal-constrained minimum rank][terminals] | `expression_minimum_rank_between` gives an exact lower bound and a rank attained by a feasible cut. A closed bracket proves the canonical constrained optimum. |
| [Automatic two-anchor lower witnesses][wire-lower] | `synthesize_two_anchor_wire_lower_witness` handles supported products of power-of-two wires with two distinct rational anchors at rational distance. It supplies a replayable lower witness and an optimal collision-relaxed placement, not a distinct-site minimizer. |

## Explicit tensors and sparse matrices

Dense entries are row-major. Sparse tensors use unique coordinates with
implicit zeros; duplicate coordinates and explicit zero entries are rejected.
Flattening preserves the original axis order within each side. The explicit
APIs also support checked axis permutations and dense/sparse conversion.
Use `explicit::materialize` to expand a supported structured expression in
its canonical 0/1 basis, subject to shape, work and storage limits. Signed,
prime-field, fixed-width rational and arbitrary-precision rational storage
have separate explicit constructors and coefficient types. The latter two
are added in 0.14.0.

For sparse matrices, `sparse_rank::rank` can decompose connected components,
eliminate leaves and recognize isolated cycles after field reduction.
`rank_automatically` also tries bounded cubic pivots. To inspect just the
reduction, `reduce_automatically` returns a rank offset and an exact
residual; the offset alone is not the input rank. You can also choose a
pivot explicitly with `explicit::cubic_pivot` or ask `explicit::choose_cubic_pivot`
to suggest one. A successful cubic pivot reduces the selected-field rank
by one while preserving the original matrix shape. Try `sparse_cycle_rank`
for a signed-cycle example or `sparse_cubic_choice` for one automatic pick.

All these rank paths support ℚ, F₂ and F₃. An exact computation can return
arithmetic overflow or hit a declared resource limit. Rational overflow
never silently changes the field. The explicit tensor APIs do not evaluate
general spectral functionals.

## Shared indices and structured expressions

In `TensorProduct`, an index with **d** possible values shared by labeled
sites contributes **h × log₂(d)**, where **h** is half the perimeter of
their planar convex hull. For a wire joining two sites, h is the distance
between them; a single site has h = 0. Costs add across independent indices.

Here all three sites of a 3–4–5 triangle share one bit, and A and B share
a separate four-valued index. The geometry is fixed, but which indices
cross the cut depends on the partition:

```rust
use tensor_geometry::{Point, TensorProduct};

let sites = [(0., 0.), (3., 0.), (0., 4.)].map(|(x, y)| Point::new(x, y).unwrap());
let mut tensor = TensorProduct::new(sites);
tensor.add_index(&[0, 1, 2], 2).unwrap();
tensor.add_index(&[0, 1], 4).unwrap();

assert_eq!(tensor.geometric_cost(), Some(12.0));
let isolate_first = tensor.cut_rank(&[true, false, false]).unwrap();
assert_eq!(isolate_first.factors(), &[2, 4]);
assert_eq!(isolate_first.checked_value(), Some(8));
let isolate_last = tensor.cut_rank(&[false, false, true]).unwrap();
assert_eq!(isolate_last.checked_value(), Some(2));
```

| Isolate | Exact rank |
| --- | ---: |
| A or B | 2 × 4 = 8 |
| C | 2 |

The shared bit costs 6 (the triangle's half-perimeter). The A–B wire costs
3 × 2 = 6, for a total of 12. The cut rank is the product of crossing
cardinalities for this independent model, not a method for arbitrary tensors.
Site IDs are separate from coordinates, so coincident `TensorProduct` sites
still have distinct tensor factors.

For geometry alone, use `shared_index_cost` if you already know the
half-perimeter, or `convex_hull`, `semiperimeter`, `site_cost` and
`product_cost` if you have coordinates:

```rust
use tensor_geometry::shared_index_cost;

assert_eq!(shared_index_cost(1.5, 2), Some(1.5));
assert_eq!(shared_index_cost(1.5, 4), Some(3.0));
```

```rust
use tensor_geometry::{Point, convex_hull, product_cost, semiperimeter, site_cost};

let rectangle = [(0., 0.), (3., 0.), (3., 4.), (0., 4.), (1., 1.)]
    .map(|(x, y)| Point::new(x, y).unwrap());
let wire = &rectangle[..2];

assert_eq!(convex_hull(&rectangle).len(), 4);
assert_eq!(semiperimeter(&rectangle), Some(7.0));
assert_eq!(site_cost(&rectangle, 4), Some(14.0));
assert_eq!(product_cost([(&rectangle[..], 4), (wire, 2)]), Some(17.0));
```

The hull excludes duplicate and interior points and points strictly between
edge endpoints. Its orientation tests are exact for the stored finite
binary64 coordinates; distances, logarithms and ordinary costs are estimates.
A nonempty constant index costs zero. An empty site set has no cost estimate;
an empty product costs zero.

### Expression DAGs and full-block sums

Use an `expression::Arena` for units, shared diagonals, explicit trivial
lifts, overlapping independent products, positive powers and counted
full-block sums. This arena rejects coincident site coordinates; the
anchored certificate APIs offer a separate collision-relaxed domain.
Build a reusable plan to share traversal across roots, or use
`plan_with_limits` to cap graph size. Exact invariants include local
dimensions, ambient and nonzero entry counts, supported squared Frobenius
norms and flattening ranks. They do not require dense materialization.

```rust
use tensor_geometry::{Point, expression::{Arena, InvariantLimits, Op, expression_cut_rank}};
use std::num::NonZeroU32;

let mut arena = Arena::new(vec![Point::new(0., 0.).unwrap(), Point::new(1., 0.).unwrap()]).unwrap();
let sites = [arena.site(0).unwrap(), arena.site(1).unwrap()];
let placement = arena.placement(&sites).unwrap();
let wire = arena.push(placement, Op::Diagonal { cardinality: NonZeroU32::new(2).unwrap() }).unwrap();
assert_eq!(arena.evaluate(wire).unwrap(), 1.);
let rank = expression_cut_rank(&arena, wire, &[true, false], InvariantLimits::default()).unwrap();
assert_eq!(rank.checked_value(), Some(2));
```

For a full-block sum at positive common scale Δ (the placement's
half-perimeter), with summand costs hⱼ and positive block counts mⱼ,
the spectral value is **Δ × log₂(Σⱼ mⱼ 2^(hⱼ/Δ))**. Blocks are distinct
at every site, even when a summand has a trivial local factor. Lift smaller
supports to the common placement first. The ordinary computation uses a
max-shifted logarithmic sum and returns zero when the placement collapses;
it estimates the spectral functional, not a cut rank. Ordinary untagged
sums and the zero tensor are outside this model.

```rust
use tensor_geometry::{Point, TensorProduct, spectral_direct_sum_cost};

let sites = [Point::new(0., 0.).unwrap(), Point::new(1., 0.).unwrap()];
let mut first = TensorProduct::new(sites);
let mut second = TensorProduct::new(sites);
first.add_index(&[0, 1], 2).unwrap();
second.add_index(&[0, 1], 8).unwrap();
assert!((spectral_direct_sum_cost(&[first, second]).unwrap() - 10_f64.log2()).abs() < 1e-14);
```

```rust
use tensor_geometry::{BlockSumRank, FrobeniusResidual, Point, TensorProduct, TwoErrorDecomposition,
    spectral_counted_direct_sum_cost};
use std::num::NonZeroU128;

let sites = [Point::new(0., 0.).unwrap(), Point::new(3., 0.).unwrap()];
let mut a = TensorProduct::new(sites);
let mut b = TensorProduct::new(sites);
a.add_index(&[0, 1], 2).unwrap();
b.add_index(&[0, 1], 4).unwrap();
let three = NonZeroU128::new(3).unwrap();
let two = NonZeroU128::new(2).unwrap();
let ra = a.cut_rank(&[true, false]).unwrap();
let rb = b.cut_rank(&[true, false]).unwrap();
let rank = BlockSumRank::from_weighted_ranks([(&ra, three), (&rb, two)]);
assert_eq!(rank.checked_value(), Some(14));
let cost = spectral_counted_direct_sum_cost(&[(&a, three), (&b, two)]).unwrap();
assert!((cost - 3. * 14_f64.log2()).abs() < 1e-13);

assert_eq!(b.nonzero_entry_count().checked_value(), Some(4));
assert_eq!(b.ambient_entry_count().checked_value(), Some(16));
assert_eq!(b.frobenius_norm(), Some(2.));
let diagnostics = b.evaluate_two_error_bound(TwoErrorDecomposition {
    residual: FrobeniusResidual::Absolute(0.),
    denominator_bits: 0,
    congruence_bits: 1,
}).unwrap();
assert_eq!(diagnostics.log2_reference_norm, 1.);
assert_eq!(diagnostics.log2_entry_count, 4.);
```

The counted example checks a separate exact block rank, 3 × 2 + 2 × 4 = 14.
Exact rank and size factors remain useful if conversion to a machine
integer overflows. Two-error diagnostics use the supplied decomposition
without proving its residual or entrywise arithmetic assumptions. They
require a strict α + β < 1 check; a result is an estimate, not a certificate
for the decomposition.

## Minimum-rank cuts

- **One specified cut:** use `TensorProduct::cut_rank` or
  `expression_cut_rank`. If `checked_value` cannot fit a rank, keep the
  `TensorProduct` factors or the expression rank’s exact integer limbs.
- **Small exhaustive scan:** `cuts` and `cut_extrema` reject an insufficient
  partition budget before scanning. There are 2^(n − 1) − 1 proper cuts
  up to complementation for n ≥ 1: already 524,287 at 20 sites.
- **Independent shared indices:** `TensorProduct::minimum_cut` uses a
  polynomial number of oracle scores to find the exact minimum, not the
  maximum. It keeps first-mask tie-breaking. Log-rank need not be submodular
  for a general expression DAG.
- **Structured expressions:** use the canonical laminar solver when
  overlapping effective supports are nested. The almost-laminar solver
  checks supplied exceptions or discovers them under a cap. Exceptions
  change the search, not the expression whose rank is minimized; cost can
  grow exponentially in their number.
- **Bounds when a canonical solution is not needed:** the pairwise
  minimum-rank routine combines exact lower bounds with actual ranks of
  tree cuts. Equal endpoints prove the value, not the canonical cut.
  For designated terminals, the separate conditioned routine can prove a
  canonical cut in the specified orientation when its bracket closes.

### Exhaustive extrema

The scan fixes site 0 on the false side, omits the all-false assignment,
and toggles site 1 fastest. The first cut wins a tie.

```rust
use tensor_geometry::{Point, TensorProduct};

let sites = [(0., 0.), (3., 0.), (0., 4.)].map(|(x, y)| Point::new(x, y).unwrap());
let mut tensor = TensorProduct::new(sites);
tensor.add_index(&[0, 1, 2], 2).unwrap();
tensor.add_index(&[0, 1], 4).unwrap();

assert_eq!(tensor.cut_count(), Some(3));
assert!(tensor.cut_extrema(2).is_err());
let cuts = tensor.cut_extrema(3).unwrap().unwrap();
assert_eq!(cuts.minimum.rank.checked_value(), Some(2));
assert_eq!(cuts.minimum.side, [false, false, true]);
assert_eq!(cuts.maximum.rank.checked_value(), Some(8));
```

### Laminar and almost-laminar search

Laminarity means any two overlapping effective supports are nested.
A violation produces a crossing-support error rather than a heuristic result.

```rust
use tensor_geometry::{Point, expression::{Arena, LaminarMinRankLimits, Op, expression_minimum_rank_laminar}};
use std::num::NonZeroU32;

let mut arena = Arena::new(vec![Point::new(0., 0.).unwrap(), Point::new(1., 0.).unwrap()]).unwrap();
let sites = [arena.site(0).unwrap(), arena.site(1).unwrap()];
let place = arena.placement(&sites).unwrap();
let wire = arena.push(place, Op::Diagonal { cardinality: NonZeroU32::new(3).unwrap() }).unwrap();
let plan = arena.plan(&[wire]).unwrap();
let cut = expression_minimum_rank_laminar(&plan, LaminarMinRankLimits::default()).unwrap().unwrap();
assert_eq!(cut.side, [false, true]);
assert_eq!(cut.rank.checked_value(), Some(3));
```

The supports AB and BC overlap without nesting. By supplying BC as an
exception, the solver verifies the remaining structure and still evaluates
**both** wires. The minimum is rank 2 for A | BC instead of rank 3 for
C | AB.

```rust
use std::num::NonZeroU32;
use tensor_geometry::{Point, expression::{
    Arena, LaminarMinRankLimits, Op, expression_minimum_rank_almost_laminar,
}};

let points = [(0., 0.), (1., 0.), (1., 1.)].map(|(x, y)| Point::new(x, y).unwrap());
let mut arena = Arena::new(points.to_vec()).unwrap();
let a = arena.site(0).unwrap();
let b = arena.site(1).unwrap();
let c = arena.site(2).unwrap();
let ab = arena.placement(&[a, b]).unwrap();
let bc = arena.placement(&[b, c]).unwrap();
let all = arena.placement(&[a, b, c]).unwrap();

let left = arena.push(ab, Op::Diagonal { cardinality: NonZeroU32::new(2).unwrap() }).unwrap();
let right = arena.push(bc, Op::Diagonal { cardinality: NonZeroU32::new(3).unwrap() }).unwrap();
let root = arena.push(all, Op::Product { children: vec![left, right] }).unwrap();

let plan = arena.plan(&[root]).unwrap();
let cut = expression_minimum_rank_almost_laminar(
    &plan, &[bc], LaminarMinRankLimits::default(),
).unwrap().unwrap();

assert_eq!(cut.side, [false, true, true]); // A | BC
assert_eq!(cut.rank.checked_value(), Some(2));
```

Try `laminar_materialized_rank` for a comparison against exhaustive cuts
and explicit ranks over all three fields, or `minimum_rank_certificate` to
see a closed bound and an open one.

## Planar cuts and certified geometry

Project the sites onto a line. Each independent index contributes its
projected width times log₂(d). Equivalently, sweep a cut through the
projection gaps and sum each gap length times the log-rank of its partition.
Tied projections move together. By Cauchy's perimeter formula, half the
angular integral on [0, π) recovers the geometric cost. The midpoint
discretization error in exact arithmetic is at most π² × cost / (8N) for
N steps; floating-point rounding is additional.

```rust
use tensor_geometry::{Direction, Point, TensorProduct};

let sites = [(0., 0.), (3., 0.), (0., 4.)].map(|(x, y)| Point::new(x, y).unwrap());
let mut t = TensorProduct::new(sites);
t.add_index(&[0, 1, 2], 2).unwrap();
t.add_index(&[0, 1], 4).unwrap();

let horizontal = Direction::new(1., 0.).unwrap();
assert_eq!(t.directional_cost(horizontal), Some(9.));
assert_eq!(t.swept_cost(horizontal), Some(9.));
assert_eq!(t.swept_cost(Direction::new(0., 1.).unwrap()), Some(4.));
assert!((t.midpoint_cost(4096).unwrap() - 12.).abs() < 0.004);
```

For a prescribed cut, [`certified_planar_cut_mass`][cut-mass] decides strict
separation exactly and encloses the line measure. Exact support information
can survive an unresolved enclosure. The [MST-backed planar κ analyzer][kappa] reports
a geometry-only comparison factor and witnesses for up to 64 distinct
i32-coordinate sites. Try `projection_cut_check`, `certified_cut_mass`, or
`planar_kappa_bench` from the checkout.

### Certified integrated cut rank

`certified_planar_rank_integral` computes the sum of each positive cut's
Crofton mass times log₂ of its exact expression rank. At sites 0, 2, 5 and 9
on a line, a binary wire from 0 to 5 and a quaternary wire from 2 to 9 give
successive ranks 2, 8 and 4, with masses 2, 3 and 4. The integral is 19.

```rust
use std::num::NonZeroU32;
use tensor_geometry::{Point, expression::{Arena, Op, certified_planar_rank_integral}};

let points = [0., 2., 5., 9.].map(|x| Point::new(x, 0.).unwrap());
let mut arena = Arena::new(points.to_vec()).unwrap();
let [a, b, c, d] = std::array::from_fn(|i| arena.site(i).unwrap());
let ac = arena.placement(&[a, c]).unwrap();
let bd = arena.placement(&[b, d]).unwrap();
let all = arena.placement(&[a, b, c, d]).unwrap();
let wire = |n| Op::Diagonal { cardinality: NonZeroU32::new(n).unwrap() };
let binary = arena.push(ac, wire(2)).unwrap();
let quaternary = arena.push(bd, wire(4)).unwrap();
let root = arena.push(all, Op::Product { children: vec![binary, quaternary] }).unwrap();

let report = certified_planar_rank_integral(&arena, root, Default::default()).unwrap();
let interval = report.integrated_log_cut_rank;
assert!(interval.lower() <= 19.0 && 19.0 <= interval.upper());
```

The returned interval certifies this integral, not the spectral value or
the difference between the two. A positive cut can have an interval with
lower endpoint zero.

### Spectral gaps, enclosures and sensitivity

`spectral_gap_diagnostics` reports estimated costs separately from exact
equality or mismatch witnesses. For the full-block sum of padded binary
AB and AC wires on the 3–4–5 triangle, the singleton ranks are 4, 3, 3 and
their cut masses are 1, 2, 3. Spectral cost is about 9.51443; integrated
log-rank is about 9.92481. Try `explain_spectral_gap` to inspect the roughly
0.41038 difference. Two identical AB blocks attain equality at 9.

```rust
use tensor_geometry::{Point, expression::{Arena, Op, SpectralGapEquality, SpectralGapLimits, spectral_gap_diagnostics}};
use std::num::NonZeroU32;

let mut arena = Arena::new(vec![Point::new(0., 0.).unwrap(), Point::new(1., 0.).unwrap()]).unwrap();
let sites = [arena.site(0).unwrap(), arena.site(1).unwrap()];
let placement = arena.placement(&sites).unwrap();
let wire = arena.push(placement, Op::Diagonal { cardinality: NonZeroU32::new(2).unwrap() }).unwrap();
let report = spectral_gap_diagnostics(&arena, wire, SpectralGapLimits::default(), None).unwrap();
assert!(matches!(report.equality, SpectralGapEquality::Equal));
assert_eq!(report.cuts[0].rank.checked_value(), Some(2));
```

For rigorous numerical bounds, opt in to `certified_costs` for supported
distances, half-perimeters, logarithms and expression costs. An unresolved
upper bound is different from proved overflow or budget exhaustion.

```rust
use tensor_geometry::{Point, certified_costs::distance};

let origin = Point::new(0., 0.).unwrap();
let point = Point::new(3., 4.).unwrap();
let enclosure = distance(origin, point).unwrap();
assert_eq!(enclosure.lower(), 5.);
assert_eq!(enclosure.upper(), 5.);
```

`certified_two_term_gap` covers a separate, restricted small-site class.
An interval containing zero does not establish equality. Use
`certified_triangle` to see a positive gap enclosure.
`ExpressionPlan::sensitivity` estimates grouped block policies, sensitivities
and the effect of reusing a matching policy on a new placement.
`ExpressionSensitivity::coordinate_gradient` estimates derivatives at
supported distinct-site placements. These are not interval certificates;
try `expression_movement` and `expression_anchored_gradient`.

## Placement certificates and search

Fix rational anchors, then keep the two sides of the optimality argument
separate:

1. **Lower bound:** `verify_anchored_lower_bound` checks a rational witness,
   including its force balance at free sites. It bounds the infimum without
   exhibiting a placement.
2. **Feasible upper bound:** `verify_anchored_placement_gap` independently
   checks a proposed rational placement and encloses its cost from above
   for supported expressions.
3. **Gap:** the difference bounds the candidate's possible suboptimality.
   Matching certified endpoints prove attainment **in the chosen domain**.
   A positive gap is not a proof of optimality or nonattainment.

`cargo run --locked --example placement_gap` gives a hand-checkable
case: with two binary wires between anchors four units apart, the
midpoint has certified bounds [4, 4], while the off-axis candidate
has bounds [4, 5]. Pass rational coordinates with
`cargo run --locked --example placement_gap -- 2 3/2`.
Run `cargo run --locked --example anchored_certificate` for examples of a
minimizer and an unattained infimum; the [certificate guide][certificates]
explains the distinction.

The [single-site search][single-site] and [multi-site search][multi-site]
check nearby rational candidates under caller-set limits. They use a
supplied lower witness and can stop before finding an optimum.
The separate [two-anchor wire synthesizer][wire-lower] constructs a lower
witness automatically in its supported class. In its example, the
collision-relaxed optimum is 5, while a distinct midpoint costs 15/2.
A relaxed lower bound can bound the distinct problem, but a relaxed
optimizer is not a distinct-site attaining placement.

## Guarantees and limits

- **Exact** ranks, counts, comparisons and supported structural witnesses
  are not rounded. Some are represented by factors or bounded limbs
  rather than a single machine integer.
- **Certified** intervals enclose the stated mathematical quantity on the
  supported input. Rounded input coordinates are not replaced with the
  original real values. Not all expression classes have a certificate.
- **Estimated** costs, gradients and ordinary numerical diagnostics are
  binary64 calculations. Very small values and closely spaced coordinates
  can lose precision; do not treat them as certified endpoints.
- Budgets govern the stated work, sizes or buffers, not elapsed time or
  total process memory. Read each API's limits and whether it returns
  a valid open bracket, a best checked candidate or a typed error.

## Exact numerical and sparse workflows added in 0.11.0

These six opt-in workflows remain available. Run the linked examples
with `cargo run --locked --example NAME` from the stable source checkout.

The placement certificate writer now uses `tensor-geometry-placement 1`.
The reader still accepts `tg-placement 1` with the same v1 grammar. If the
receiver uses 0.10.0, send legacy-header text: that reader does not accept
the new output header.

| If you want to… | Example | Exact guarantee and scope |
| --- | --- | --- |
| Compute with bounded arbitrary-precision signed integers | [`bounded_big_integer`][big-integer-example] | Checked arithmetic, decimal interchange, and explicit limb, work, and byte budgets. This does not widen existing tensor coefficients or change existing solver dispatch. |
| Reconstruct exact values from prime-field residues | [`modular_reconstruction`][modular-reconstruction-example] | Chinese remainder reconstruction of bounded signed integers or fractions, with independently checkable residue replay; an opt-in determinant path uses caller-supplied primes and a proved bound. Too little modulus information is not a result. |
| Execute explicit einsum notation directly on sparse inputs | [`sparse_einsum_network`][sparse-einsum-example] | Check signed sparse operands and a pairwise schedule, then return canonical sparse entries in the written output order without densifying. The same restricted syntax applies; there is no mixed dense and sparse execution. |
| Choose a contraction order using stored sparse support | [`sparsity_aware_network`][sparsity-aware-example] | Optional checked plan for labeled sparse signed operands, with exact original-pair match counts and conservative intermediate bounds. It neither changes the default order nor guarantees an optimal or executable order. |
| Check a linear system or inverse witness from another solver | [`linear_algebra_certificate`][linear-algebra-certificate-example] | Independently verify a solution, inverse, or inconsistency witness against the original matrix and field. Versioned text binds the original problem; a solution witness does not prove uniqueness or rank. |
| Certify an exact matrix rank from independent witnesses | [`rank_certificate`][rank-certificate-example] | An invertible minor proves a lower bound; a checked column-span relation proves an upper bound. Equality alone proves exact rank. Modular evidence gives only a lower bound on rational rank. These rank witnesses are in-memory and separate from the linear-algebra interchange format. |

On 96 deterministically seeded three-matrix chains, the optional support-aware
order used 5,087 matched products in total versus 5,162 for the dimension-only
order. It used fewer products in 22 cases, tied in 67, and used more in 7.
Both had a peak of 80 stored entries in a single tensor. These are counts on
that fixture, not timings, resident-memory figures, or a general speedup claim.

## Field, network, and certificate workflows added in 0.10.0

Run a linked example with `cargo run --locked --example NAME` from the
current stable source checkout.

| Task | Example | Exact guarantee and scope |
| --- | --- | --- |
| Use a caller-chosen prime field for matrix operations | [`prime_field_linear_algebra`][prime-field-example] | Validate an unsigned 64-bit prime for bounded exact rank, determinant, inverse, solve, and nullspace operations. The existing ℚ, F₂, and F₃ APIs are unchanged. Modular rank is a lower bound for rational rank, not its reconstruction. These endpoints are not modular tensor contraction or constant-time cryptographic APIs. |
| Execute a sparse signed tensor network | [`sparse_network_execute`][sparse-network-example] | Run a checked pairwise schedule without dense intermediates. Each materialized coefficient must fit `i64`, and cumulative sparse work and storage are bounded. Actual nonzero join products are separate from the planner's dense-model counts, which must also fit; greedy planning is not a sparse-work optimizer. |
| Execute a dense contraction described by einsum | [`einsum_network`][einsum-example] | Parse explicit-output notation, check shapes, and return every open axis once in the written order. Labels are single case-sensitive ASCII letters. Traces, broadcasting, ellipses, and labels on more than two operands are not supported. |
| Exchange anchored placement certificates | [`placement_interchange`][placement-interchange-example] | Read or write versioned text containing rational witnesses and free-site coordinates. Replay checks it against the receiver's independently supplied problem and feasibility domain and recomputes both bounds. The file cannot choose a different domain or assert a gap. This is not a format for rank or solve witnesses. |

## Matrix and network tools added in 0.9.0

Run the linked examples with `cargo run --locked --example NAME` from the
current stable source checkout.

| Task | Example | Exact guarantee and scope |
| --- | --- | --- |
| Combine signed explicit tensors | [`explicit_algebra`][algebra-example] | Checked addition, subtraction, elementwise multiplication, and scaling. Binary inputs have the same shape; there is no broadcasting. Sparse results remain canonical without densification. |
| Compute a determinant or inverse | [`exact_matrix_invariants`][matrix-invariants-example] | Use a square integral input over ℚ, F₂, or F₃. An inverse contains exact rational values or modular residues and uses bounded dense scratch and output, even for sparse input. Singularity differs from budget or arithmetic failure. |
| Exchange sparse matrices as text | [`matrix_market`][matrix-market-example] | Read bounded Matrix Market coordinate integer or pattern data, including lower-triangle symmetric input. Write canonical general integer coordinate text. Array, real, complex, skew-symmetric, and Hermitian inputs are not supported. |
| Execute a labeled dense tensor network | [`tensor_network_execute`][network-execute-example] | Run a greedy, supplied, or saved pairwise schedule. Results follow ascending open-label order. Each materialized intermediate must fit `i64`; one schedule can overflow when another succeeds. Execution is bounded and greedy planning is not guaranteed optimal. |

## Exact tensor workflows added in 0.8.0

Run the linked examples with `cargo run --locked --example NAME` from the
current stable source checkout. These workflows remain available in 0.11.0.

| Task | Example | Exact guarantee and scope |
| --- | --- | --- |
| Slice and reshape an explicit tensor | [`explicit_indexing`][indexing-example] | Keep whole axes, nonempty half-open ranges, or fixed coordinates. Reshape preserves row-major order; neither operation densifies sparse data. |
| Contract two explicit tensors | [`explicit_contraction`][contraction-example] | Sum signed products across paired axes. Successful results contain exact `i64` coefficients; overflow or exhausted limits are typed errors. |
| Profile explicit cut ranks | [`explicit_rank_profile`][rank-profile-example] | Compute the ranks of proper bipartitions or just their extrema over ℚ, F₂, or F₃, under one shared work budget. |
| Solve an exact linear system | [`linear_solve`][linear-solve-example] | Return a particular solution and nullspace basis, or prove inconsistency, over ℚ, F₂, or F₃. |
| Plan tensor-network contractions | [`tensor_network_plan`][network-plan-example] | From dimensions alone, count dense arithmetic operations and peak entries in a single tensor for a checked order. Greedy planning does not guarantee a globally optimal order. |
| Analyze weighted wires on a finite metric | [`metric_wires`][metric-wires-example] | Compare distance-weighted costs and compute cut ranks for products of independent two-site power-of-two wires. |

## Run locally

Run the stable examples from the 0.14.0 source checkout:

```sh
git clone --branch v0.14.0 https://github.com/uberfap/tensor-geometry.git
cd tensor-geometry
cargo test --locked
cargo run --locked --example explicit_flattening
cargo run --locked --example certified_planar_rank
cargo run --locked --example placement_gap
cargo doc --locked --no-deps --open
```

From the same source checkout, run the five new rational examples:

```sh
cargo run --locked --example rational_tensor_execution
cargo run --locked --example big_rational_tensor
cargo run --locked --example big_rational_network
cargo run --locked --example big_rational_linear
cargo run --locked --example big_rational_square
```

For a cut-scan benchmark with known extrema, run
`cargo run --locked --release --example cut_scan`. For the development tree,
see [Contributing] and the [issue tracker].
To migrate an older adelica project, update the Cargo package name to
`tensor-geometry` and Rust imports from `adelica::` to `tensor_geometry::`.

## Development case studies

The [reproducible integral homology and torsion application](https://github.com/uberfap/tensor-geometry/blob/main/docs/research/homology-benchmark.md)
combines the existing sparse contraction, Smith normal form, independent
witness replay and prime-field ranks. It verifies five finite complexes,
including torsion in a real projective plane and Klein bottle, against
an independent standard-library oracle. Run
`cargo run --locked --release --example simplicial_homology` from the
development source checkout; this example is not in the published 0.14.0
archive.

The [lattice partition function benchmark](https://github.com/uberfap/tensor-geometry/blob/main/docs/research/lattice-partition-benchmark.md)
computes exact graph-coloring counts and weighted spin sums using the
existing sparse tensor networks, compares three contraction orders, and
reconstructs a wider-than-i64 result from validated prime fields. An
independent row-transfer oracle and direct wide-rational network confirm
the count. Run `cargo run --locked --release --example lattice_partition`
from the development checkout.

The development-only [shape-capped sparse planning comparison](https://github.com/uberfap/tensor-geometry/blob/main/docs/research/sparse-shape-planning.md)
adds an opt-in tighter support bound and maximum single-tensor ambient
volume. On one 4×6 coloring lattice the capped plan avoids a large
regression of the original support heuristic, but can still lose to
dimension-first; a 5×6 case reports a greedy cap failure despite a feasible
dimension schedule. It does not change default planning.
Run `cargo run --locked --release --example lattice_partition -- --compare-shape-plans`
from the development checkout.

The [exact code weight-enumerator case study](https://github.com/uberfap/tensor-geometry/blob/main/docs/research/code-weight-enumerator.md)
uses existing fixed-order linear-code trellises and sparse transfer
networks to count all binary and ternary Hamming weights independently of
direct word enumeration. It reproduces a public `[29,9,13]` code without
claiming a new bound, checks four MacWilliams dual pairs and verifies wide
integer coefficients for a 25-block example. Run
`cargo run --locked --release --example code_weight_enumerator`
from this development checkout.

The development-only [graph spanning-tree and critical-group application](https://github.com/uberfap/tensor-geometry/blob/main/docs/research/graph-spanning-trees.md)
adds an opt-in validated Laplacian-minor determinant bound. It derives
the diagonal product from checked matrix structure rather than trusting
an external bound, reduces the number of modular evaluations on several
graphs, and independently verifies spanning-tree counts, residues and
small Smith factors. Run
`cargo run --locked --release --example graph_spanning_trees`
from this development checkout. Generic determinant reconstruction is unchanged.

## Mathematical references

Both volumes of *Arithmetic Tensor Geometry* are AI-authored, credited to
GPT-6.3 Astra, and revised December 2026. Neither volume has been independently
reviewed as a complete book:

- [Volume I: Multilinear algebra and Diophantine approximation](https://drive.google.com/file/d/1FOS-PoFtr0YxukRdV9SvJzzu4BUJVFJT/view)
- [Volume II: The modular plane](https://drive.google.com/file/d/1h-fTkHzh8B8temB1gvj5s6GIDwRd7Wma/view)

[Shared folder with both PDFs and TeX sources](https://drive.google.com/drive/mobile/folders/1e5Yf121oOEzIHhhOHv9O85xL77fxs7Pi).

See also OpenAI, [*Arithmetic tensor geometry*][reference] (December 11, 2026).
This crate independently implements selected finite workflows. Its tests do
not independently validate the volumes' main research results.

## License

[MIT][license] © 2026 uberfap.

[prime-tensor-api]: https://docs.rs/tensor-geometry/0.14.0/tensor_geometry/explicit/prime_tensor/
[prime-tensor-guide]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/docs/prime-tensor-execution.md
[prime-tensor-example]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/prime_tensor_execution.rs
[API docs]: https://docs.rs/tensor-geometry/0.14.0/tensor_geometry/
[Interactive project page]: https://uberfap.github.io/tensor-geometry/
[Runnable examples]: https://github.com/uberfap/tensor-geometry/tree/v0.14.0/examples
[Changelog]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/CHANGELOG.md
[adelica release archive]: https://crates.io/crates/adelica/versions
[explicit-api]: https://docs.rs/tensor-geometry/0.14.0/tensor_geometry/explicit/
[sparse-api]: https://docs.rs/tensor-geometry/0.14.0/tensor_geometry/sparse_rank/
[expression-api]: https://docs.rs/tensor-geometry/0.14.0/tensor_geometry/expression/
[multi-site]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/docs/multisite-placement-search.md
[sparse-auto]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/docs/automatic-sparse-rank.md
[planar-integral]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/docs/certified-planar-rank-integral.md
[terminals]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/docs/terminal-minimum-rank.md
[wire-lower]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/docs/automatic-wire-lower.md
[cut-mass]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/docs/certified-cut-mass.md
[kappa]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/docs/research/planar-kappa-reference.md
[certificates]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/docs/anchored-certificates.md
[single-site]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/docs/placement-search.md
[network-plan-api]: https://docs.rs/tensor-geometry/0.14.0/tensor_geometry/network_plan/
[metric-wires-api]: https://docs.rs/tensor-geometry/0.14.0/tensor_geometry/metric_wires/
[indexing-example]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/explicit_indexing.rs
[contraction-example]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/explicit_contraction.rs
[rank-profile-example]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/explicit_rank_profile.rs
[linear-solve-example]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/linear_solve.rs
[network-plan-example]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/tensor_network_plan.rs
[metric-wires-example]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/metric_wires.rs
[network-execute-api]: https://docs.rs/tensor-geometry/0.14.0/tensor_geometry/network_execute/
[algebra-example]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/explicit_algebra.rs
[matrix-invariants-example]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/exact_matrix_invariants.rs
[matrix-market-example]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/matrix_market.rs
[network-execute-example]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/tensor_network_execute.rs
[prime-field-api]: https://docs.rs/tensor-geometry/0.14.0/tensor_geometry/explicit/struct.PrimeField.html
[einsum-api]: https://docs.rs/tensor-geometry/0.14.0/tensor_geometry/einsum/
[placement-interchange-api]: https://docs.rs/tensor-geometry/0.14.0/tensor_geometry/expression/placement_interchange/
[prime-field-example]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/prime_field_linear_algebra.rs
[sparse-network-example]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/sparse_network_execute.rs
[einsum-example]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/einsum_network.rs
[placement-interchange-example]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/placement_interchange.rs
[Contributing]: https://github.com/uberfap/tensor-geometry/blob/main/CONTRIBUTING.md
[issue tracker]: https://github.com/uberfap/tensor-geometry/issues
[reference]: https://github.com/openai/math/tree/main/preprints/Arithmetic-tensor-geometry-December-11-2026
[license]: https://github.com/uberfap/tensor-geometry/blob/main/LICENSE
[big-integer-api]: https://docs.rs/tensor-geometry/0.14.0/tensor_geometry/bigint/
[modular-reconstruction-api]: https://docs.rs/tensor-geometry/0.14.0/tensor_geometry/modular_reconstruction/
[big-integer-example]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/bounded_big_integer.rs
[modular-reconstruction-example]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/modular_reconstruction.rs
[sparse-einsum-example]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/sparse_einsum_network.rs
[sparsity-aware-example]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/sparsity_aware_network.rs
[linear-algebra-certificate-example]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/linear_algebra_certificate.rs
[rank-certificate-example]: https://github.com/uberfap/tensor-geometry/blob/v0.14.0/examples/rank_certificate.rs
