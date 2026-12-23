# Bounded arbitrary-precision rational arithmetic and tensor execution

The existing fixed-width `LinearValue` and rational dense/sparse network APIs
remain unchanged. Use [BigRational](../src/big_rational.rs) when inputs or
intermediate numerators and denominators need more than i128.

A fraction stores two checked `BigInt` values: a signed numerator and
strictly positive denominator, reduced by their greatest common divisor.
Zero is always 0/1. `from_ratio` accepts borrowed integer components
(including negative denominators), `from_i128` accepts signed machine-width
components, and `from_integer` embeds a checked integer. A zero denominator
returns `BigIntError::DivisionByZero`. Decimal parts use the existing
canonical integer text grammar; signs and common factors are normalized on
input, and output consists of two canonical decimal strings. The type
deliberately has no allocating Clone, implicit Display, or arithmetic
operators. Borrowed component inspection and equality are unbudgeted;
use the explicit checked methods for allocations and numeric ordering.

Addition and subtraction reduce shared denominator factors before forming
the numerator; the remaining removable factors can only divide the common
denominator GCD. Multiplication and division cross-cancel numerator against
denominator (or divisor numerator and the two denominators for division)
before multiplying. Division and reciprocal reject zero. Comparison uses
successive integer quotients and remainders with alternating order, so it
does not require potentially much larger cross products. Negative values
reverse the comparison of their magnitudes.

All integer arithmetic, limb copies, and conversion scratch consume a
caller-owned `BigIntBudget`. Once scalar admission begins, a checked call
charges at least one logical work unit, even for zero or an immediate
identity. A failed delegated constructor can reject before reaching scalar
admission. Each operand
must fit the limb cap, including operands of a computation that would return
zero. Integer intermediates also obey that cap; a valid fraction may
still fail because its temporary products or sums exceed the specified
limb bound or cumulative work/byte allowance. Failed operations return
no partial value and do not modify borrowed operands. Successful charges
are not refunded on a later failure. Budgets are logical limits, not timing
or peak-memory promises.

## Dense arbitrary-precision pair contraction

`explicit::big_rational_tensor::BigRationalDenseTensor` stores checked
row-major arbitrary-precision fractions with positive extents (empty shape
is one scalar). Construct it from borrowed coefficients or explicitly
lift a `RationalDenseTensor` using `from_fixed`. Both copy coefficients
using the shared integer budget. `get` and `entries` return references and
never copy integer limbs.

Call `contract` with the usual (left axis, right axis) pairs. Paired extents
must be equal and no axis may be repeated. Output axes are unpaired left
axes followed by unpaired right axes, in original order. Empty pairs give
the outer product. Contracting all axes gives a scalar. Each output sums
products in the checked shared-coordinate order.

The per-call explicit tensor limits admit shape, metadata, coordinate work
and buffers of coefficient headers. Separately, the caller's cumulative
`BigIntBudget` covers every allocated numerator/denominator limb buffer,
arithmetic scratch and scalar operation throughout construction and
contraction. The limits are independent, their byte usages should not be
confused with peak resident memory, and borrowed inputs do not count as
new allocations. Shape/entry admission happens before multiplying;
arithmetic limits are enforced during evaluation. A failure returns no
tensor. The error distinguishes metadata/storage, contraction validation
and integer arithmetic.

## Sparse storage and non-densifying contraction

`BigRationalSparseTensor` accepts arbitrary-order nonzero coordinate entries
and rejects duplicates, invalid coordinates and explicit zero. Its
canonical nonzero row-major offsets are sorted. The ambient volume must fit
`usize`, including for sparse tensors, but is not allocated. For a checked
coordinate, `get` returns a borrowed coefficient or `None` if it is the
implicit rational zero; inspecting absence allocates no denominator.
`from_fixed` lifts an existing fixed-width sparse rational tensor without
densifying. Explicit `to_dense` allocates all coefficients, including zeros;
`to_sparse` omits zeros. Axis permutations copy each retained coefficient
once using the arithmetic budget, and tensor metadata limits cover
temporary slots or sorted offsets.

Sparse pair contractions project stored offsets to shared and free
coordinate keys, match only compatible keys, preflight the actual count of
joined products, and allocate a temporary buffer of that many coefficient
headers. All stored input limbs are admitted, even if an entry has no
match or the other operand is empty. This cheap metadata scan consumes
tensor work, not integer arithmetic. Grouped sums consume products in the
same shared-coordinate order as the dense loop; no limb copies are required
to move products into output. Exact zero sums are omitted. Buffers for
stored inputs, matched products and result coefficients obey the entry cap
even if a large join subsequently cancels. An empty result still has the
correct ambient shape.

## Labeled networks and explicit-output einsum

`execute_big_rational_dense_network` and
`execute_big_rational_sparse_network` reuse the existing checked pairwise
label planner. Choose greedy, a supplied schedule, or replay a saved plan.
`EinsumNetwork::execute_big_rational_dense` and
`EinsumNetwork::execute_big_rational_sparse` retain the existing restricted
explicit-output grammar and written output ordering. All operands within
one call must use the same storage kind. Sparse numeric joins do not
densify, but the planner still uses dense-model shape and operation-count
estimates and each ambient output must fit row-major offsets.

Metadata/work/byte budgets are cumulative across binding, planning
bookkeeping, all contractions and final permutation. The planner has its
separate planning limit; dense plans preflight scalar operation counts.
The caller-owned integer budget covers all limb allocations and operations
across the entire network, including coefficient copies for a final
permutation or singleton network. The returned counters
`execution_work` and `requested_bytes` describe tensor execution,
`arithmetic_work` and `arithmetic_requested_bytes` describe integer
budget deltas for this call, and `multiplied_pairs` reports actual products
(including canceled products). A failed call does not refund arithmetic
charges or return a partial result. Mixed storage remains outside this
scope. See the [bounded rational linear-system guide](big-rational-linear.md)
for dense rectangular solving and operation replay.

```sh
cargo run --locked --example big_rational_tensor
cargo run --locked --example big_rational_network
```

The dense example first checks an exact 2^200 intermediate, then cancels two
opposite wide terms in a dense dot product to give 1/2. No narrowing,
floating-point conversion or alternative field is used. The network example
checks exact wide cancellation in a three-operand sparse chain and dense
replay, preserving the written output order.

```sh
python tools/big_rational_oracle.py --check
python tools/big_rational_network_oracle.py --check
cargo test --locked --test big_rational --test big_rational_network
```

The versioned fixtures come independently from Python standard-library
`fractions.Fraction`, with signed/nonreduced inputs, wide shared factors,
long continued fractions, zero divisors, dense/sparse matrix products, and
wide three-operand networks checked in two different schedules. Both
toolchains run them in hosted Linux/Windows CI.
