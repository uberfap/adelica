# Bounded arbitrary-precision rational arithmetic and dense contraction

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
and integer arithmetic. General arbitrary-precision sparse execution,
network/einsum execution, mixed coefficient storage, and rational
elimination are not part of this feature.

```sh
cargo run --locked --example big_rational_tensor
```

The example first checks an exact 2^200 intermediate, then cancels two
opposite wide terms in a dense dot product to give 1/2. No narrowing,
floating-point conversion or alternative field is used.

```sh
python tools/big_rational_oracle.py --check
cargo test --locked --test big_rational
```

The versioned fixtures come independently from Python standard-library
`fractions.Fraction`, with signed/nonreduced inputs, wide shared factors,
long continued fractions, zero divisors and dense matrix products. Both
toolchains run them in hosted Linux/Windows CI.
