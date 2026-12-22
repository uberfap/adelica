# Bounded signed integers

`tensor_geometry::bigint` is an opt-in exact signed integer API. Use it when
a coefficient, a count, or a decimal witness can exceed the machine integer
types. It does not widen existing tensor coefficients or change existing exact
rank, solve, or certificate routines.

Run `cargo run --locked --example bounded_big_integer`. The example scales a
coefficient beyond i128, computes the signed quotient and remainder, and
compares that remainder with a canonical nonnegative residue.

- Values use normalized sign-magnitude limbs in base 2³². Zero has no limbs
  and no negative sign. Checked conversions preserve i128::MIN and do not
  produce a result when the value is outside the destination type.
- Signed division truncates toward zero: `a = b*q + r`, with `|r| < |b|` and
  `r` zero or of the same sign as `a`. `mod_u64` instead returns a value in
  `0..m`. GCD is nonnegative, with GCD(0, 0) = 0.
- Decimal interchange accepts ASCII digits and a minus sign only. Zero is
  `0`; leading zeros, negative zero, a plus sign and surrounding whitespace
  are rejected. Parsing and formatting both use the same explicit budget.
- Share one mutable `BigIntBudget` across a computation. The limb cap applies
  to normalized operands/results, not unused capacity or the possible extra
  arithmetic guard limb. Requested capacities for scratch, growth, and text
  count cumulatively against the byte limit. Work uses logical loop units and
  conservative precharges; neither limit measures process RSS or elapsed time.
- Schoolbook multiplication, binary long division and Euclidean GCD are
  bounded reference algorithms, not claims about the fastest regime.
  Single-limb division uses a linear pass. Budget errors expose no partial
  integer and previous successful charges remain counted.
