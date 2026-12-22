//! Scale an exact coefficient beyond i128 and split it by an integer factor.

use tensor_geometry::bigint::{BigInt, BigIntBudget, BigIntError, BigIntLimits};

fn main() -> Result<(), BigIntError> {
    let budget = &mut BigIntBudget::new(BigIntLimits::default());
    let coefficient = BigInt::parse_decimal("-340282366920938463463374607431768211456", budget)?;
    let scaled = coefficient.checked_mul_u64(3, budget)?;
    let ten = BigInt::from_u64(10, budget)?;
    let (quotient, remainder) = scaled.checked_div_rem(&ten, budget)?;
    let canonical_mod = scaled.mod_u64(10, budget)?;
    let gcd = scaled.checked_gcd(&ten, budget)?;

    assert_eq!(
        quotient.to_decimal(budget)?,
        "-102084710076281539039012382229530463436"
    );
    assert_eq!(remainder.try_to_i128(), Some(-8));
    assert_eq!(canonical_mod, 2);
    assert_eq!(gcd.try_to_u64(), Some(2));
    println!(
        "{} = 10 × {} + ({}); nonnegative mod 10 = {canonical_mod}",
        scaled.to_decimal(budget)?,
        quotient.to_decimal(budget)?,
        remainder.to_decimal(budget)?
    );
    Ok(())
}
