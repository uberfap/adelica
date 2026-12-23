//! Exact dense contraction with coefficients wider than a signed machine word.

use tensor_geometry::{
    big_rational::BigRational,
    bigint::{BigIntBudget, BigIntLimits},
    explicit::{Limits, big_rational_tensor::BigRationalDenseTensor},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let budget = &mut BigIntBudget::new(BigIntLimits::default());
    let limits = Limits::default();
    let m = "1606938044258990275541962092341162602522202993782792835301376"; // 2^200
    let a = BigRational::parse_decimal_parts(m, "3", budget)?;
    let three = BigRational::from_i128(3, 1, budget)?;
    let wide = a.checked_mul(&three, budget)?;
    assert_eq!(wide.to_decimal_parts(budget)?, (m.to_owned(), "1".into()));
    assert_eq!(wide.numerator().try_to_i128(), None);

    let negative = a.checked_clone(budget)?.into_negated();
    let five_sevenths = BigRational::from_i128(5, 7, budget)?;
    let seven_tenths = BigRational::from_i128(7, 10, budget)?;
    let left = BigRationalDenseTensor::new(&[3], &[a, negative, five_sevenths], limits, budget)?;
    let right = BigRationalDenseTensor::new(
        &[3],
        &[three.checked_clone(budget)?, three, seven_tenths],
        limits,
        budget,
    )?;
    let result = left.contract(&right, &[(0, 0)], limits, budget)?;
    assert_eq!(
        result.get(&[])?.to_decimal_parts(budget)?,
        ("1".into(), "2".into())
    );
    println!("Exact intermediate: 2^200; final scalar after cancellation: 1/2.");
    println!(
        "Cumulative integer work: {}, requested integer bytes: {}.",
        budget.work_used(),
        budget.bytes_used()
    );
    Ok(())
}
