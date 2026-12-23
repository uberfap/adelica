use tensor_geometry::{
    big_rational::BigRational,
    bigint::{BigIntBudget, BigIntLimits},
    explicit::{
        Limits,
        big_rational_linear::{
            BigRationalLinearStatus, replay_big_rational_linear_system, solve_big_rational,
        },
        big_rational_tensor::BigRationalDenseTensor,
    },
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let l = Limits::default();
    let b = &mut BigIntBudget::new(BigIntLimits::default());
    // An underdetermined system with a genuinely wider-than-i128 solution.
    let wide = BigRational::parse_decimal_parts(
        "1606938044258990275541962092341162602522202993782792835301376",
        "7",
        b,
    )?;
    let inverse = wide.checked_reciprocal(b)?;
    let twice_inverse = inverse.checked_mul(&BigRational::from_i128(2, 1, b)?, b)?;
    let matrix = BigRationalDenseTensor::new(
        &[2, 3],
        &[
            BigRational::zero(b)?,
            BigRational::from_i128(3, 1, b)?,
            BigRational::from_i128(1, 1, b)?,
            inverse,
            BigRational::zero(b)?,
            twice_inverse,
        ],
        l,
        b,
    )?;
    let rhs = [
        BigRational::from_i128(5, 1, b)?,
        BigRational::from_i128(3, 1, b)?,
    ];
    let report = solve_big_rational(&matrix, &rhs, l, b)?;
    let verified = replay_big_rational_linear_system(&matrix, &rhs, &report.operations, l, b)?;
    assert_eq!(report.outcome, verified.outcome);
    assert_eq!(verified.outcome.rank, 2);
    let BigRationalLinearStatus::Consistent(affine) = verified.outcome.status else {
        unreachable!("this rectangular system is consistent");
    };
    assert_eq!(affine.free_columns, vec![2]);
    assert_eq!(
        affine.particular[0],
        wide.checked_mul(&BigRational::from_i128(3, 1, b)?, b)?
    );
    // Reuse the same tensor storage in exact contraction, not a conversion
    // through fixed-width linear values or rounded floating-point values.
    let x = BigRationalDenseTensor::new(&[3], &affine.particular, l, b)?;
    let n = BigRationalDenseTensor::new(&[3], &affine.nullspace_basis, l, b)?;
    assert_eq!(matrix.contract(&x, &[(1, 0)], l, b)?.entries(), &rhs);
    assert!(
        matrix
            .contract(&n, &[(1, 0)], l, b)?
            .entries()
            .iter()
            .all(BigRational::is_zero)
    );
    let (numerator, denominator) = affine.particular[0].to_decimal_parts(b)?;
    println!("Certified coefficient rank: 2");
    println!("First particular coordinate: {numerator}/{denominator}");
    println!("Free column: 2; kernel basis (-2, -1/3, 1)");
    println!(
        "Replay and exact tensor multiply-back passed ({} row operations)",
        report.operations.len()
    );
    Ok(())
}
