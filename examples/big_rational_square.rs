use tensor_geometry::{
    big_rational::BigRational,
    bigint::{BigIntBudget, BigIntLimits},
    explicit::{
        Limits,
        big_rational_linear::{
            BigRationalSquareInverse, BigRationalSquareMode, analyze_big_rational_square,
            replay_big_rational_square, verify_big_rational_inverse,
        },
        big_rational_tensor::BigRationalDenseTensor,
    },
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = Limits::default();
    let budget = &mut BigIntBudget::new(BigIntLimits::default());
    // Matrix with zero first pivot, nonintegral entries and a 2^200 coefficient.
    let wide = BigRational::parse_decimal_parts(
        "1606938044258990275541962092341162602522202993782792835301376",
        "7",
        budget,
    )?;
    let small = BigRational::from_i128(2, 3, budget)?;
    let expected = wide.checked_mul(&small, budget)?.into_negated();
    let matrix = BigRationalDenseTensor::new(
        &[2, 2],
        &[
            BigRational::zero(budget)?,
            wide,
            small,
            BigRational::zero(budget)?,
        ],
        limits,
        budget,
    )?;
    let mode = BigRationalSquareMode::DeterminantAndInverse;
    let report = analyze_big_rational_square(&matrix, mode, limits, budget)?;
    assert_eq!(report.outcome.rank, 2);
    assert_eq!(report.outcome.determinant, expected);
    let replay = replay_big_rational_square(&matrix, &report.operations, mode, limits, budget)?;
    assert_eq!(replay.outcome, report.outcome);
    let BigRationalSquareInverse::Invertible(inverse) = replay.outcome.inverse else {
        unreachable!("this matrix is invertible");
    };
    verify_big_rational_inverse(&matrix, &inverse, limits, budget)?;
    verify_big_rational_inverse(&inverse, &matrix, limits, budget)?;
    let (n, d) = report.outcome.determinant.to_decimal_parts(budget)?;
    println!("Certified determinant: {n}/{d}");
    println!("Rank 2; signed row-operation replay and both inverse identities verified");

    let zero = BigRationalDenseTensor::new(&[1, 1], &[BigRational::zero(budget)?], limits, budget)?;
    let singular = analyze_big_rational_square(&zero, mode, limits, budget)?;
    assert_eq!(singular.outcome.rank, 0);
    assert!(singular.outcome.determinant.is_zero());
    assert_eq!(singular.outcome.inverse, BigRationalSquareInverse::Singular);
    Ok(())
}
