use tensor_geometry::bigint::{BigInt, BigIntBudget, BigIntLimits};
use tensor_geometry::explicit::{DenseTensor, Limits, PrimeField};
use tensor_geometry::modular_reconstruction::{
    DeterminantReconstructionLimits, ModularReconstruction,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut b = BigIntBudget::new(BigIntLimits::default());
    let primes = [PrimeField::new(101)?, PrimeField::new(103)?];
    let mut rational = ModularReconstruction::new(primes.len(), &mut b)?;
    for field in primes {
        let residue = field.divide(field.reduce_i64(-13), 17)?;
        rational.add_prime(field, residue, &mut b)?;
    }
    let fraction = rational.reconstruct_rational(13, 17, &mut b)?;
    assert_eq!((fraction.numerator(), fraction.denominator()), (-13, 17));
    println!(
        "Exact fraction: {}/{}",
        fraction.numerator(),
        fraction.denominator()
    );

    let l = Limits::default();
    let matrix = DenseTensor::new(&[2, 2], &[0, 12, 9, 3], l)?.flatten(&[true, false], l)?;
    let checked = matrix.determinant_reconstructed(
        &primes,
        DeterminantReconstructionLimits::default(),
        &mut b,
    )?;
    let expected = BigInt::from_i128(-108, &mut b)?;
    assert_eq!(checked.determinant(), &expected);
    assert!(checked.modular().matches_integer(&expected, &mut b)?);
    println!(
        "Certified determinant: {}",
        checked.determinant().to_decimal(&mut b)?
    );
    Ok(())
}
