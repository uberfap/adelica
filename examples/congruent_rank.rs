use tensor_geometry::bigint::{BigInt, BigIntBudget, BigIntLimits};
use tensor_geometry::explicit::congruent_rank::{
    PadicOperatorError, reconstruct_minimum_congruent_lift, verify_minimum_congruent_rank,
};
use tensor_geometry::explicit::{DenseTensor, Limits, PrimeField, SmithNormalFormLimits};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = Limits::default();
    let smith_limits = SmithNormalFormLimits::default();
    let mut budget = BigIntBudget::new(BigIntLimits::default());
    let matrix = DenseTensor::new(&[3, 3], &[6, 0, 0, 0, 10, 0, 0, 0, 15], limits)?
        .flatten(&[true, false], limits)?;
    let form = matrix.smith_normal_form(smith_limits, &mut budget)?;
    let q30 = BigInt::from_u64(30, &mut budget)?;
    let q900 = BigInt::from_u64(900, &mut budget)?;
    let witness = form.congruent_rank_witness();

    assert_eq!(
        verify_minimum_congruent_rank((&matrix).into(), witness, &q30, smith_limits, &mut budget)?,
        1,
    );
    assert_eq!(form.minimum_congruent_rank(&q900, &mut budget)?, 3);
    let lift = reconstruct_minimum_congruent_lift(
        (&matrix).into(),
        witness,
        &q30,
        smith_limits,
        &mut budget,
    )?;
    assert_eq!((lift.shape(), lift.rank()), ((3, 3), 1));

    let p = PrimeField::new(2)?;
    let local = form.padic_rank_profile(p, &mut budget)?;
    assert_eq!(local.valuations(), &[0, 1, 1]);
    assert_eq!(
        (local.reduction_rank(), local.minimum_rank_at_precision(2)),
        (1, 3)
    );
    assert_eq!(
        local.minimum_operator_error(1),
        PadicOperatorError::PrimePower {
            prime: p,
            exponent: 1
        }
    );
    println!(
        "Least integral lift ranks: 1 mod 30 and 3 mod 900. At p=2, a rank-one approximation has exact minimum error 1/2."
    );
    Ok(())
}
