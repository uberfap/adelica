use tensor_geometry::bigint::{BigIntBudget, BigIntLimits};
use tensor_geometry::explicit::{DenseTensor, Limits, SmithNormalFormLimits};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = Limits::default();
    let input = DenseTensor::new(&[3, 3], &[6, 0, 0, 0, 10, 0, 0, 0, 15], limits)?
        .flatten(&[true, false], limits)?;
    let limits = SmithNormalFormLimits::default();
    let mut budget = BigIntBudget::new(BigIntLimits::default());
    let result = input.smith_normal_form(limits, &mut budget)?;
    // Verify the exact factors against the original matrix with an independent
    // budget. The verifier applies the supplied operations, not pivot search.
    input.verify_smith_normal_form(
        result.invariant_factors(),
        result.operations(),
        limits,
        &mut BigIntBudget::new(BigIntLimits::default()),
    )?;
    let factors = result
        .invariant_factors()
        .iter()
        .map(|value| value.to_decimal(&mut budget))
        .collect::<Result<Vec<_>, _>>()?;
    assert_eq!(factors, ["1", "30", "30"]);
    println!(
        "Smith factors: [{}]; rational rank: {}; {} operations replayed",
        factors.join(", "),
        result.rank(),
        result.operations().len()
    );
    Ok(())
}
