use tensor_geometry::bigint::{BigIntBudget, BigIntLimits};
use tensor_geometry::hypergraph_approximation::{
    HypergraphApproximationLimits, HypergraphApproximationParameters, HypergraphLogarithmWitness,
    bound_hypergraph_approximation_cut_rank,
};
use tensor_geometry::{Point, TensorProduct};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut reference = TensorProduct::new(vec![
        Point::new(0.0, 0.0).unwrap(),
        Point::new(1.0, 0.0).unwrap(),
    ]);
    reference.add_index(&[0, 1], 16)?;
    let bound = bound_hypergraph_approximation_cut_rank(
        &reference,
        &[true, false],
        HypergraphApproximationParameters {
            binary_places: 1,
            divisible_error_order: 2,
            residual_upper_numerator: 1,
            residual_upper_denominator: 2,
            // The checker proves (3/2)^5 <= 2^3, rather than evaluating log2 in floating point.
            logarithm_upper_witness: Some(HypergraphLogarithmWitness {
                numerator: 3,
                denominator: 5,
            }),
        },
        HypergraphApproximationLimits::default(),
    )?;
    assert_eq!(bound.approximation_cut_rank_lower.try_to_u64(), Some(6));
    let budget = &mut BigIntBudget::new(BigIntLimits::default());
    println!(
        "Reference cut rank: {}; retained block rank at least: {}",
        bound.reference_cut_rank.to_decimal(budget)?,
        bound.retained_block_rank_lower.to_decimal(budget)?,
    );
    println!(
        "Conditional approximation cut rank at least: {}",
        bound.approximation_cut_rank_lower.to_decimal(budget)?,
    );
    println!("No approximation or decomposition was checked.");
    Ok(())
}
