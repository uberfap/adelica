use tensor_geometry::{
    FrobeniusResidual, Point, TensorProduct, TwoErrorBoundInput, TwoErrorDecomposition,
    TwoErrorEvaluationError, two_error_lower_bound,
};

fn placement(coordinates: &[(f64, f64)]) -> TensorProduct {
    TensorProduct::new(
        coordinates
            .iter()
            .map(|&(x, y)| Point::new(x, y).unwrap())
            .collect::<Vec<_>>(),
    )
}

fn rectangle() -> TensorProduct {
    let mut tensor = placement(&[(0., 0.), (3., 0.), (3., 4.), (0., 4.)]);
    tensor.add_index(&[0, 1], 16).unwrap();
    tensor
}

fn decomposition(
    residual: FrobeniusResidual,
    denominator_bits: u64,
    congruence_bits: u64,
) -> TwoErrorDecomposition {
    TwoErrorDecomposition {
        residual,
        denominator_bits,
        congruence_bits,
    }
}

fn near(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 16.0 * f64::EPSILON * expected.abs().max(1.0),
        "{actual} != {expected}"
    );
}

#[test]
fn separates_shared_cost_diameter_and_spectral_scale_at_the_full_placement() {
    // The pair of active sites contributes w(Y)=3*4. The other two sites
    // affect both placement scalars but do not alter the ambient count.
    // The dense reference has 256 entries but only 16 ones, hence norm 4.
    let actual = rectangle()
        .evaluate_two_error_bound(decomposition(FrobeniusResidual::Absolute(1.0 / 6.0), 1, 3))
        .unwrap();
    assert_eq!(actual.shared_index_cost, 12.0);
    assert_eq!(actual.diameter, 5.0);
    assert_eq!(actual.spectral_scale, 7.0);
    assert_eq!(actual.log2_entry_count, 8.0);
    assert_eq!(actual.log2_reference_norm, 2.0);
    let alpha = (9.0_f64 / 8.0).log2();
    near(actual.alpha, alpha);
    assert_eq!(actual.beta, 0.25);
    near(actual.retained_fraction, 0.75 - alpha);
    near(actual.retained_cost, 12.0 * (0.75 - alpha));
    near(actual.diameter_penalty.unwrap(), 40.0 * (0.25 + alpha));
    near(actual.scale_penalty.unwrap(), 7.0 * 3.0_f64.log2());
    near(
        actual.estimate,
        two_error_lower_bound(TwoErrorBoundInput {
            shared_index_cost: 12.0,
            diameter: 5.0,
            semiperimeter: 7.0,
            log2_entry_count: 8.0,
            alpha,
            beta: 0.25,
        })
        .unwrap(),
    );
}

#[test]
fn normalizes_a_logarithmic_residual_without_forming_either_norm() {
    let mut tensor = placement(&[(0., 0.)]);
    for _ in 0..2048 {
        tensor.add_index(&[0], 2).unwrap();
    }
    let actual = tensor
        .evaluate_two_error_bound(decomposition(FrobeniusResidual::Log2(1020.0), 0, 1))
        .unwrap();
    // Y has 2^2048 coefficients all equal to one, so the ratio is 2^-4.
    assert_eq!(actual.log2_reference_norm, 1024.0);
    assert_eq!(actual.log2_entry_count, 2048.0);
    near(actual.alpha, (19.0_f64 / 16.0).log2());
    assert_eq!(actual.diameter, 0.0);
    assert_eq!(actual.scale_penalty, Some(0.0));
    assert_eq!(actual.estimate, 0.0);
}

#[test]
fn retains_a_positive_budget_at_extreme_bit_counts() {
    let tensor = rectangle();
    let near_cutoff = tensor
        .evaluate_two_error_bound(decomposition(FrobeniusResidual::Absolute(0.0), u64::MAX, 1))
        .unwrap();
    assert_eq!(near_cutoff.beta, 1.0);
    assert_eq!(near_cutoff.retained_fraction, 2.0_f64.powi(-64));
    let balanced = tensor
        .evaluate_two_error_bound(decomposition(
            FrobeniusResidual::Absolute(0.0),
            u64::MAX,
            u64::MAX,
        ))
        .unwrap();
    assert_eq!(balanced.beta, 0.5);
    assert_eq!(balanced.retained_fraction, 0.5);
}

#[test]
fn does_not_round_away_a_small_residual_by_adding_one_first() {
    let value = rectangle()
        .evaluate_two_error_bound(decomposition(FrobeniusResidual::Log2(-100.0), 0, 1))
        .unwrap();
    let expected = 3.0 * 2.0_f64.powi(-102) / std::f64::consts::LN_2;
    assert!((value.alpha / expected - 1.0).abs() < 1e-14);
    assert!(value.diameter_penalty.unwrap() > 0.0);
}

#[test]
fn validates_inputs_and_distinguishes_numeric_failures() {
    use TwoErrorEvaluationError::*;
    let tensor = rectangle();
    let evaluate = |residual, b, q| tensor.evaluate_two_error_bound(decomposition(residual, b, q));
    assert_eq!(
        placement(&[]).evaluate_two_error_bound(decomposition(
            FrobeniusResidual::Absolute(0.0),
            0,
            1
        )),
        Err(EmptyPlacement)
    );
    assert_eq!(
        evaluate(FrobeniusResidual::Absolute(0.0), 0, 0),
        Err(ZeroCongruenceBits)
    );
    for malformed in [
        FrobeniusResidual::Absolute(-1.0),
        FrobeniusResidual::Absolute(f64::NAN),
        FrobeniusResidual::Absolute(f64::INFINITY),
        FrobeniusResidual::Log2(f64::NEG_INFINITY),
    ] {
        assert_eq!(evaluate(malformed, 0, 1), Err(InvalidResidual));
    }
    assert_eq!(
        evaluate(FrobeniusResidual::Absolute(4.0), 0, 1),
        Err(ErrorBudgetExhausted)
    );
    assert_eq!(
        evaluate(FrobeniusResidual::Absolute(0.5), 3, 1),
        Err(ErrorBudgetExhausted)
    );
    assert_eq!(
        evaluate(FrobeniusResidual::Log2(-1100.0), 0, 1),
        Err(ResidualUnderflow)
    );
    assert_eq!(
        placement(&[(-f64::MAX, 0.0), (f64::MAX, 0.0)]).evaluate_two_error_bound(decomposition(
            FrobeniusResidual::Absolute(0.0),
            0,
            1
        )),
        Err(ReferenceOutOfRange)
    );
    assert_eq!(
        placement(&[(0.0, 0.0), (f64::MAX, 0.0)]).evaluate_two_error_bound(decomposition(
            FrobeniusResidual::Absolute(0.0),
            0,
            1
        )),
        Err(EstimateOutOfRange)
    );
}

#[test]
fn lets_a_finite_estimate_coexist_with_an_unrepresentable_penalty() {
    let mut tensor = placement(&[(0.0, 0.0), (f64::MAX, 0.0)]);
    tensor.add_index(&[0, 1], 2).unwrap();
    let actual = tensor
        .evaluate_two_error_bound(decomposition(FrobeniusResidual::Absolute(0.0), 0, 1))
        .unwrap();
    assert_eq!(actual.scale_penalty, None);
    assert_eq!(actual.diameter_penalty, Some(0.0));
    near(actual.estimate / f64::MAX, 1.0 - 3.0_f64.log2());
}
