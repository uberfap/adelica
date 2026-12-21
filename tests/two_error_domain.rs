use tensor_geometry::{
    FrobeniusResidual::{Absolute, Log2},
    Point, TensorProduct, TwoErrorDecomposition,
    TwoErrorEvaluationError::ErrorBudgetExhausted,
};

fn wire(cardinality: u32) -> TensorProduct {
    let mut t = TensorProduct::new([Point::new(0., 0.).unwrap(), Point::new(1., 0.).unwrap()]);
    t.add_index(&[0, 1], cardinality).unwrap();
    t
}

#[test]
fn rejects_exact_domain_boundary_despite_log_rounding() {
    // Support 225, norm exactly 15; 1 + 3*5/15 = 2 and b=0,
    // so alpha+beta is exactly 1 and Theorem 1.1 does not apply.
    let y = wire(225);
    let at = TwoErrorDecomposition {
        residual: Absolute(5.),
        denominator_bits: 0,
        congruence_bits: 1,
    };
    assert_eq!(y.evaluate_two_error_bound(at), Err(ErrorBudgetExhausted));
    assert!(
        y.evaluate_two_error_bound(TwoErrorDecomposition {
            residual: Absolute(4.999_999_999),
            ..at
        })
        .is_ok()
    );
}

#[test]
fn rejects_rounded_logarithmic_false_acceptance() {
    // An independent Decimal oracle with 120 and 220 digits finds
    // alpha - 2/3 > 2.2e-17 for this exact binary64 log residual.
    let y = wire(2);
    let at = TwoErrorDecomposition {
        residual: Log2(f64::from_bits(0xbffd_a405_f5b7_bbe7)),
        denominator_bits: 1,
        congruence_bits: 2,
    };
    assert_eq!(y.evaluate_two_error_bound(at), Err(ErrorBudgetExhausted));
    assert!(
        y.evaluate_two_error_bound(TwoErrorDecomposition {
            residual: Log2(-2.),
            ..at
        })
        .is_ok()
    );
}
