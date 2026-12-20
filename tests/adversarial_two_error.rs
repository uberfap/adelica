//! Exact/near-exact domain probes for the planar two-error estimator.
//!
//! The ignored assertions express a strict-domain policy and intentionally
//! expose known disagreements on alpha.3. Reproduce (expected to fail there):
//! cargo test --locked --test adversarial_two_error -- --ignored --nocapture
//! Independent derivations: tools/adversarial_two_error_oracle.py.

use adelica::{
    FrobeniusResidual, Point, TensorProduct, TwoErrorDecomposition, TwoErrorEvaluationError,
};

fn wire(length: f64, cardinality: u32) -> TensorProduct {
    let a = Point::new(0.0, 0.0).unwrap();
    let b = Point::new(length, 0.0).unwrap();
    let mut t = TensorProduct::new([a, b]);
    t.add_index(&[0, 1], cardinality).unwrap();
    t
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

#[test]
fn absolute_and_log_agree_away_from_error_budget_cutoff() {
    let t = wire(3.0, 9);
    let absolute = t
        .evaluate_two_error_bound(decomposition(FrobeniusResidual::Absolute(0.125), 1, 4))
        .unwrap();
    let log = t
        .evaluate_two_error_bound(decomposition(FrobeniusResidual::Log2(-3.0), 1, 4))
        .unwrap();
    assert_eq!(absolute, log);
    let t = wire(1.0, 225);
    assert!(
        t.evaluate_two_error_bound(decomposition(FrobeniusResidual::Absolute(4.5), 0, 1))
            .is_ok()
    );
    assert_eq!(
        t.evaluate_two_error_bound(decomposition(FrobeniusResidual::Absolute(6.0), 0, 1)),
        Err(TwoErrorEvaluationError::ErrorBudgetExhausted),
    );
}

#[test]
#[ignore = "known strict-domain false acceptance on alpha.3"]
fn exactly_exhausted_absolute_budget_is_not_valid() {
    // The explicit flattening is the 225×225 identity: ||Y||_F = 15.
    // With R = 5, alpha = log₂(1 + 3R/15) = 1 exactly and beta = 0.
    let actual = wire(1.0, 225).evaluate_two_error_bound(decomposition(
        FrobeniusResidual::Absolute(5.0),
        0,
        1,
    ));
    eprintln!("at exact alpha + beta = 1: {actual:?}");
    assert_eq!(actual, Err(TwoErrorEvaluationError::ErrorBudgetExhausted));
}

#[test]
#[ignore = "known misleading definitive rejection on alpha.3; strict policy may be inconclusive"]
fn immediately_below_exact_absolute_boundary_is_valid_or_uncertain() {
    // ||Y||_F = 3. Because 3 R / ||Y||_F = R < 1 exactly, alpha < 1.
    // If an enclosure cannot resolve that small slack, rejection must
    // communicate uncertainty rather than imply an exact outside verdict.
    let residual = 1.0_f64.next_down();
    let actual = wire(1.0, 9).evaluate_two_error_bound(decomposition(
        FrobeniusResidual::Absolute(residual),
        0,
        1,
    ));
    eprintln!("immediately below the exact boundary: {actual:?}");
    match actual {
        Ok(value) => assert!(value.retained_fraction > 0.0),
        Err(error) => {
            assert_eq!(error, TwoErrorEvaluationError::ErrorBudgetExhausted);
            assert!(error.to_string().contains("too close"), "{error}");
        }
    }
}

#[test]
#[ignore = "known general arithmetic-budget false acceptance on alpha.3"]
fn just_over_absolute_cutoff_is_not_valid() {
    // The independent quadratic-field oracle compares the two sides
    // exactly, including the irrational Frobenius norm when d = 3.
    for (d, bits) in [(1, 0x3fcf_9ecc_f24a_5856), (3, 0x3fdb_624d_8d14_ab6c)] {
        let residual = FrobeniusResidual::Absolute(f64::from_bits(bits));
        let actual = wire(1.0, d).evaluate_two_error_bound(decomposition(residual, 1, 4));
        eprintln!("strictly outside cutoff d={d}: {actual:?}");
        assert!(actual.is_err(), "{actual:?}");
    }
}

#[test]
#[ignore = "known near-cutoff Log2 false acceptance on alpha.3; see precision oracle"]
fn just_over_log_residual_cutoff_is_not_valid() {
    // 120- and 220-digit independent references agree alpha - 2/3 > 2.2e-17.
    let x = f64::from_bits(0xbffd_a405_f5b7_bbe7);
    let actual =
        wire(1.0, 2).evaluate_two_error_bound(decomposition(FrobeniusResidual::Log2(x), 1, 2));
    eprintln!("strictly outside cutoff at adjacent Log2 input: {actual:?}");
    // A conservative indeterminate error is also acceptable.
    assert!(actual.is_err(), "{actual:?}");
}

#[test]
fn cancellation_can_be_large_in_absolute_units_without_certifying_a_sign() {
    // A rank-3 wire of length l with no errors has exact expression
    // l·log₂(3) - l·log₂(3) = 0. At this scale an ULP of the operands
    // is large. The estimated difference is neither a lower nor an upper
    // certificate, even if it is positive and finite.
    for length in [1.0e308_f64, 1.0e308_f64.next_up()] {
        let t = wire(length, 3);
        let value = t
            .evaluate_two_error_bound(decomposition(FrobeniusResidual::Absolute(0.0), 0, 1))
            .unwrap();
        let operand = value.retained_cost;
        let one_ulp = operand.next_up() - operand;
        eprintln!("exact zero at {length:e}: estimate {:?}", value.estimate);
        assert!(value.estimate.abs() <= one_ulp);
    }
}
