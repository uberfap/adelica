use tensor_geometry::{TwoErrorBoundInput, two_error_lower_bound};

fn wire() -> TwoErrorBoundInput {
    TwoErrorBoundInput {
        shared_index_cost: 12.0,
        diameter: 3.0,
        semiperimeter: 3.0,
        log2_entry_count: 8.0,
        alpha: 1.0 / 16.0,
        beta: 1.0 / 16.0,
    }
}

fn near(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 8.0 * f64::EPSILON * expected.abs().max(1.0),
        "{actual} != {expected}"
    );
}

#[test]
fn matches_worked_wire_and_zero_error_bounds() {
    near(
        two_error_lower_bound(wire()).unwrap(),
        2.745_112_497_836_531,
    );
    near(
        two_error_lower_bound(TwoErrorBoundInput {
            alpha: 0.0,
            beta: 0.0,
            ..wire()
        })
        .unwrap(),
        7.245_112_497_836_531,
    );
}

#[test]
fn does_not_clamp_negative_bounds_or_exclude_a_zero_length_placement() {
    near(
        two_error_lower_bound(TwoErrorBoundInput {
            alpha: f64::from_bits(1.0_f64.to_bits() - 1),
            beta: 0.0,
            ..wire()
        })
        .unwrap(),
        -28.754_887_502_163_47,
    );
    assert_eq!(
        two_error_lower_bound(TwoErrorBoundInput {
            shared_index_cost: 0.0,
            diameter: 0.0,
            semiperimeter: 0.0,
            log2_entry_count: 0.0,
            ..wire()
        }),
        Some(0.0)
    );
}

#[test]
fn rejects_malformed_scalars_and_error_budget_at_or_above_one() {
    for invalid in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for input in [
            TwoErrorBoundInput {
                shared_index_cost: invalid,
                ..wire()
            },
            TwoErrorBoundInput {
                diameter: invalid,
                ..wire()
            },
            TwoErrorBoundInput {
                semiperimeter: invalid,
                ..wire()
            },
            TwoErrorBoundInput {
                log2_entry_count: invalid,
                ..wire()
            },
            TwoErrorBoundInput {
                alpha: invalid,
                ..wire()
            },
            TwoErrorBoundInput {
                beta: invalid,
                ..wire()
            },
        ] {
            assert_eq!(two_error_lower_bound(input), None);
        }
    }

    for alpha in [0.75, 0.875, f64::MAX] {
        assert_eq!(
            two_error_lower_bound(TwoErrorBoundInput {
                alpha,
                beta: 0.25,
                ..wire()
            }),
            None
        );
    }
}

#[test]
fn scales_before_multiplying_the_entry_count_penalty() {
    let scale = 1e200;
    let estimate = two_error_lower_bound(TwoErrorBoundInput {
        shared_index_cost: 2.0 * scale,
        diameter: scale,
        semiperimeter: scale,
        log2_entry_count: scale,
        alpha: 1e-200,
        beta: 0.0,
    })
    .unwrap();
    near(estimate / scale, -0.584_962_500_721_156);
}

#[test]
fn retains_a_finite_difference_even_if_the_geometric_penalty_overflows() {
    let estimate = two_error_lower_bound(TwoErrorBoundInput {
        shared_index_cost: f64::MAX,
        diameter: f64::MAX,
        semiperimeter: f64::MAX,
        log2_entry_count: 2.0,
        alpha: 0.0,
        beta: 0.0,
    })
    .unwrap();
    near(estimate / f64::MAX, -0.584_962_500_721_156);
}

#[test]
fn rejects_a_non_finite_evaluation() {
    assert_eq!(
        two_error_lower_bound(TwoErrorBoundInput {
            shared_index_cost: f64::MAX,
            diameter: f64::MAX,
            semiperimeter: f64::MAX,
            log2_entry_count: 3.0,
            alpha: 0.5,
            beta: 0.0,
        }),
        None
    );
}
