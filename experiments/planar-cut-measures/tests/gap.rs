use adelica::{Point, TensorProduct, spectral_direct_sum_cost};
use adelica_planar_cut_measures::{
    ContrastSample, CutBudget, GapEstimateError, realizable_cuts, two_child_gap_estimates,
};

fn row(estimated_mass: f64, log2_odds: f64) -> ContrastSample {
    ContrastSample {
        estimated_mass,
        log2_odds,
    }
}

fn close(got: f64, expected: f64, tolerance: f64) {
    assert!((got - expected).abs() <= tolerance, "{got} vs {expected}");
}

#[test]
fn exact_triangle_profiles_witness_strict_and_equal_local_gaps() {
    let p = |x, y| Point::new(x, y).unwrap();
    let sites = [p(0.0, 0.0), p(3.0, 0.0), p(0.0, 4.0)];
    let cuts = realizable_cuts(
        &sites,
        CutBudget {
            max_candidates: 3,
            max_differences: 6,
        },
    )
    .unwrap();
    let mut ab = TensorProduct::new(sites);
    let mut ac = TensorProduct::new(sites);
    ab.add_index(&[0, 1], 2).unwrap();
    ac.add_index(&[0, 2], 2).unwrap();

    let profiles: Vec<_> = cuts
        .iter()
        .map(|cut| {
            [
                ab.cut_rank(&cut.side).unwrap().checked_value().unwrap(),
                ac.cut_rank(&cut.side).unwrap().checked_value().unwrap(),
            ]
        })
        .collect();
    // Site-zero false canonical order is B, C, A | BC.
    assert_eq!(profiles, [[2, 1], [1, 2], [2, 2]]);
    assert_ne!(
        profiles[0][0] * profiles[1][1],
        profiles[0][1] * profiles[1][0]
    );
    let samples: Vec<_> = cuts
        .iter()
        .zip(&profiles)
        .map(|(cut, r)| {
            row(
                cut.measure.estimated_mass.unwrap(),
                (r[0] as f64 / r[1] as f64).log2(),
            )
        })
        .collect();
    let bounds = two_child_gap_estimates(&samples, 3).unwrap();
    close(bounds.total_mass.unwrap(), 6.0, 2e-15);
    close(bounds.contrast_variance.unwrap(), 29.0 / 36.0, 2e-15);

    // Independent analytic data: masses at A,B,C 1,2,3; sum ranks 4,3,3;
    // children are individual wires of lengths 3 and 4.
    let cut_integral = 2.0 + 5.0 * 3.0_f64.log2();
    let analytic_spectral = 6.0 * (2.0_f64.powf(0.5) + 2.0_f64.powf(2.0 / 3.0)).log2();
    close(
        spectral_direct_sum_cost(&[ab.clone(), ac]).unwrap(),
        analytic_spectral,
        3e-15,
    );
    let independent_gap = cut_integral - analytic_spectral;
    assert!(bounds.local_lower.unwrap() > 0.0);
    assert!(
        bounds.local_lower.unwrap() <= independent_gap
            && independent_gap <= bounds.local_upper.unwrap()
    );

    let equal_profiles: Vec<_> = cuts
        .iter()
        .map(|cut| {
            let r = ab.cut_rank(&cut.side).unwrap().checked_value().unwrap();
            [r, r]
        })
        .collect();
    assert!(
        equal_profiles
            .iter()
            .all(|r| r[0] * equal_profiles[0][1] == r[1] * equal_profiles[0][0])
    );
    let equal_samples: Vec<_> = samples
        .iter()
        .map(|sample| row(sample.estimated_mass, 0.0))
        .collect();
    let equal = two_child_gap_estimates(&equal_samples, 3).unwrap();
    assert_eq!(
        (
            equal.contrast_variance,
            equal.local_lower,
            equal.local_upper
        ),
        (Some(0.0), Some(0.0), Some(0.0))
    );
    let equal_integral = 1.0 * 2.0 + 2.0 * 2.0 + 3.0;
    close(
        spectral_direct_sum_cost(&[ab.clone(), ab]).unwrap(),
        equal_integral,
        2e-15,
    );
}

#[test]
fn narrow_and_extreme_mass_variance_estimates_are_not_differences_of_large_moments() {
    let epsilon = 2.0_f64.powi(-30);
    let small = two_child_gap_estimates(&[row(1.0, -epsilon), row(1.0, epsilon)], 1).unwrap();
    // For equal masses odds ±ε, J/a = log₂ cosh(ln(2) ε/2).
    // Its leading Taylor term is ln(2) ε²/8 at this scale.
    let expected = epsilon * epsilon * std::f64::consts::LN_2 / 4.0;
    close(small.local_lower.unwrap() / expected, 1.0, 3e-15);
    close(small.local_upper.unwrap() / expected, 1.0, 3e-15);

    let tiny = 2.0_f64.powi(-600);
    let large = two_child_gap_estimates(&[row(f64::MAX, -tiny), row(f64::MAX, tiny)], 1).unwrap();
    assert_eq!(large.total_mass, None);
    assert_eq!(large.contrast_variance, None);
    let expected =
        (f64::MAX * 2.0_f64.powi(-1000)) * 2.0_f64.powi(-200) * std::f64::consts::LN_2 / 4.0;
    close(large.local_lower.unwrap() / expected, 1.0, 3e-15);
    close(large.local_upper.unwrap() / expected, 1.0, 3e-15);
}

#[test]
fn invalid_inputs_and_numeric_saturation_are_not_zero_certificates() {
    assert_eq!(
        two_child_gap_estimates(&[], 3).unwrap_err(),
        GapEstimateError::EmptyCuts
    );
    assert_eq!(
        two_child_gap_estimates(&[row(1.0, 0.0), row(1.0, 1.0)], 0).unwrap_err(),
        GapEstimateError::PairBudget
    );
    assert_eq!(
        two_child_gap_estimates(&[row(0.0, 1.0)], 0).unwrap_err(),
        GapEstimateError::InvalidSample { cut: 0 }
    );
    assert_eq!(
        two_child_gap_estimates(&[row(1.0, f64::INFINITY)], 0).unwrap_err(),
        GapEstimateError::InvalidSample { cut: 0 }
    );
    let far = two_child_gap_estimates(&[row(1.0, 9000.0), row(1.0, 9001.0)], 1).unwrap();
    assert_eq!(far.contrast_variance, Some(0.25));
    assert_eq!((far.local_lower, far.local_upper), (None, None));
}
