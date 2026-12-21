//! Alpha.3 support-count, counted spectral, and two-error independent
//! checks. Enable on a candidate containing these public APIs.

use super::{diagonal_blocks, exact_rank, flatten, index, point, tensor};
use tensor_geometry::{
    FrobeniusResidual, SpectralError, TensorProduct, TwoErrorDecomposition,
    TwoErrorEvaluationError, spectral_counted_direct_sum_cost, spectral_direct_sum_cost,
};
use std::num::NonZeroU128;

fn nz(n: u128) -> NonZeroU128 {
    NonZeroU128::new(n).unwrap()
}

#[test]
fn materialized_support_and_frobenius() {
    let positions = [point(0., 0.), point(0., 0.), point(1., 1.)];
    for a in 1..8 {
        for b in 1..8 {
            for (d, e) in [(1, 2), (2, 2), (2, 3), (3, 2)] {
                let indices = [index(a, 3, d), index(b, 3, e)];
                let model = tensor(&positions, &indices);
                let dense = flatten(&[false, true, false], &indices);
                let nonzero = dense.iter().flatten().filter(|&&value| value != 0).count();
                let square: i128 = dense.iter().flatten().map(|&v| v * v).sum();
                let norm = (square as f64).sqrt();
                assert_eq!(
                    model.nonzero_entry_count().checked_value(),
                    Some(nonzero as u128),
                );
                assert!((model.frobenius_norm().unwrap() - norm).abs() <= 2e-15);
                assert!((model.log2_frobenius_norm() - norm.log2()).abs() <= 2e-15);
            }
        }
    }
}

#[test]
fn counted_spectral_matches_physical_two_point_blocks() {
    let positions = [point(0., 0.), point(3., 4.)];
    let families = [
        vec![index(0b11, 2, 3), index(0b01, 2, 2)],
        vec![index(0b11, 2, 2), index(0b11, 2, 2)],
        vec![],
    ];
    let models: Vec<_> = families.iter().map(|f| tensor(&positions, f)).collect();
    let matrices: Vec<_> = families
        .iter()
        .map(|f| flatten(&[false, true], f))
        .collect();
    for weights in [[1, 1, 1], [4, 1, 3], [1, 5, 2]] {
        let expanded: Vec<_> = weights
            .into_iter()
            .zip(&matrices)
            .flat_map(|(copies, matrix)| std::iter::repeat_n(matrix.clone(), copies))
            .collect();
        let rank = exact_rank(diagonal_blocks(&expanded)) as f64;
        let expected = 5.0 * rank.log2();
        let blocks: Vec<_> = models.iter().zip(weights.map(|w| nz(w as u128))).collect();
        let measured = spectral_counted_direct_sum_cost(&blocks).unwrap();
        assert!((measured - expected).abs() < 3e-14);
        let full_models: Vec<_> = models
            .iter()
            .zip(weights)
            .flat_map(|(model, copies)| std::iter::repeat_n(model.clone(), copies))
            .collect();
        let full = spectral_direct_sum_cost(&full_models).unwrap();
        assert!((measured - full).abs() < 3e-14);
    }
    let one_wire = TensorProduct::new([point(0., 0.), point(1., 0.)]);
    assert_eq!(
        spectral_counted_direct_sum_cost(&[(&one_wire, nz(u128::MAX)), (&one_wire, nz(1))]),
        Ok(128.),
    );
    let reversed = TensorProduct::new([positions[1], positions[0]]);
    assert_eq!(
        spectral_counted_direct_sum_cost(&[(&models[0], nz(2)), (&reversed, nz(2))]),
        Err(SpectralError::PlacementMismatch { summand: 1 }),
    );
}

#[test]
fn two_error_uses_explicit_norm_and_ambient_shape() {
    let p = [point(0., 0.), point(1., 0.), point(3., 0.)];
    let indices = [index(0b111, 3, 3), index(0b101, 3, 2)];
    let t = tensor(&p, &indices);
    let matrix = flatten(&[false, false, true], &indices);
    let square: i128 = matrix.iter().flatten().map(|&v| v * v).sum();
    let norm = (square as f64).sqrt();
    let ambient = (matrix.len() * matrix[0].len()) as f64;
    let residual = 0.125;
    // These are collinear, and both supports contain both extreme sites.
    let width = 3.0;
    let sharing = width * 6.0_f64.log2();
    let alpha = (1. + 3. * residual / norm).log2();
    let beta = 2.0 / 11.0;
    let high = (1.0 - alpha - beta) * sharing
        - (alpha + beta) * width * ambient.log2()
        - width * 3.0_f64.log2();
    for residual in [
        FrobeniusResidual::Absolute(residual),
        FrobeniusResidual::Log2(-3.0),
    ] {
        let out = t
            .evaluate_two_error_bound(TwoErrorDecomposition {
                residual,
                denominator_bits: 2,
                congruence_bits: 9,
            })
            .unwrap();
        assert!((out.alpha - alpha).abs() < 2e-16);
        assert!((out.log2_reference_norm - norm.log2()).abs() < 2e-15);
        assert!((out.log2_entry_count - ambient.log2()).abs() < 2e-15);
        assert!((out.estimate - high).abs() < 2e-14);
    }
}

#[test]
fn two_error_tiny_residual_and_large_arithmetic_budget() {
    let p = [point(0., 0.), point(1., 0.)];
    let t = tensor(&p, &[index(0b11, 2, 2)]);
    let d = TwoErrorDecomposition {
        residual: FrobeniusResidual::Absolute(0.0),
        denominator_bits: u64::MAX,
        congruence_bits: 1,
    };
    let x = t.evaluate_two_error_bound(d).unwrap();
    assert_eq!(x.beta, 1.0); // Rounded, not a saturated exact budget.
    assert_eq!(x.retained_fraction.to_bits(), (2.0_f64.powi(-64)).to_bits());
    let t = TensorProduct::new(p); // exactly norm one
    let tiny_residual = FrobeniusResidual::Log2(-1060.);
    let x = t
        .evaluate_two_error_bound(TwoErrorDecomposition {
            residual: tiny_residual,
            denominator_bits: 0,
            congruence_bits: 1,
        })
        .unwrap();
    // log2(1 + 3 * 2^-1060) = (3/ln 2) * 2^-1060 up to a term
    // far below the smallest positive binary64 number.
    let expected = f64::from_bits(70_911);
    assert!(x.alpha.to_bits().abs_diff(expected.to_bits()) <= 1);
    assert_eq!(
        t.evaluate_two_error_bound(TwoErrorDecomposition {
            residual: FrobeniusResidual::Log2(-1100.0),
            denominator_bits: 0,
            congruence_bits: 1,
        }),
        Err(TwoErrorEvaluationError::ResidualUnderflow),
    );
}
