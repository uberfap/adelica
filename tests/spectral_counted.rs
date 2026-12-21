use std::num::NonZeroU128;
use tensor_geometry::{
    Point, SpectralError, TensorProduct, spectral_counted_direct_sum_cost, spectral_direct_sum_cost,
};

fn p(x: f64, y: f64) -> Point {
    Point::new(x, y).unwrap()
}

fn count(value: u128) -> NonZeroU128 {
    NonZeroU128::new(value).unwrap()
}

fn product(points: &[Point], factors: &[(&[usize], u32)]) -> TensorProduct {
    let mut term = TensorProduct::new(points.to_vec());
    for &(sites, cardinality) in factors {
        term.add_index(sites, cardinality).unwrap();
    }
    term
}

#[test]
fn positive_counts_match_explicit_repetition() {
    let sites = [p(0., 0.), p(3., 0.), p(0., 4.)];
    let wire = product(&sites, &[(&[0, 1], 4)]);
    let diagonal = product(&sites, &[(&[0, 1, 2], 4)]);
    let unit = product(&sites, &[]);
    let unweighted = [wire.clone(), diagonal.clone(), unit.clone()];
    let as_one_each = [(&wire, count(1)), (&diagonal, count(1)), (&unit, count(1))];
    assert_eq!(
        spectral_counted_direct_sum_cost(&as_one_each),
        spectral_direct_sum_cost(&unweighted)
    );

    for copies in 1..=16 {
        let counted = [
            (&wire, count(copies as u128)),
            (&diagonal, count(2)),
            (&unit, count(7)),
        ];
        let mut expanded = vec![wire.clone(); copies];
        expanded.extend([diagonal.clone(), diagonal.clone()]);
        expanded.extend(vec![unit.clone(); 7]);
        let actual = spectral_counted_direct_sum_cost(&counted).unwrap();
        let explicit = spectral_direct_sum_cost(&expanded).unwrap();
        // Full scale 6, with unlogged wire, diagonal and unit values 2, 4 and 1.
        let oracle = 6. * ((2 * copies + 15) as f64).log2();
        assert!((actual - explicit).abs() < 1e-13);
        assert!((actual - oracle).abs() < 1e-13);
    }
}

#[test]
fn large_counts_match_an_independent_high_precision_oracle() {
    let sites = [p(0., 0.), p(3., 0.), p(0., 4.)];
    let horizontal = product(&sites, &[(&[0, 1], 3)]);
    let vertical = product(&sites, &[(&[0, 2], 5)]);
    let diagonal = product(&sites, &[(&[0, 1, 2], 7)]);
    let a = (1_u128 << 126) + 17;
    let b = (1_u128 << 124) + 19;
    let c = (1_u128 << 125) + 53;
    // 100-digit decimal reference for 6 log2(a sqrt(3) + b 5^(2/3) + 7c).
    let expected = 771.456_310_212_254_3;
    for terms in [
        [
            (&horizontal, count(a)),
            (&vertical, count(b)),
            (&diagonal, count(c)),
        ],
        [
            (&diagonal, count(c)),
            (&vertical, count(b)),
            (&horizontal, count(a)),
        ],
    ] {
        let actual = spectral_counted_direct_sum_cost(&terms).unwrap();
        assert!((actual - expected).abs() <= 4. * f64::EPSILON * expected);
    }
}

#[test]
fn neither_total_count_nor_unlogged_values_need_fit() {
    let sites = [p(0., 0.), p(1., 0.)];
    let unit = product(&sites, &[]);
    let copies = count(1_u128 << 127);
    assert_eq!(
        spectral_counted_direct_sum_cost(&[(&unit, copies), (&unit, copies)]),
        Ok(128.)
    );

    let mut large = product(&sites, &[]);
    for _ in 0..50 {
        large.add_index(&[0, 1], 1 << 30).unwrap();
    }
    let mut larger = large.clone();
    larger.add_index(&[0, 1], 2).unwrap();
    let actual = spectral_counted_direct_sum_cost(&[(&large, copies), (&larger, copies)]).unwrap();
    // 2^127 (2^1500 + 2^1501) = 3 × 2^1627.
    assert!((actual - (1627. + 3_f64.log2())).abs() <= 1e-12);
}

#[test]
fn validates_counted_groups_before_evaluating_costs() {
    let empty = product(&[], &[]);
    let far = product(&[p(-f64::MAX, 0.), p(f64::MAX, 0.)], &[(&[0, 1], 2)]);
    let point = product(&[p(0., 0.)], &[]);
    assert_eq!(
        spectral_counted_direct_sum_cost(&[]),
        Err(SpectralError::EmptySum)
    );
    assert_eq!(
        spectral_counted_direct_sum_cost(&[(&empty, count(2))]),
        Err(SpectralError::EmptyPlacement)
    );
    assert_eq!(
        spectral_counted_direct_sum_cost(&[(&far, count(2)), (&point, count(1))]),
        Err(SpectralError::PlacementMismatch { summand: 1 })
    );
}

#[test]
fn coincident_sites_and_overflow_have_the_explicit_sum_semantics() {
    let a = product(&[p(0., 0.), p(-0., 0.)], &[(&[0, 1], 9)]);
    let b = product(&[p(-0., 0.), p(0., -0.)], &[]);
    assert_eq!(
        spectral_counted_direct_sum_cost(&[(&a, count(u128::MAX)), (&b, count(u128::MAX))]),
        Ok(0.)
    );

    let far = product(&[p(-f64::MAX, 0.), p(f64::MAX, 0.)], &[]);
    assert_eq!(
        spectral_counted_direct_sum_cost(&[(&far, count(1))]),
        Ok(0.)
    );
    assert_eq!(
        spectral_counted_direct_sum_cost(&[(&far, count(2))]),
        Err(SpectralError::Unrepresentable)
    );
    let large = product(&[p(0., 0.), p(f64::MAX, 0.)], &[]);
    assert_eq!(
        spectral_counted_direct_sum_cost(&[(&large, count(2))]),
        Ok(f64::MAX)
    );
    assert_eq!(
        spectral_counted_direct_sum_cost(&[(&large, count(3))]),
        Err(SpectralError::Unrepresentable)
    );
}
