use tensor_geometry::{Point, SpectralError, TensorProduct, spectral_direct_sum_cost};

fn p(x: f64, y: f64) -> Point {
    Point::new(x, y).unwrap()
}

fn product(points: &[Point], factors: &[(&[usize], u32)]) -> TensorProduct {
    let mut term = TensorProduct::new(points.to_vec());
    for &(sites, cardinality) in factors {
        term.add_index(sites, cardinality).unwrap();
    }
    term
}

#[test]
fn two_point_block_sum_agrees_with_matrix_rank() {
    let sites = [p(0., 0.), p(3., 4.)];
    let left = product(&sites, &[(&[0, 1], 2)]);
    let right = product(&sites, &[(&[0, 1], 8)]);
    let unit = product(&sites, &[]);
    let value = spectral_direct_sum_cost(&[left, right, unit]).unwrap();
    // Independent check: the block-diagonal matrix has rank 2 + 8 + 1.
    assert!((value - 5. * 11_f64.log2()).abs() < 1e-13);
}

#[test]
fn triangle_uses_the_whole_placement_scale() {
    let sites = [p(0., 0.), p(3., 0.), p(0., 4.)];
    let wire = product(&sites, &[(&[0, 1], 4)]);
    let diagonal = product(&sites, &[(&[0, 1, 2], 4)]);
    let unit = product(&sites, &[]);
    let value = spectral_direct_sum_cost(&[wire, diagonal, unit]).unwrap();
    // The full scale is 6. The summand costs 6, 12 and 0 give 2 + 4 + 1.
    assert!((value - 6. * 7_f64.log2()).abs() < 1e-13);
}

#[test]
fn large_unlogged_values_are_not_materialized() {
    let sites = [p(0., 0.), p(1., 0.)];
    let mut high = product(&sites, &[]);
    for _ in 0..50 {
        high.add_index(&[0, 1], 1 << 30).unwrap();
    }
    let unit = product(&sites, &[]);
    assert_eq!(
        spectral_direct_sum_cost(std::slice::from_ref(&high)),
        Ok(1500.)
    );
    assert_eq!(
        spectral_direct_sum_cost(&[high.clone(), unit, high]),
        Ok(1501.)
    );
}

#[test]
fn validates_placement_and_handles_coincident_sites() {
    assert_eq!(spectral_direct_sum_cost(&[]), Err(SpectralError::EmptySum));
    assert_eq!(
        spectral_direct_sum_cost(&[product(&[], &[])]),
        Err(SpectralError::EmptyPlacement),
    );
    let sites = [p(0., 0.), p(1., 0.)];
    let reversed = [sites[1], sites[0]];
    let a = product(&sites, &[]);
    let b = product(&reversed, &[]);
    assert_eq!(
        spectral_direct_sum_cost(&[a, b]),
        Err(SpectralError::PlacementMismatch { summand: 1 }),
    );

    let a = product(&[p(0., 0.), p(-0., 0.)], &[(&[0, 1], 7)]);
    let b = product(&[p(-0., 0.), p(0., -0.)], &[(&[0, 1], 13)]);
    assert_eq!(spectral_direct_sum_cost(&[a, b]), Ok(0.));
}

#[test]
fn checks_final_overflow_without_requiring_an_unused_scale() {
    let far = product(&[p(-f64::MAX, 0.), p(f64::MAX, 0.)], &[]);
    assert_eq!(spectral_direct_sum_cost(std::slice::from_ref(&far)), Ok(0.));
    assert_eq!(
        spectral_direct_sum_cost(&[far.clone(), far]),
        Err(SpectralError::Unrepresentable),
    );

    let large = product(&[p(0., 0.), p(f64::MAX, 0.)], &[]);
    assert_eq!(
        spectral_direct_sum_cost(&[large.clone(), large.clone()]),
        Ok(f64::MAX)
    );
    assert_eq!(
        spectral_direct_sum_cost(&[large.clone(), large.clone(), large]),
        Err(SpectralError::Unrepresentable),
    );
}
