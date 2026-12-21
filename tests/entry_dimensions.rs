use tensor_geometry::{Point, TensorError, TensorProduct};

fn sites(count: usize) -> Vec<Point> {
    vec![Point::new(0., 0.).unwrap(); count]
}

#[test]
fn dimensions_count_overlapping_repeated_and_singleton_supports() {
    // All coordinates coincide, but support incidences use distinct site IDs.
    let mut tensor = TensorProduct::new(sites(5));
    tensor.add_index(&[2, 0], 2).unwrap();
    tensor.add_index(&[1, 2], 3).unwrap();
    tensor.add_index(&[0, 2], 5).unwrap();
    tensor.add_index(&[3], 7).unwrap();
    tensor.add_index(&[4, 0], 1).unwrap();

    let dims = tensor.local_dimensions();
    let expected: [&[u32]; 5] = [&[2, 5], &[3], &[2, 3, 5], &[7], &[]];
    let expected_values = [10, 3, 30, 7, 1];
    for (site, dim) in dims.iter().enumerate() {
        assert_eq!(dim.factors(), expected[site]);
        assert_eq!(dim.checked_value(), Some(expected_values[site]));
        assert_eq!(
            tensor.local_dimension(site).unwrap().factors(),
            dim.factors()
        );
    }
    assert_eq!(dims.len(), expected.len());
    let ambient = tensor.ambient_entry_count();
    assert_eq!(ambient.factors(), &[2, 2, 3, 3, 5, 5, 7]);
    assert_eq!(ambient.checked_value(), Some(6_300));
}

#[test]
fn counts_every_scalar_entry_not_only_the_nonzero_entries() {
    let mut tensor = TensorProduct::new(sites(3));
    tensor.add_index(&[0, 1], 2).unwrap();
    tensor.add_index(&[1, 2], 3).unwrap();
    let mut dense_reference = Vec::new();
    for a in 0..2 {
        for b in 0..6 {
            for c in 0..3 {
                dense_reference.push(a == b / 3 && c == b % 3);
            }
        }
    }
    assert_eq!(
        dense_reference.iter().filter(|&&nonzero| nonzero).count(),
        6
    );
    assert_eq!(
        tensor.ambient_entry_count().checked_value(),
        Some(dense_reference.len() as u128),
    );
}

#[test]
fn empty_and_isolated_formats_are_unit_products() {
    let empty = TensorProduct::new(sites(0));
    assert!(empty.local_dimensions().is_empty());
    assert!(empty.ambient_entry_count().factors().is_empty());
    assert_eq!(empty.ambient_entry_count().checked_value(), Some(1));
    assert_eq!(empty.ambient_entry_count().log2(), 0.);
    assert_eq!(
        empty.local_dimension(0).unwrap_err(),
        TensorError::UnknownSite(0)
    );

    let isolated = TensorProduct::new(sites(2));
    assert_eq!(isolated.local_dimensions().len(), 2);
    for dim in isolated.local_dimensions() {
        assert_eq!(dim.checked_value(), Some(1));
        assert_eq!(dim.log2(), 0.);
    }
    assert_eq!(isolated.ambient_entry_count().checked_value(), Some(1));
    assert_eq!(
        isolated.local_dimension(usize::MAX).unwrap_err(),
        TensorError::UnknownSite(usize::MAX),
    );
}

#[test]
fn exact_factors_and_log_survive_u128_overflow() {
    let mut tensor = TensorProduct::new(sites(2));
    for _ in 0..2 {
        tensor.add_index(&[0, 1], u32::MAX).unwrap();
    }
    let near_limit = u128::from(u32::MAX).pow(4);
    assert_eq!(
        tensor.ambient_entry_count().checked_value(),
        Some(near_limit)
    );

    for _ in 0..2 {
        tensor.add_index(&[0, 1], u32::MAX).unwrap();
    }
    let count = tensor.ambient_entry_count();
    assert_eq!(
        tensor.local_dimension(0).unwrap().checked_value(),
        Some(near_limit)
    );
    assert_eq!(count.checked_value(), None);
    assert_eq!(count.factors(), &[u32::MAX; 8]);
    assert!((count.log2() - 8. * f64::from(u32::MAX).log2()).abs() < 1e-12);

    tensor.add_index(&[0, 1], u32::MAX).unwrap();
    let dim = tensor.local_dimension(0).unwrap();
    assert_eq!(dim.checked_value(), None);
    assert_eq!(dim.factors(), &[u32::MAX; 5]);
    assert!((dim.log2() - 5. * f64::from(u32::MAX).log2()).abs() < 1e-12);
}
