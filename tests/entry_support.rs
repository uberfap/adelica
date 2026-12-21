use tensor_geometry::{Point, TensorProduct};

fn sites(count: usize) -> Vec<Point> {
    (0..count)
        .map(|site| Point::new(site as f64, 0.).unwrap())
        .collect()
}

// Enumerate the dense local basis and check equality of repeated labels.
// The expected support count is measured, not computed as a product of
// the independent index cardinalities.
fn dense_counts(site_count: usize, indices: &[(&[usize], u32)]) -> (usize, usize, usize) {
    let mut local = vec![Vec::new(); site_count];
    for (index, &(support, size)) in indices.iter().enumerate() {
        for &site in support {
            local[site].push((index, size as usize));
        }
    }
    let dimensions: Vec<usize> = local
        .iter()
        .map(|entries| entries.iter().map(|&(_, size)| size).product())
        .collect();

    let volume: usize = dimensions.iter().product();
    let mut support_count = 0;
    let mut square_norm = 0;
    let mut labels = vec![None; indices.len()];
    for flat_entry in 0..volume {
        let mut address = flat_entry;
        let mut nonzero = true;
        labels.fill(None);
        for (site, &dimension) in dimensions.iter().enumerate() {
            let mut local_address = address % dimension;
            address /= dimension;
            for &(index, size) in &local[site] {
                let label = local_address % size;
                local_address /= size;
                match labels[index] {
                    Some(previous) => nonzero &= previous == label,
                    None => labels[index] = Some(label),
                }
            }
        }
        let entry = usize::from(nonzero);
        support_count += usize::from(entry != 0);
        square_norm += entry * entry;
    }
    (volume, support_count, square_norm)
}

#[test]
fn matches_dense_oracle_for_every_pair_of_nonempty_four_site_supports() {
    let as_sites = |mask| {
        (0..4)
            .filter(|site| mask & (1 << site) != 0)
            .collect::<Vec<_>>()
    };
    for left_mask in 1..16 {
        for right_mask in 1..16 {
            let left = as_sites(left_mask);
            let right = as_sites(right_mask);
            // Include a singleton and a unit index in every fixture.
            let indices = [
                (&left[..], 2),
                (&right[..], 3),
                (&[0][..], 2),
                (&[0, 2][..], 1),
            ];
            let mut tensor = TensorProduct::new(sites(4));
            for &(support, size) in &indices {
                tensor.add_index(support, size).unwrap();
            }
            let (volume, count, squared_norm) = dense_counts(4, &indices);
            let support = tensor.nonzero_entry_count();
            assert_eq!(
                tensor.ambient_entry_count().checked_value(),
                Some(volume as u128)
            );
            assert_eq!(support.checked_value(), Some(count as u128));
            assert_eq!(support.factors(), &[2, 3, 2]);
            assert_eq!(tensor.frobenius_norm(), Some((squared_norm as f64).sqrt()));
            assert!(
                (tensor.log2_frobenius_norm() - (squared_norm as f64).log2() / 2.).abs() < 1e-14
            );
        }
    }
}

#[test]
fn no_indices_or_only_unit_indices_give_one_nonzero_scalar_entry() {
    for site_count in [0, 2] {
        let mut tensor = TensorProduct::new(sites(site_count));
        if site_count > 0 {
            tensor.add_index(&[0, 1], 1).unwrap();
        }
        assert!(tensor.nonzero_entry_count().factors().is_empty());
        assert_eq!(tensor.nonzero_entry_count().checked_value(), Some(1));
        assert_eq!(tensor.log2_frobenius_norm(), 0.);
        assert_eq!(tensor.frobenius_norm(), Some(1.));
    }
}

#[test]
fn integer_and_squared_float_overflow_do_not_prevent_norm_estimates() {
    let mut tensor = TensorProduct::new(sites(2));
    for _ in 0..66 {
        tensor.add_index(&[0, 1], 1 << 31).unwrap();
    }
    let support = tensor.nonzero_entry_count();
    assert_eq!(support.factors(), &[1 << 31; 66]);
    assert_eq!(support.checked_value(), None);
    assert_eq!(support.log2(), 2046.);
    assert_eq!(tensor.log2_frobenius_norm(), 1023.);
    let large = 2_f64.powi(1023);
    assert_eq!(tensor.frobenius_norm(), Some(large));

    tensor.add_index(&[0], 2).unwrap();
    assert_eq!(tensor.log2_frobenius_norm(), 1023.5);
    assert_eq!(
        tensor.frobenius_norm(),
        Some(large * std::f64::consts::SQRT_2)
    );

    tensor.add_index(&[0], 2).unwrap();
    assert_eq!(tensor.log2_frobenius_norm(), 1024.);
    assert_eq!(tensor.frobenius_norm(), None);
}
