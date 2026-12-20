use super::*;

fn no_limits() -> Limits {
    Limits {
        max_order: usize::MAX,
        max_entries: usize::MAX,
        max_bytes: usize::MAX,
        max_work: usize::MAX,
    }
}

fn coordinates(shape: &[usize]) -> Vec<Vec<usize>> {
    // Enumerate the Cartesian product directly, independent of offset decode.
    let mut tuples = vec![vec![]];
    for &extent in shape {
        tuples = tuples
            .into_iter()
            .flat_map(|prefix| {
                (0..extent).map(move |d| {
                    let mut coordinate = prefix.clone();
                    coordinate.push(d);
                    coordinate
                })
            })
            .collect();
    }
    tuples
}

fn permutations(order: usize) -> Vec<Vec<usize>> {
    let mut sequences = vec![vec![]];
    for i in 0..order {
        sequences = sequences
            .into_iter()
            .flat_map(|seq| {
                (0..=seq.len()).map(move |position| {
                    let mut next = seq.clone();
                    next.insert(position, i);
                    next
                })
            })
            .collect();
    }
    sequences
}

fn expected_value(coordinates: &[usize]) -> i64 {
    let sum = coordinates
        .iter()
        .enumerate()
        .map(|(i, &d)| (i as i64 + 2) * d as i64)
        .sum::<i64>();
    if sum % 3 == 0 { 0 } else { sum - 9 }
}

#[test]
fn all_small_axis_masks_match_independently_enumerated_side_products() {
    let limits = Limits::default();
    for extents in [
        &[][..],
        &[2],
        &[1, 3],
        &[2, 1, 3],
        &[2, 3, 2, 2],
        &[2, 1, 2, 3, 2],
    ] {
        let entries = coordinates(extents)
            .iter()
            .map(|point| expected_value(point))
            .collect::<Vec<_>>();
        let dense = DenseTensor::new(extents, &entries, limits).unwrap();
        let sparse = dense.to_sparse(limits).unwrap();
        for mask in 0..1_usize << extents.len() {
            let choose_rows: Vec<_> = (0..extents.len()).map(|i| mask & (1 << i) != 0).collect();
            let rows: Vec<_> = extents
                .iter()
                .zip(&choose_rows)
                .filter_map(|(&d, &r)| r.then_some(d))
                .collect();
            let cols: Vec<_> = extents
                .iter()
                .zip(&choose_rows)
                .filter_map(|(&d, &r)| (!r).then_some(d))
                .collect();
            let (rows, cols) = (coordinates(&rows), coordinates(&cols));
            let mut expected = Vec::new();
            for row in &rows {
                for col in &cols {
                    let mut r = row.iter().copied();
                    let mut c = col.iter().copied();
                    let input: Vec<_> = choose_rows
                        .iter()
                        .map(|&is_row| {
                            if is_row {
                                r.next().unwrap()
                            } else {
                                c.next().unwrap()
                            }
                        })
                        .collect();
                    expected.push(expected_value(&input));
                }
            }
            let a = dense.flatten(&choose_rows, limits).unwrap();
            let b = sparse.flatten(&choose_rows, limits).unwrap();
            assert_eq!(a.dimensions(), (rows.len(), cols.len()));
            assert_eq!(b.dimensions(), (rows.len(), cols.len()));
            assert_eq!(a.entries(), expected);
            let expected_sparse: Vec<_> = expected
                .into_iter()
                .enumerate()
                .filter(|&(_, v)| v != 0)
                .collect();
            assert_eq!(b.entries(), expected_sparse);
        }
    }
}

#[test]
fn all_five_axis_permutations_preserve_coordinates_and_canonical_order() {
    let shape = [2, 3, 1, 2, 2];
    let limits = Limits::default();
    let points = coordinates(&shape);
    let entries: Vec<_> = points.iter().map(|x| expected_value(x)).collect();
    let original = DenseTensor::new(&shape, &entries, limits).unwrap();
    // Force COO construction from deliberately reverse-ordered coordinates.
    let coo: Vec<_> = points
        .into_iter()
        .rev()
        .map(|x| {
            let v = expected_value(&x);
            (x, v)
        })
        .filter(|(_, v)| *v != 0)
        .collect();
    let sparse = SparseTensor::new(&shape, &coo, limits).unwrap();
    assert_eq!(
        sparse.iter_nonzero().collect::<Vec<_>>(),
        original.iter_nonzero().collect::<Vec<_>>()
    );
    assert_eq!(sparse.to_dense(limits).unwrap(), original);
    for order in permutations(shape.len()) {
        let dense_permuted = original.permute_axes(&order, limits).unwrap();
        let sparse_permuted = sparse.permute_axes(&order, limits).unwrap();
        let expected_shape: Vec<_> = order.iter().map(|&i| shape[i]).collect();
        let mut inverse = [0; 5];
        for (i, &old) in order.iter().enumerate() {
            inverse[old] = i;
        }
        let expected: Vec<_> = coordinates(&expected_shape)
            .iter()
            .map(|x| expected_value(&inverse.map(|i| x[i])))
            .collect();
        assert_eq!(dense_permuted.shape().extents(), expected_shape);
        assert_eq!(sparse_permuted.shape().extents(), expected_shape);
        assert_eq!(dense_permuted.entries(), expected);
        assert_eq!(
            sparse_permuted.iter_nonzero().collect::<Vec<_>>(),
            dense_permuted.iter_nonzero().collect::<Vec<_>>()
        );
        assert_eq!(sparse_permuted.to_dense(limits).unwrap(), dense_permuted);
    }
}

#[test]
fn scalar_zero_and_lookup_semantics() {
    let lim = Limits::default();
    let scalar = DenseTensor::new(&[], &[-4], lim).unwrap();
    let coo = SparseTensor::new(&[], &[([], -4)], lim).unwrap();
    assert_eq!(scalar.shape().volume(), 1);
    assert_eq!(
        scalar.shape().coordinates(0, lim).unwrap(),
        Vec::<usize>::new()
    );
    assert_eq!(scalar.shape().offset(&[]).unwrap(), 0);
    assert_eq!(coo.get(&[]).unwrap(), -4);
    let zero = SparseTensor::new::<[usize; 0]>(&[], &[], lim).unwrap();
    assert_eq!(zero.get(&[]).unwrap(), 0);
    assert_eq!(zero.flatten(&[], lim).unwrap().dimensions(), (1, 1));
    assert!(zero.permute_axes(&[], lim).unwrap().entries().is_empty());
    assert_eq!(
        coo.permute_axes(&[], lim).unwrap().to_dense(lim).unwrap(),
        scalar
    );
    assert_eq!(scalar.flatten(&[], lim).unwrap().entries(), [-4]);
    assert_eq!(scalar.permute_axes(&[], lim).unwrap(), scalar);
}

#[test]
fn typed_input_errors_include_extent_coordinate_and_permutation_errors() {
    let lim = Limits::default();
    assert_eq!(Shape::new(&[2, 0, 3], lim), Err(Error::ZeroExtent(1)));
    assert_eq!(Shape::new(&[usize::MAX, 2], lim), Err(Error::ShapeOverflow));
    let shape = Shape::new(&[2, 3], lim).unwrap();
    assert_eq!(shape.offset(&[1, 2]).unwrap(), 5);
    assert_eq!(shape.coordinates(5, lim).unwrap(), [1, 2]);
    assert_eq!(
        shape.coordinates(6, lim),
        Err(Error::LinearOffsetOutOfRange {
            offset: 6,
            volume: 6
        })
    );
    assert_eq!(
        shape.offset(&[1, 3]),
        Err(Error::CoordinateOutOfRange {
            axis: 1,
            value: 3,
            extent: 3
        })
    );
    assert_eq!(
        DenseTensor::new(&[2, 3], &[1, 2], lim),
        Err(Error::EntryCountMismatch {
            expected: 6,
            actual: 2
        })
    );
    assert_eq!(
        SparseTensor::new(&[2, 3], &[([0, 0], 0)], lim),
        Err(Error::ExplicitZero(0))
    );
    assert_eq!(
        SparseTensor::new(&[2, 3], &[([1, 2], 4), ([0, 1], 7), ([1, 2], -4)], lim),
        Err(Error::DuplicateCoordinate(5))
    );
    let tensor = DenseTensor::new(&[2, 3], &[0; 6], lim).unwrap();
    assert_eq!(
        tensor.permute_axes(&[0], lim),
        Err(Error::OrderMismatch {
            expected: 2,
            actual: 1
        })
    );
    assert_eq!(
        tensor.permute_axes(&[1, 1], lim),
        Err(Error::DuplicateAxis(1))
    );
    assert_eq!(
        tensor.permute_axes(&[0, 2], lim),
        Err(Error::AxisOutOfRange { axis: 2, order: 2 })
    );
    assert_eq!(
        tensor.flatten(&[true], lim),
        Err(Error::OrderMismatch {
            expected: 2,
            actual: 1
        })
    );
}

#[test]
fn each_resource_is_checked_and_huge_coo_does_not_expand() {
    let lim = Limits::default();
    assert_eq!(
        Shape::new(
            &[1],
            Limits {
                max_order: 0,
                ..lim
            }
        ),
        Err(Error::LimitExceeded(Resource::Order))
    );
    assert_eq!(
        Shape::new(&[1], Limits { max_work: 0, ..lim }),
        Err(Error::LimitExceeded(Resource::Work))
    );
    assert_eq!(
        DenseTensor::new(
            &[1],
            &[0],
            Limits {
                max_entries: 0,
                ..lim
            }
        ),
        Err(Error::LimitExceeded(Resource::Entries))
    );
    assert_eq!(
        DenseTensor::new(
            &[1],
            &[0],
            Limits {
                max_bytes: 0,
                ..lim
            }
        ),
        Err(Error::LimitExceeded(Resource::Bytes))
    );
    let tensor =
        SparseTensor::new(&[usize::MAX, 1], &[([usize::MAX - 1, 0], i64::MIN)], lim).unwrap();
    assert_eq!(tensor.shape().volume(), usize::MAX);
    assert_eq!(tensor.get(&[usize::MAX - 1, 0]).unwrap(), i64::MIN);
    assert_eq!(tensor.get(&[0, 0]).unwrap(), 0);
    assert_eq!(
        tensor.permute_axes(&[1, 0], lim).unwrap().entries(),
        [(usize::MAX - 1, i64::MIN)]
    );
    let row = tensor.flatten(&[false, true], lim).unwrap();
    assert_eq!(row.dimensions(), (1, usize::MAX));
    assert_eq!(row.entries(), [(usize::MAX - 1, i64::MIN)]);
    assert_eq!(
        tensor.to_dense(lim),
        Err(Error::LimitExceeded(Resource::Entries))
    );
    assert!(matches!(
        tensor.to_dense(no_limits()),
        Err(Error::LimitExceeded(Resource::Bytes | Resource::Work))
    ));
}

#[test]
fn adopted_coo_buffer_validates_full_canonical_invariant() {
    let mut b = Budget::new(Limits::default());
    let shape = Shape::checked(&[3], &mut b).unwrap();
    let mut correct = b.reserve(2).unwrap();
    correct.extend([(0, 1), (2, -1)]);
    assert_eq!(
        SparseTensor::from_sorted_entries(shape.clone(), correct, &mut b)
            .unwrap()
            .entries(),
        [(0, 1), (2, -1)]
    );
    assert_eq!(
        SparseTensor::from_sorted_entries(shape.clone(), vec![(2, 1), (0, 1)], &mut b),
        Err(Error::UnsortedCoordinate {
            previous: 2,
            current: 0
        })
    );
    assert_eq!(
        SparseTensor::from_sorted_entries(shape, vec![(3, 1)], &mut b),
        Err(Error::LinearOffsetOutOfRange {
            offset: 3,
            volume: 3
        })
    );
}
#[test]
fn flatten_keeps_linear_order_without_charging_reindex_or_sort_work() {
    let limits = Limits::default();
    let dense = DenseTensor::new(&[2, 1, 2], &[0, 7, 0, 9], limits).unwrap();
    let sparse = dense.to_sparse(limits).unwrap();
    let work_limit = Limits {
        max_work: 7,
        ..limits
    };
    assert_eq!(
        dense
            .flatten(&[true, false, false], work_limit)
            .unwrap()
            .entries(),
        [0, 7, 0, 9]
    );
    assert_eq!(
        sparse
            .flatten(&[true, false, false], work_limit)
            .unwrap()
            .entries(),
        [(1, 7), (3, 9)]
    );
    assert_eq!(
        dense.flatten(&[false, false, true], work_limit),
        Err(Error::LimitExceeded(Resource::Work))
    );
    assert_eq!(
        sparse.flatten(&[false, false, true], work_limit),
        Err(Error::LimitExceeded(Resource::Work))
    );
}
#[test]
fn explicit_zero_is_never_hidden_by_a_duplicate() {
    let limits = Limits::default();
    for entries in [[([1], 0), ([1], 8)], [([1], 8), ([1], 0)]] {
        assert_eq!(
            SparseTensor::new(&[2], &entries, limits),
            Err(Error::ExplicitZero(1))
        );
    }
}
