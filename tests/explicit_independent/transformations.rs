use AxisSelection::{All, Index, Range};
use std::mem::size_of;
use tensor_geometry::explicit::{
    AxisSelection, DenseTensor, Error, IndexingError, Limits, Resource, SparseTensor,
};

#[path = "../../examples/explicit_indexing.rs"]
mod example;

fn tuples(extents: &[usize]) -> Vec<Vec<usize>> {
    match extents.split_first() {
        Some((&size, rest)) => {
            let suffixes = tuples(rest);
            (0..size)
                .flat_map(|digit| {
                    suffixes.iter().map(move |suffix| {
                        let mut tuple = vec![digit];
                        tuple.extend(suffix);
                        tuple
                    })
                })
                .collect()
        }
        None => vec![vec![]],
    }
}

fn selections(len: usize) -> Vec<AxisSelection> {
    let mut out = vec![All];
    for start in 0..len {
        out.push(Index(start));
        for end in (start + 1)..=len {
            out.push(Range { start, end });
        }
    }
    out
}

fn independently_selected(tuple: &[usize], selectors: &[AxisSelection]) -> bool {
    tuple
        .iter()
        .zip(selectors)
        .all(|(&coord, selection)| match *selection {
            All => true,
            Index(index) => coord == index,
            Range { start, end } => coord >= start && coord < end,
        })
}

#[test]
fn explicit_slices_match_independent_tuple_oracle() {
    // All 360 selection triples, including a scalar, a kept length-one axis,
    // a shifted range on each axis, and independently chosen selectors on every axis.
    let extents = [2, 3, 2];
    let axes = tuples(&extents);
    let values = [i64::MIN, 0, 7, -3, 0, -5, 6, 0, 8, 0, -10, i64::MAX];
    let nonzeros = axes
        .iter()
        .cloned()
        .zip(values)
        .rev()
        .filter(|(_, value)| *value != 0)
        .collect::<Vec<_>>();
    let limits = Limits::default();
    let dense = DenseTensor::new(&extents, &values, limits).unwrap();
    let sparse = SparseTensor::new(&extents, &nonzeros, limits).unwrap();
    let mut combinations = 0;
    for x in selections(extents[0]) {
        for y in selections(extents[1]) {
            for z in selections(extents[2]) {
                let selectors = [x, y, z];
                let expected_shape = extents
                    .into_iter()
                    .zip(selectors)
                    .filter_map(|(extent, selection)| match selection {
                        All => Some(extent),
                        Range { start, end } => Some(end - start),
                        Index(_) => None,
                    })
                    .collect::<Vec<_>>();
                let expected = axes
                    .iter()
                    .zip(values)
                    .filter(|(tuple, _)| independently_selected(tuple, &selectors))
                    .map(|(_, value)| value)
                    .collect::<Vec<_>>();
                let expected_sparse = expected
                    .iter()
                    .copied()
                    .enumerate()
                    .filter(|&(_, value)| value != 0)
                    .collect::<Vec<_>>();
                let cut = dense.slice(&selectors, limits).unwrap();
                let sparse_cut = sparse.slice(&selectors, limits).unwrap();
                assert_eq!(cut.shape().extents(), expected_shape, "{selectors:?}");
                assert_eq!(sparse_cut.shape(), cut.shape(), "{selectors:?}");
                assert_eq!(cut.entries(), expected, "{selectors:?}");
                assert_eq!(sparse_cut.entries(), expected_sparse, "{selectors:?}");
                combinations += 1;
            }
        }
    }
    assert_eq!(combinations, 360);
}

#[test]
fn explicit_reshape_preserves_signed_values_and_canonical_offsets() {
    let limits = Limits::default();
    let values = [i64::MIN, 0, 30, -40, 0, i64::MAX];
    let dense = DenseTensor::new(&[2, 3], &values, limits).unwrap();
    let sparse = dense.to_sparse(limits).unwrap();
    for extents in [&[6][..], &[3, 2], &[1, 2, 3, 1], &[2, 3]] {
        let dense_reshaped = dense.reshape(extents, limits).unwrap();
        let sparse_reshaped = sparse.reshape(extents, limits).unwrap();
        assert_eq!(dense_reshaped.shape().extents(), extents);
        assert_eq!(sparse_reshaped.shape().extents(), extents);
        assert_eq!(dense_reshaped.entries(), values);
        assert_eq!(
            sparse_reshaped.entries(),
            &[(0, i64::MIN), (2, 30), (3, -40), (5, i64::MAX)]
        );
        for (tuple, value) in tuples(extents).iter().zip(values) {
            assert_eq!(dense_reshaped.get(tuple).unwrap(), value);
            assert_eq!(sparse_reshaped.get(tuple).unwrap(), value);
        }
    }
    let dense = DenseTensor::new(&[1, 1], &[0], limits).unwrap();
    let sparse = dense.to_sparse(limits).unwrap();
    let dense_scalar = dense.reshape(&[], limits).unwrap();
    let sparse_scalar = sparse.slice(&[Index(0), Index(0)], limits).unwrap();
    assert!(sparse_scalar.shape().extents().is_empty());
    assert_eq!(sparse_scalar.get(&[]).unwrap(), 0);
    assert_eq!(dense_scalar.slice(&[], limits).unwrap().entries(), &[0]);
    assert!(
        sparse_scalar
            .reshape(&[1, 1], limits)
            .unwrap()
            .entries()
            .is_empty()
    );
}

#[test]
fn explicit_indexing_rejects_malformed_requests() {
    let limits = Limits::default();
    let dense = DenseTensor::new(&[2, 3], &[1, 0, 0, 0, 0, 1], limits).unwrap();
    let sparse = dense.to_sparse(limits).unwrap();
    let cases: [(&[AxisSelection], IndexingError); 5] = [
        (
            &[All],
            Error::OrderMismatch {
                expected: 2,
                actual: 1,
            }
            .into(),
        ),
        (
            &[Index(2), All],
            Error::CoordinateOutOfRange {
                axis: 0,
                value: 2,
                extent: 2,
            }
            .into(),
        ),
        (
            &[All, Range { start: 1, end: 1 }],
            IndexingError::InvalidRange {
                axis: 1,
                start: 1,
                end: 1,
                extent: 3,
            },
        ),
        (
            &[All, Range { start: 2, end: 1 }],
            IndexingError::InvalidRange {
                axis: 1,
                start: 2,
                end: 1,
                extent: 3,
            },
        ),
        (
            &[All, Range { start: 1, end: 4 }],
            IndexingError::InvalidRange {
                axis: 1,
                start: 1,
                end: 4,
                extent: 3,
            },
        ),
    ];
    for (selectors, expected) in cases {
        assert_eq!(dense.slice(selectors, limits).unwrap_err(), expected);
        assert_eq!(sparse.slice(selectors, limits).unwrap_err(), expected);
    }
    let cases = [
        (
            &[2, 4][..],
            IndexingError::VolumeMismatch {
                input: 6,
                requested: 8,
            },
        ),
        (&[2, 0], Error::ZeroExtent(1).into()),
        (&[usize::MAX, 2], Error::ShapeOverflow.into()),
    ];
    for (shape, expected) in cases {
        assert_eq!(dense.reshape(shape, limits).unwrap_err(), expected);
        assert_eq!(sparse.reshape(shape, limits).unwrap_err(), expected);
    }
}

#[test]
fn explicit_indexing_budgets_are_cumulative_and_sparse_ambient_is_not_dense() {
    let limits = Limits::default();
    let dense = DenseTensor::new(&[2, 2], &[-1, 0, 0, 2], limits).unwrap();
    let sparse = dense.to_sparse(limits).unwrap();
    for (bounded, resource) in [
        (
            Limits {
                max_order: 1,
                ..limits
            },
            Resource::Order,
        ),
        (
            Limits {
                max_entries: 1,
                ..limits
            },
            Resource::Entries,
        ),
        (
            Limits {
                max_bytes: size_of::<usize>() * 2,
                ..limits
            },
            Resource::Bytes,
        ),
        (
            Limits {
                max_work: 4,
                ..limits
            },
            Resource::Work,
        ),
    ] {
        let error = IndexingError::Storage(Error::LimitExceeded(resource));
        assert_eq!(dense.slice(&[All, All], bounded).unwrap_err(), error);
        assert_eq!(sparse.slice(&[All, All], bounded).unwrap_err(), error);
        assert_eq!(dense.reshape(&[2, 2], bounded).unwrap_err(), error);
        assert_eq!(sparse.reshape(&[2, 2], bounded).unwrap_err(), error);
    }

    let huge = SparseTensor::new(
        &[usize::MAX, 1],
        &[([usize::MAX - 1, 0], i64::MIN), ([0, 0], -2)],
        limits,
    )
    .unwrap();
    let tight = Limits {
        max_entries: 1,
        max_bytes: size_of::<usize>() + size_of::<(usize, i64)>(),
        ..limits
    };
    let small = huge
        .slice(
            &[
                Range {
                    start: 1,
                    end: usize::MAX,
                },
                Index(0),
            ],
            tight,
        )
        .unwrap();
    assert_eq!(small.shape().extents(), &[usize::MAX - 1]);
    assert_eq!(small.entries(), &[(usize::MAX - 2, i64::MIN)]);
    assert_eq!(small.reshape(&[usize::MAX - 1], tight).unwrap(), small);
    let absent = huge
        .slice(
            &[Index(1), Index(0)],
            Limits {
                max_entries: 0,
                max_bytes: 0,
                ..limits
            },
        )
        .unwrap();
    assert_eq!(absent.shape().extents(), &[]);
    assert_eq!(absent.get(&[]).unwrap(), 0);

    // Input entries are borrowed. A smaller output can pass a much tighter
    // entry cap; work still charges inspection of unselected sparse entries.
    let bounded = Limits {
        max_entries: 1,
        max_bytes: size_of::<i64>(),
        ..limits
    };
    assert_eq!(
        dense
            .slice(&[Index(1), Index(1)], bounded)
            .unwrap()
            .entries(),
        &[2]
    );
    assert_eq!(
        huge.slice(
            &[Index(usize::MAX - 1), Index(0)],
            Limits {
                max_work: 10,
                ..limits
            }
        )
        .unwrap_err(),
        IndexingError::Storage(Error::LimitExceeded(Resource::Work))
    );
}

#[test]
fn explicit_indexing_public_example_runs() {
    example::main().unwrap();
}
