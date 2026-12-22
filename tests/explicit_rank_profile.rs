//! Check the public profile against independent exhaustive coordinate and minor oracles.

use tensor_geometry::explicit::{
    DenseTensor, Error, Field, Limits, RankProfileError, RankProfileLimits, Resource, SparseTensor,
};

const FIELDS: [(Field, Option<i64>); 3] = [
    (Field::Rational, None),
    (Field::F2, Some(2)),
    (Field::F3, Some(3)),
];

fn tuples(shape: &[usize]) -> Vec<Vec<usize>> {
    let Some((&extent, rest)) = shape.split_first() else {
        return vec![vec![]];
    };
    let suffixes = tuples(rest);
    (0..extent)
        .flat_map(|i| {
            suffixes.iter().map(move |suffix| {
                let mut out = vec![i];
                out.extend(suffix);
                out
            })
        })
        .collect()
}

fn oracle_flatten(shape: &[usize], entries: &[i64], row_axes: &[bool]) -> (usize, usize, Vec<i64>) {
    let row_shape: Vec<_> = (0..shape.len())
        .filter(|&i| row_axes[i])
        .map(|i| shape[i])
        .collect();
    let col_shape: Vec<_> = (0..shape.len())
        .filter(|&i| !row_axes[i])
        .map(|i| shape[i])
        .collect();
    let left = tuples(&row_shape);
    let right = tuples(&col_shape);
    let coordinates = tuples(shape);
    let mut flat = vec![];
    for row in &left {
        for col in &right {
            let mut r = row.iter();
            let mut c = col.iter();
            let coordinate: Vec<_> = row_axes
                .iter()
                .map(|&is_row| *if is_row { r.next() } else { c.next() }.unwrap())
                .collect();
            let offset = coordinates.iter().position(|x| *x == coordinate).unwrap();
            flat.push(entries[offset]);
        }
    }
    (left.len(), right.len(), flat)
}

fn determinant(data: &[i64], cols: usize, rows: &[usize], columns: &[usize]) -> i64 {
    let Some((&row, rest)) = rows.split_first() else {
        return 1;
    };
    columns
        .iter()
        .enumerate()
        .map(|(i, &column)| {
            let others: Vec<_> = columns.iter().copied().filter(|&j| j != column).collect();
            let term = data[row * cols + column] * determinant(data, cols, rest, &others);
            if i & 1 == 0 { term } else { -term }
        })
        .sum()
}

fn subsets(n: usize, k: usize) -> Vec<Vec<usize>> {
    (1usize..1usize << n)
        .filter(|m| m.count_ones() as usize == k)
        .map(|m| (0..n).filter(|i| m & (1usize << i) != 0).collect())
        .collect()
}

fn oracle_rank(entries: &[i64], rows: usize, cols: usize, modulus: Option<i64>) -> usize {
    for k in (1..=rows.min(cols)).rev() {
        let columns = subsets(cols, k);
        for rows in subsets(rows, k) {
            for subset in &columns {
                let det = determinant(entries, cols, &rows, subset);
                if modulus.map_or(det, |prime| det.rem_euclid(prime)) != 0 {
                    return k;
                }
            }
        }
    }
    0
}

fn verify_profiles(shape: &[usize], entries: &[i64]) {
    let limits = RankProfileLimits::default();
    let dense = DenseTensor::new(shape, entries, limits.tensor).unwrap();
    let coo: Vec<_> = tuples(shape)
        .into_iter()
        .zip(entries.iter().copied())
        .filter(|&(_, v)| v != 0)
        .rev()
        .collect();
    let sparse = SparseTensor::new(shape, &coo, limits.tensor).unwrap();
    let count = (1usize << (shape.len() - 1)) - 1;
    for (field, modulus) in FIELDS {
        let profile = dense.bipartition_rank_profile(field, limits).unwrap();
        assert_eq!(
            profile,
            sparse.bipartition_rank_profile(field, limits).unwrap()
        );
        assert_eq!(profile.field(), field);
        assert_eq!(profile.order(), shape.len());
        assert_eq!(profile.cuts().len(), count);
        let mut expected = Vec::new();
        for mask in 1..=count {
            let axes: Vec<_> = (0..shape.len())
                .map(|i| (mask << 1) & (1 << i) != 0)
                .collect();
            let cut = profile.cuts()[mask - 1];
            assert_eq!(cut.mask(), mask);
            assert!(cut.row_axes().eq(axes.iter().copied()));
            let (rows, cols, flat) = oracle_flatten(shape, entries, &axes);
            assert_eq!(cut.dimensions, (rows, cols));
            let exact = oracle_rank(&flat, rows, cols, modulus);
            assert_eq!(cut.rank, exact, "{shape:?} {entries:?} {field:?} {mask}");
            let complement: Vec<_> = axes.iter().map(|x| !x).collect();
            let (rows, cols, flat) = oracle_flatten(shape, entries, &complement);
            assert_eq!(oracle_rank(&flat, rows, cols, modulus), exact);
            expected.push(exact);
        }
        let minimum = expected.iter().min().unwrap();
        let maximum = expected.iter().max().unwrap();
        let pair = profile.extrema().unwrap();
        assert_eq!(
            pair.minimum.mask(),
            1 + expected.iter().position(|r| r == minimum).unwrap()
        );
        assert_eq!(
            pair.maximum.mask(),
            1 + expected.iter().position(|r| r == maximum).unwrap()
        );
        assert_eq!(
            dense.bipartition_rank_extrema(field, limits),
            Ok(Some(pair))
        );
        assert_eq!(
            sparse.bipartition_rank_extrema(field, limits),
            Ok(Some(pair))
        );
    }
}

#[test]
fn profiles_match_independent_minors_exhaustively_and_on_signed_heterogeneous_shapes() {
    for bits in 0_u16..256 {
        let values = std::array::from_fn::<_, 8, _>(|i| i64::from((bits >> i) & 1));
        verify_profiles(&[2, 2, 2], &values);
    }
    let mut state = 0x7261_6e6b_7072_6f66_u64;
    for shape in [[1, 3, 2, 2], [2, 2, 2, 2], [2, 1, 3, 2], [1, 1, 1, 1]] {
        for _ in 0..24 {
            let values: Vec<_> = (0..shape.iter().product::<usize>())
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1);
                    ((state >> 29) % 9) as i64 - 4
                })
                .collect();
            verify_profiles(&shape, &values);
        }
    }
}

#[test]
fn singleton_extent_is_still_an_axis_and_trivial_orders_have_no_cuts() {
    let limits = RankProfileLimits {
        max_cuts: 0,
        tensor: Limits {
            max_work: 0,
            max_bytes: 0,
            max_entries: 0,
            ..Limits::default()
        },
    };
    for shape in [vec![], vec![2]] {
        let dense =
            DenseTensor::new(&shape, &vec![2; shape.iter().product()], Limits::default()).unwrap();
        let sparse = dense.to_sparse(Limits::default()).unwrap();
        let profile = dense.bipartition_rank_profile(Field::F2, limits).unwrap();
        assert!(profile.cuts().is_empty());
        assert_eq!(profile.extrema(), None);
        assert_eq!(dense.bipartition_rank_extrema(Field::F2, limits), Ok(None));
        assert_eq!(
            sparse.bipartition_rank_profile(Field::F2, limits),
            Ok(profile)
        );
    }
    let dense = DenseTensor::new(&[1, 1, 1, 1, 1], &[3], Limits::default()).unwrap();
    let sparse = dense.to_sparse(Limits::default()).unwrap();
    let limits = RankProfileLimits {
        tensor: Limits {
            max_entries: 2,
            ..Limits::default()
        },
        ..RankProfileLimits::default()
    };
    assert_eq!(
        sparse.bipartition_rank_profile(Field::F3, limits),
        Err(RankProfileError::Explicit(Error::LimitExceeded(
            Resource::Entries
        )))
    );
    let pair = sparse
        .bipartition_rank_extrema(Field::F3, limits)
        .unwrap()
        .unwrap();
    assert_eq!(pair.minimum, pair.maximum);
    assert_eq!(pair.minimum.mask(), 1);
    assert_eq!(pair.minimum.rank, 0);
}

#[test]
fn cut_count_and_shared_resource_limits_are_admission_errors() {
    let limits = RankProfileLimits::default();
    let tensor = DenseTensor::new(&[2, 2, 2], &[1, 0, 0, 0, 0, 0, 0, 1], limits.tensor).unwrap();
    assert_eq!(
        tensor.bipartition_rank_profile(
            Field::Rational,
            RankProfileLimits {
                max_cuts: 2,
                ..limits
            }
        ),
        Err(RankProfileError::CutLimit {
            order: 3,
            required: Some(3),
            limit: 2
        })
    );
    // Every flatten/rank is affordable alone; cumulative work/bytes across
    // all three cuts must not reset at either boundary.
    for (resource, cap) in [
        (
            Resource::Work,
            Limits {
                max_work: 100,
                ..limits.tensor
            },
        ),
        (
            Resource::Bytes,
            Limits {
                max_bytes: 100,
                ..limits.tensor
            },
        ),
    ] {
        for mask in [
            [false, true, false],
            [false, false, true],
            [false, true, true],
        ] {
            let matrix = tensor.flatten(&mask, cap).unwrap();
            assert_eq!(matrix.rank(Field::F3, cap), Ok(2));
        }
        let limits = RankProfileLimits {
            tensor: cap,
            ..limits
        };
        assert_eq!(
            tensor.bipartition_rank_extrema(Field::F3, limits),
            Err(RankProfileError::Explicit(Error::LimitExceeded(resource)))
        );
    }
    let width = usize::BITS as usize;
    for (order, required) in [(width + 1, Some(usize::MAX)), (width + 2, None)] {
        let tensor_limits = Limits {
            max_order: order,
            ..limits.tensor
        };
        let empty = SparseTensor::new::<[usize; 0]>(&vec![1; order], &[], tensor_limits).unwrap();
        assert_eq!(
            empty.bipartition_rank_extrema(
                Field::Rational,
                RankProfileLimits {
                    tensor: tensor_limits,
                    ..limits
                }
            ),
            Err(RankProfileError::CutLimit {
                order,
                required,
                limit: limits.max_cuts
            })
        );
    }
    assert_eq!(
        tensor.bipartition_rank_profile(
            Field::F2,
            RankProfileLimits {
                tensor: Limits {
                    max_order: 2,
                    ..limits.tensor
                },
                ..limits
            }
        ),
        Err(RankProfileError::Explicit(Error::LimitExceeded(
            Resource::Order
        )))
    );
}

#[test]
fn sparse_profiles_never_construct_the_ambient_dense_tensor() {
    let l = RankProfileLimits::default();
    let extent = 1usize << (usize::BITS / 3);
    let tensor = SparseTensor::new(
        &[extent, extent, 2],
        &[([0, 0, 0], 1), ([extent - 1, extent - 1, 1], 2)],
        l.tensor,
    )
    .unwrap();
    assert!(tensor.shape().volume() > l.tensor.max_entries);
    for (field, expected) in [(Field::Rational, 2), (Field::F2, 1), (Field::F3, 2)] {
        let profile = tensor.bipartition_rank_profile(field, l).unwrap();
        assert_eq!(profile.cuts().len(), 3);
        assert!(profile.cuts().iter().all(|c| c.rank == expected));
        assert_eq!(profile.extrema().unwrap().maximum.mask(), 1);
    }
}

#[test]
fn rational_arithmetic_failure_cannot_turn_into_a_modular_result() {
    let n = i64::MAX;
    let entries = [n, n - 1, n - 2, n - 1, -n, n, n - 2, n - 3, -n];
    let l = RankProfileLimits::default();
    let dense = DenseTensor::new(&[3, 3], &entries, l.tensor).unwrap();
    // An improved exact backend is allowed to recover the full rank;
    // arithmetic exhaustion must never produce a modular fallback.
    for (field, modulus) in FIELDS {
        let (_, _, flat) = oracle_flatten(&[3, 3], &entries, &[false, true]);
        let result = dense.bipartition_rank_profile(field, l);
        if field == Field::Rational {
            match result {
                Ok(profile) => assert_eq!(profile.cuts()[0].rank, 3),
                Err(err) => assert_eq!(err, RankProfileError::Explicit(Error::ArithmeticOverflow)),
            }
        } else {
            let reduced: Vec<_> = flat
                .iter()
                .map(|v| v.rem_euclid(modulus.unwrap()))
                .collect();
            assert_eq!(
                result.unwrap().cuts()[0].rank,
                oracle_rank(&reduced, 3, 3, modulus)
            );
        }
    }
}
