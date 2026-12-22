//! Release-level public API oracles. The reference algorithms are independent
//! of the tensor storage, rank, permutation, and materialization kernels.
use std::num::{NonZeroU32, NonZeroU128};
use tensor_geometry::Point;
use tensor_geometry::explicit::{
    BridgeError, BridgeLimits, DenseTensor, Error, Field, Limits, Resource, Shape, SparseTensor,
    materialize,
};
use tensor_geometry::expression::{Arena, BlockTerm, CircuitError, Op};

#[path = "explicit_independent/transformations.rs"]
mod transformations;

/// Determinant by subset DP. Expand by assigning columns to successive rows;
/// appending column j introduces one inversion per prior column above j.
fn determinant(a: &[i64], cols: usize, left: usize, right: usize) -> i128 {
    let rr: Vec<_> = (0..left.ilog2() as usize + 1)
        .filter(|&i| left & (1 << i) != 0)
        .collect();
    let cc: Vec<_> = (0..right.ilog2() as usize + 1)
        .filter(|&i| right & (1 << i) != 0)
        .collect();
    let mut dp = vec![0_i128; 1 << cc.len()];
    dp[0] = 1;
    for mask in 0..dp.len() - 1 {
        let i = rr[mask.count_ones() as usize];
        for (j, &c) in cc.iter().enumerate() {
            if mask & (1 << j) == 0 {
                let v = i128::from(a[i * cols + c]) * dp[mask];
                let odd = ((mask >> (j + 1)).count_ones() & 1) != 0;
                dp[mask | (1 << j)] += if odd { -v } else { v };
            }
        }
    }
    dp[dp.len() - 1]
}

fn determinantal_rank(a: &[i64], rows: usize, cols: usize, modulus: Option<i128>) -> usize {
    for k in (1..=rows.min(cols)).rev() {
        for left in (1_usize..1 << rows).filter(|m| m.count_ones() as usize == k) {
            for right in (1_usize..1 << cols).filter(|m| m.count_ones() as usize == k) {
                let det = determinant(a, cols, left, right);
                if modulus.map_or(det, |p| det.rem_euclid(p)) != 0 {
                    return k;
                }
            }
        }
    }
    0
}

fn next_random(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state >> 29
}

fn verify_all_fields(rows: usize, cols: usize, entries: &[i64]) {
    let limits = Limits::default();
    let coo: Vec<_> = entries
        .iter()
        .enumerate()
        .rev()
        .filter(|&(_, v)| *v != 0)
        .map(|(i, v)| ([i / cols, i % cols], *v))
        .collect();
    let d = DenseTensor::new(&[rows, cols], entries, limits)
        .unwrap()
        .flatten(&[true, false], limits)
        .unwrap();
    let s = SparseTensor::new(&[rows, cols], &coo, limits)
        .unwrap()
        .flatten(&[true, false], limits)
        .unwrap();
    for (field, modulus) in [
        (Field::Rational, None),
        (Field::F2, Some(2)),
        (Field::F3, Some(3)),
    ] {
        let expected = determinantal_rank(entries, rows, cols, modulus);
        assert_eq!(
            d.rank(field, limits),
            Ok(expected),
            "{rows}x{cols} {entries:?} {field:?}"
        );
        assert_eq!(
            s.rank(field, limits),
            Ok(expected),
            "{rows}x{cols} {entries:?} {field:?}"
        );
    }
}

#[test]
fn exhaustive_binary_and_rectangular_ranks_match_minor_dp() {
    for bits in 0_u16..512 {
        let a = std::array::from_fn::<_, 9, _>(|i| i64::from((bits >> i) & 1));
        verify_all_fields(3, 3, &a);
    }
    let mut seed = 0x7261_6e6b_2d30_3401;
    for rows in 2..=4 {
        for cols in 2..=5 {
            for case in 0..32 {
                let mut a: Vec<_> = (0..rows * cols)
                    .map(|i| {
                        let x = next_random(&mut seed);
                        if case % 5 == 0 && i % 3 != 0 {
                            0
                        } else {
                            (x % 11) as i64 - 5
                        }
                    })
                    .collect();
                if case % 4 == 0 {
                    for j in 0..cols {
                        a[(rows - 1) * cols + j] = -2 * a[j];
                    }
                }
                verify_all_fields(rows, cols, &a);
            }
        }
    }
}

/// Column-span reference, not a row-elimination or packed implementation.
/// Normalize only after eliminating the coordinates of prior basis vectors.
fn finite_column_rank(a: &[i64], rows: usize, cols: usize, p: i64) -> usize {
    let mut basis: Vec<Option<Vec<i64>>> = vec![None; rows];
    let mut rank = 0;
    for j in 0..cols {
        let mut v: Vec<_> = (0..rows).map(|i| a[i * cols + j].rem_euclid(p)).collect();
        for i in 0..rows {
            let w = v[i];
            if w == 0 {
                continue;
            }
            if let Some(b) = &basis[i] {
                for k in i..rows {
                    v[k] = (v[k] - w * b[k]).rem_euclid(p);
                }
            } else {
                let inverse = (1..p).find(|u| (w * u) % p == 1).unwrap();
                for a in &mut v[i..] {
                    *a = (*a * inverse) % p;
                }
                basis[i] = Some(v);
                rank += 1;
                break;
            }
        }
    }
    rank
}

#[test]
fn finite_rank_crosses_machine_word_boundaries_and_negative_residues() {
    let limits = Limits::default();
    let mut seed = 0xcb46_2e70_087f_8a53;
    for (rows, cols) in [(37, 63), (65, 64), (66, 65), (68, 127), (132, 129)] {
        let mut a = vec![0; rows * cols];
        for i in 0..rows - 2 {
            for j in 0..cols {
                let v = next_random(&mut seed);
                a[i * cols + j] = if v.checked_rem(5) == Some(0) {
                    (v % 17) as i64 - 8
                } else {
                    0
                };
            }
        }
        // Keep two dependent integer rows, which are also dependent after any reduction.
        for j in 0..cols {
            a[(rows - 2) * cols + j] = a[j] - 3 * a[cols + j];
            a[(rows - 1) * cols + j] = -a[2 * cols + j];
        }
        let m = DenseTensor::new(&[rows, cols], &a, limits).unwrap();
        let dense = m.flatten(&[true, false], limits).unwrap();
        let sparse = m
            .to_sparse(limits)
            .unwrap()
            .flatten(&[true, false], limits)
            .unwrap();
        for (field, p) in [(Field::F2, 2), (Field::F3, 3)] {
            let expected = finite_column_rank(&a, rows, cols, p);
            assert_eq!(
                dense.rank(field, limits),
                Ok(expected),
                "{rows}x{cols} {field:?}"
            );
            assert_eq!(
                sparse.rank(field, limits),
                Ok(expected),
                "{rows}x{cols} {field:?}"
            );
        }
    }
}

#[test]
fn advertised_field_changes_and_large_integer_error_never_become_guesses() {
    let l = Limits::default();
    let a = [1, 1, 0, 1, 0, 1, 0, 1, 1];
    let b = std::array::from_fn::<_, 16, _>(|i| i64::from(i / 4 != i % 4));
    for (side, values, want) in [(3, a.as_slice(), [3, 2, 3]), (4, b.as_slice(), [4, 4, 3])] {
        let m = DenseTensor::new(&[side, side], values, l)
            .unwrap()
            .flatten(&[true, false], l)
            .unwrap();
        for (field, expected) in [
            (Field::Rational, want[0]),
            (Field::F2, want[1]),
            (Field::F3, want[2]),
        ] {
            assert_eq!(m.rank(field, l), Ok(expected));
        }
    }
    let n = i64::MAX;
    let a = [n, n - 1, n - 2, n - 1, -n, n, n - 2, n - 3, -n];
    let m = DenseTensor::new(&[3, 3], &a, l)
        .unwrap()
        .flatten(&[true, false], l)
        .unwrap();
    // An improved exact backend is allowed to finish; never accept an
    // unverified modular or rounded rank in place of the documented overflow.
    match m.rank(Field::Rational, l) {
        Ok(rank) => assert_eq!(rank, 3),
        Err(error) => assert_eq!(error, Error::ArithmeticOverflow),
    }
    for (field, p) in [(Field::F2, 2), (Field::F3, 3)] {
        assert_eq!(m.rank(field, l), Ok(finite_column_rank(&a, 3, 3, p)));
    }
}

#[test]
fn axis_permutations_and_every_flatten_cut_follow_coordinate_order() {
    let l = Limits::default();
    let dims = [2, 3, 2, 4];
    let p = [3, 1, 0, 2];
    let expected_shape = [4, 3, 2, 2];
    let values: Vec<_> = (0..48)
        .map(|i| if i % 5 == 0 { 0 } else { i - 21 })
        .collect();
    let dense = DenseTensor::new(&dims, &values, l).unwrap();
    let coo: Vec<_> = values
        .iter()
        .enumerate()
        .rev()
        .filter(|&(_, v)| *v != 0)
        .map(|(i, v)| ([i / 24, (i / 8) % 3, (i / 4) % 2, i % 4], *v))
        .collect();
    let sparse = SparseTensor::new(&dims, &coo, l).unwrap();
    let pd = dense.permute_axes(&p, l).unwrap();
    let ps = sparse.permute_axes(&p, l).unwrap();
    assert_eq!(pd.shape().extents(), &expected_shape);
    assert_eq!(ps.shape().extents(), &expected_shape);
    for a in 0..2 {
        for b in 0..3 {
            for c in 0..2 {
                for d in 0..4 {
                    let v = values[24 * a + 8 * b + 4 * c + d];
                    assert_eq!(pd.get(&[d, b, a, c]), Ok(v));
                    assert_eq!(ps.get(&[d, b, a, c]), Ok(v));
                }
            }
        }
    }
    assert!(pd.permute_axes(&[0, 0, 2, 3], l).is_err());
    assert!(ps.permute_axes(&[0, 1, 2, 4], l).is_err());
    assert!(ps.permute_axes(&[0, 1, 2], l).is_err());
    for x in 0..16 {
        let cut = std::array::from_fn::<_, 4, _>(|i| x & (1 << i) != 0);
        let width = (0..4)
            .filter(|&i| !cut[i])
            .map(|i| dims[i])
            .product::<usize>();
        let height = 48 / width;
        let mut expected = [0; 48];
        for a in 0..2 {
            for b in 0..3 {
                for c in 0..2 {
                    for d in 0..4 {
                        let coordinates = [a, b, c, d];
                        let mut row = 0;
                        let mut col = 0;
                        for i in 0..4 {
                            if cut[i] {
                                row = row * dims[i] + coordinates[i];
                            } else {
                                col = col * dims[i] + coordinates[i];
                            }
                        }
                        expected[row * width + col] = values[24 * a + 8 * b + 4 * c + d];
                    }
                }
            }
        }
        let a = dense.flatten(&cut, l).unwrap();
        let b = sparse.flatten(&cut, l).unwrap();
        assert_eq!(a.dimensions(), (height, width));
        assert_eq!(b.dimensions(), (height, width));
        assert_eq!(a.entries(), &expected);
        let pairs = expected
            .into_iter()
            .enumerate()
            .filter(|&(_, v)| v != 0)
            .collect::<Vec<_>>();
        assert_eq!(b.entries(), pairs.as_slice());
    }
}

fn copies(n: u128) -> NonZeroU128 {
    NonZeroU128::new(n).unwrap()
}
fn card(n: u32) -> NonZeroU32 {
    NonZeroU32::new(n).unwrap()
}

#[test]
fn materialization_matches_independent_tuple_construction_and_every_cut() {
    let mut arena = Arena::new(vec![
        Point::new(0.0, 0.0).unwrap(),
        Point::new(0.0, 3.0).unwrap(),
        Point::new(5.0, 2.0).unwrap(),
    ])
    .unwrap();
    let [a, b, c] = std::array::from_fn(|i| arena.site(i).unwrap());
    let ab = arena.placement(&[b, a]).unwrap();
    let bc = arena.placement(&[c, b]).unwrap();
    let abc = arena.placement(&[c, a, b]).unwrap();
    let left = arena
        .push(
            ab,
            Op::Diagonal {
                cardinality: card(2),
            },
        )
        .unwrap();
    let right = arena
        .push(
            bc,
            Op::Diagonal {
                cardinality: card(3),
            },
        )
        .unwrap();
    let lifted = arena.push(abc, Op::Lift { child: left }).unwrap();
    let product = arena
        .push(
            abc,
            Op::Product {
                children: vec![lifted, right],
            },
        )
        .unwrap();
    let squared = arena
        .push(
            abc,
            Op::Power {
                child: product,
                copies: copies(2),
            },
        )
        .unwrap();
    let unit = arena.push(abc, Op::Unit).unwrap();
    let sum = arena
        .push(
            abc,
            Op::BlockSum {
                terms: vec![
                    BlockTerm {
                        child: squared,
                        copies: copies(1),
                    },
                    BlockTerm {
                        child: product,
                        copies: copies(2),
                    },
                    BlockTerm {
                        child: unit,
                        copies: copies(1),
                    },
                ],
            },
        )
        .unwrap();
    let l = Limits::default();
    let m = materialize(&arena, sum, BridgeLimits::default()).unwrap();
    let mut want = vec![];
    for a0 in 0..2 {
        for b0 in 0..3 {
            for a1 in 0..2 {
                for b1 in 0..3 {
                    want.push([2 * a0 + a1, 6 * (3 * a0 + b0) + (3 * a1 + b1), 3 * b0 + b1]);
                }
            }
        }
    }
    for copy in 0..2 {
        for a in 0..2 {
            for b in 0..3 {
                want.push([
                    4 + 2 * copy + a,
                    36 + 6 * copy + 3 * a + b,
                    9 + 3 * copy + b,
                ]);
            }
        }
    }
    want.push([8, 48, 15]);
    let mut flat: Vec<_> = want
        .iter()
        .map(|&[a, b, c]| ((a * 49 + b) * 16 + c, 1))
        .collect();
    flat.sort_unstable();
    assert_eq!(m.sites, [0, 1, 2]);
    assert_eq!(m.tensor.shape().extents(), &[9, 49, 16]);
    assert_eq!(m.tensor.entries(), flat.as_slice());
    for i in 0_u8..8 {
        let cut = std::array::from_fn::<_, 3, _>(|n| i & (1 << n) != 0);
        let matrix = m.tensor.flatten(&cut, l).unwrap();
        let rank = if i == 0 || i == 7 {
            1
        } else {
            let singleton = if i.count_ones() == 1 { i } else { 7 ^ i };
            [9, 49, 16][singleton.trailing_zeros() as usize]
        };
        for field in [Field::Rational, Field::F2, Field::F3] {
            assert_eq!(matrix.rank(field, l), Ok(rank), "{i:03b} {field:?}");
        }
    }
    assert!(matches!(
        materialize(
            &arena,
            sum,
            BridgeLimits {
                max_nodes: 1,
                ..BridgeLimits::default()
            }
        ),
        Err(BridgeError::Circuit(CircuitError::PlanLimitExceeded { .. }))
    ));
}

#[test]
fn structural_and_resource_errors_do_not_allocate_the_ambient_sparse_volume() {
    let l = Limits::default();
    let scalar = DenseTensor::new(&[], &[-4], l).unwrap();
    let m = scalar.flatten(&[], l).unwrap();
    assert_eq!(m.dimensions(), (1, 1));
    assert_eq!(m.rank(Field::F2, l), Ok(0));
    assert_eq!(m.rank(Field::F3, l), Ok(1));
    assert_eq!(Shape::new(&[usize::MAX, 2], l), Err(Error::ShapeOverflow));
    assert!(DenseTensor::new(&[2, 2], &[0, 0], l).is_err());
    assert!(SparseTensor::new(&[2, 2], &[([0, 1], 1), ([0, 1], -1)], l).is_err());
    assert!(SparseTensor::new(&[2, 2], &[([0, 1], 0)], l).is_err());
    let b = Limits {
        max_entries: 4,
        max_bytes: 4096,
        max_work: 1000,
        ..l
    };
    let s = SparseTensor::new(
        &[20_000, 20_000],
        &[([19_999, 15], 2), ([12, 19_999], 3)],
        b,
    )
    .unwrap();
    assert!(matches!(
        s.to_dense(b),
        Err(Error::LimitExceeded(Resource::Entries))
    ));
    let m = s.flatten(&[true, false], b).unwrap();
    assert_eq!(m.rank(Field::Rational, b), Ok(2));
    assert_eq!(m.rank(Field::F2, b), Ok(1));
    assert_eq!(m.rank(Field::F3, b), Ok(1));
    assert_eq!(
        m.rank(Field::Rational, Limits { max_work: 0, ..b }),
        Err(Error::LimitExceeded(Resource::Work))
    );
    assert_eq!(
        m.rank(Field::Rational, Limits { max_bytes: 0, ..b }),
        Err(Error::LimitExceeded(Resource::Bytes))
    );
}

/// Explicitly opt-in timing; no hardware-dependent threshold in CI.
#[test]
#[ignore = "microbenchmark; run in release with --ignored --nocapture"]
fn benchmark_explicit_rank_and_materialization() {
    fn median_time(label: &str, mut work: impl FnMut()) {
        for _ in 0..3 {
            work();
        }
        let mut nanoseconds = [0; 9];
        for n in &mut nanoseconds {
            let at = std::time::Instant::now();
            work();
            *n = at.elapsed().as_nanos();
        }
        nanoseconds.sort_unstable();
        println!("{label}: median {} ns", nanoseconds[nanoseconds.len() / 2]);
    }

    let l = Limits::default();
    let mut random = 0x2d04_0b16_85e9_1234;
    let n = 192;
    let mut values: Vec<_> = (0..n * n)
        .map(|_| (next_random(&mut random) & 1) as i64)
        .collect();
    let expected = finite_column_rank(&values, n, n, 2);
    let matrix = DenseTensor::new(&[n, n], &values, l)
        .unwrap()
        .flatten(&[true, false], l)
        .unwrap();
    median_time("dense F2 192x192, ~50% nonzero", || {
        assert_eq!(
            std::hint::black_box(&matrix).rank(Field::F2, l),
            Ok(expected)
        );
    });

    for (i, x) in values.iter_mut().enumerate() {
        if i / n != i % n && next_random(&mut random).checked_rem(160) != Some(0) {
            *x = 0;
        }
    }
    let expected = finite_column_rank(&values, n, n, 2);
    let tensor = DenseTensor::new(&[n, n], &values, l).unwrap();
    let dense = tensor.flatten(&[true, false], l).unwrap();
    let sparse = tensor
        .to_sparse(l)
        .unwrap()
        .flatten(&[true, false], l)
        .unwrap();
    println!("sparse comparison stored cells: {}", sparse.entries().len());
    median_time("same sparse instance via dense F2", || {
        assert_eq!(
            std::hint::black_box(&dense).rank(Field::F2, l),
            Ok(expected)
        );
    });
    median_time("same sparse instance via coordinate F2", || {
        assert_eq!(
            std::hint::black_box(&sparse).rank(Field::F2, l),
            Ok(expected)
        );
    });

    let mut arena = Arena::new(vec![
        Point::new(0., 0.).unwrap(),
        Point::new(1., 0.).unwrap(),
    ])
    .unwrap();
    let a = arena.site(0).unwrap();
    let b = arena.site(1).unwrap();
    let p = arena.placement(&[a, b]).unwrap();
    let edge = arena
        .push(
            p,
            Op::Diagonal {
                cardinality: card(16),
            },
        )
        .unwrap();
    let power = arena
        .push(
            p,
            Op::Power {
                child: edge,
                copies: copies(3),
            },
        )
        .unwrap();
    median_time("16-label wire cubed, 4096 sparse output cells", || {
        let v = materialize(std::hint::black_box(&arena), power, BridgeLimits::default()).unwrap();
        assert_eq!(v.tensor.entries().len(), 4096);
    });
}
