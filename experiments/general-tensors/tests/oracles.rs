use adelica::expression::{
    Arena, BlockTerm, InvariantLimits, Op, expression_cut_rank, expression_invariants,
};
use adelica::{Point, TensorProduct};
use adelica_general_tensors_experiment::{
    BridgeError, BridgeLimits, DenseTensor, Error, Field, Limits, Resource, Shape, SparseTensor,
    materialize,
};
use std::num::{NonZeroU32, NonZeroU128};

#[test]
fn canonical_sparse_and_dense_flattening_agree_on_interleaved_axes() {
    let limits = Limits::default();
    let data: Vec<i64> = (0..12).map(|i| i - 3).collect();
    let mut coordinates = Vec::new();
    for a in 0..2 {
        for b in 0..3 {
            for c in 0..2 {
                let v = data[a * 6 + b * 2 + c];
                if v != 0 {
                    coordinates.push(([a, b, c], v));
                }
            }
        }
    }
    coordinates.reverse();
    let s = SparseTensor::new(&[2, 3, 2], &coordinates, limits).unwrap();
    let d = DenseTensor::new(&[2, 3, 2], &data, limits).unwrap();
    assert_eq!(s.to_dense(limits).unwrap(), d);
    assert_eq!(d.to_sparse(limits).unwrap(), s);
    for offset in 0..d.shape().volume() {
        let c = d.shape().coordinates(offset, limits).unwrap();
        assert_eq!(d.shape().offset(&c), Ok(offset));
    }
    assert_eq!(
        d.shape().coordinates(12, limits),
        Err(Error::LinearOffsetOutOfRange {
            offset: 12,
            volume: 12
        })
    );
    assert_eq!(s.get(&[0, 1, 1]), Ok(0));
    assert_eq!(d.get(&[1, 2, 0]), Ok(7));
    let sd = s.flatten(&[true, false, true], limits).unwrap();
    let dd = d.flatten(&[true, false, true], limits).unwrap();
    assert_eq!(dd.dimensions(), (4, 3));
    assert_eq!(sd.dimensions(), (4, 3));
    let expected = [-3, -1, 1, -2, 0, 2, 3, 5, 7, 4, 6, 8];
    assert_eq!(dd.entries(), expected);
    assert_eq!(
        sd.entries(),
        &expected
            .into_iter()
            .enumerate()
            .filter(|x| x.1 != 0)
            .collect::<Vec<_>>(),
    );
    for f in [Field::Rational, Field::F2, Field::F3] {
        assert_eq!(sd.rank(f, limits), dd.rank(f, limits));
    }
}

#[test]
fn scalar_zero_tensor_and_invalid_explicit_inputs() {
    let l = Limits::default();
    let scalar = DenseTensor::new(&[], &[-2], l).unwrap();
    assert_eq!(scalar.get(&[]), Ok(-2));
    let m = scalar.flatten(&[], l).unwrap();
    assert_eq!(m.dimensions(), (1, 1));
    assert_eq!(m.rank(Field::Rational, l), Ok(1));
    assert_eq!(m.rank(Field::F2, l), Ok(0));
    assert_eq!(
        SparseTensor::new(&[3, 4], &[] as &[([usize; 2], i64)], l)
            .unwrap()
            .flatten(&[true, false], l)
            .unwrap()
            .rank(Field::Rational, l),
        Ok(0)
    );
    assert_eq!(Shape::new(&[2, 0], l), Err(Error::ZeroExtent(1)));
    assert_eq!(Shape::new(&[usize::MAX, 2], l), Err(Error::ShapeOverflow));
    assert!(matches!(
        DenseTensor::new(&[2, 2], &[0; 3], l),
        Err(Error::EntryCountMismatch {
            expected: 4,
            actual: 3
        })
    ));
    assert_eq!(
        SparseTensor::new(&[2, 2], &[([0, 1], 2), ([0, 1], -2)], l),
        Err(Error::DuplicateCoordinate(1))
    );
    assert_eq!(
        SparseTensor::new(&[2, 2], &[([0, 1], 0)], l),
        Err(Error::ExplicitZero(1))
    );
    assert_eq!(
        scalar.flatten(&[true], l),
        Err(Error::OrderMismatch {
            expected: 0,
            actual: 1
        })
    );
    assert_eq!(
        SparseTensor::new(&[2], &[([2], 1)], l),
        Err(Error::CoordinateOutOfRange {
            axis: 0,
            value: 2,
            extent: 2
        })
    );
}

#[test]
fn rank_compacts_large_sparse_ambient_formats_and_checks_limits() {
    let l = Limits {
        max_entries: 4,
        max_bytes: 4096,
        max_work: 1000,
        ..Limits::default()
    };
    let s = SparseTensor::new(
        &[20_000, 20_000],
        &[([175, 0], 1), ([19_999, 19_997], 2)],
        l,
    )
    .unwrap();
    assert_eq!(s.to_dense(l), Err(Error::LimitExceeded(Resource::Entries)));
    let m = s.flatten(&[true, false], l).unwrap();
    assert_eq!(m.dimensions(), (20_000, 20_000));
    assert_eq!(m.rank(Field::Rational, l), Ok(2));
    assert_eq!(m.rank(Field::F2, l), Ok(1));
    assert_eq!(
        m.rank(
            Field::Rational,
            Limits {
                max_entries: 3,
                ..l
            }
        ),
        Err(Error::LimitExceeded(Resource::Entries))
    );
    assert_eq!(
        m.rank(Field::Rational, Limits { max_bytes: 1, ..l }),
        Err(Error::LimitExceeded(Resource::Bytes))
    );
    assert_eq!(
        m.rank(Field::Rational, Limits { max_work: 1, ..l }),
        Err(Error::LimitExceeded(Resource::Work))
    );
    assert_eq!(
        s.flatten(&[true, false], Limits { max_order: 1, ..l }),
        Err(Error::LimitExceeded(Resource::Order))
    );
}

// Independent Leibniz determinant: different from row elimination. The
// order is at most three and all generated entries have abs <= 3.
fn determinant(a: &[i64], cols: usize, r: &[usize], c: &[usize]) -> i64 {
    match (r, c) {
        ([], []) => 1,
        ([i, r @ ..], _) => c
            .iter()
            .enumerate()
            .map(|(at, &j)| {
                let removed: Vec<_> = c.iter().copied().filter(|&x| x != j).collect();
                let sign = if at % 2 == 0 { 1 } else { -1 };
                sign * a[i * cols + j] * determinant(a, cols, r, &removed)
            })
            .sum(),
        _ => unreachable!(),
    }
}

fn rank_by_minors(a: &[i64], rows: usize, cols: usize, p: Option<i64>) -> usize {
    let indices = |f: usize, n: usize| (0..n).filter(|i| ((f >> i) & 1) != 0).collect::<Vec<_>>();
    let mut out = 0;
    for r in 1..1 << rows {
        let ir = indices(r, rows);
        for c in 1..1 << cols {
            let ic = indices(c, cols);
            if ir.len() != ic.len() || ir.len() <= out {
                continue;
            }
            let d = determinant(a, cols, &ir, &ic);
            if p.map_or(d != 0, |p| d.rem_euclid(p) != 0) {
                out = ir.len();
            }
        }
    }
    out
}

#[test]
fn exact_rank_matches_independent_minors_on_600_matrices_in_three_fields() {
    let l = Limits::default();
    let mut rng = 0xd11c_6971_3dba_c854_u64;
    let mut samples = 0;
    for rows in 1..=3 {
        for cols in 1..=4 {
            for case in 0..50 {
                let a = (0..rows * cols)
                    .map(|i| {
                        rng ^= rng << 13;
                        rng ^= rng >> 7;
                        rng ^= rng << 17;
                        if case % 5 == 0 && i % 2 == 0 {
                            0
                        } else {
                            (rng % 7) as i64 - 3
                        }
                    })
                    .collect::<Vec<_>>();
                let c = a
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| **v != 0)
                    .map(|(i, v)| ([i / cols, i % cols], *v))
                    .collect::<Vec<_>>();
                let d = DenseTensor::new(&[rows, cols], &a, l)
                    .unwrap()
                    .flatten(&[true, false], l)
                    .unwrap();
                let s = SparseTensor::new(&[rows, cols], &c, l)
                    .unwrap()
                    .flatten(&[true, false], l)
                    .unwrap();
                for (field, p) in [
                    (Field::Rational, None),
                    (Field::F2, Some(2)),
                    (Field::F3, Some(3)),
                ] {
                    let expected = Ok(rank_by_minors(&a, rows, cols, p));
                    assert_eq!(d.rank(field, l), expected, "{rows}x{cols} {a:?} {field:?}");
                    assert_eq!(s.rank(field, l), expected, "{rows}x{cols} {a:?} {field:?}");
                }
                samples += 1;
            }
        }
    }
    assert_eq!(samples, 600);
}

#[test]
fn a_finite_field_can_disagree_with_rationals_and_overflow_is_not_a_rank() {
    let l = Limits::default();
    let d = DenseTensor::new(&[2, 2], &[1, 1, 1, -1], l)
        .unwrap()
        .flatten(&[true, false], l)
        .unwrap();
    assert_eq!(d.rank(Field::Rational, l), Ok(2));
    assert_eq!(d.rank(Field::F2, l), Ok(1));
    assert_eq!(d.rank(Field::F3, l), Ok(2));
    let m = i64::MAX;
    let d = DenseTensor::new(
        &[3, 3],
        &[m, m - 1, m - 2, m - 1, -m, m, m - 2, m - 3, -m],
        l,
    )
    .unwrap()
    .flatten(&[true, false], l)
    .unwrap();
    assert_eq!(d.rank(Field::Rational, l), Err(Error::ArithmeticOverflow));
    assert!(d.rank(Field::F3, l).is_ok());
}

#[test]
fn structured_bridge_uses_local_tensor_factors_and_shared_full_blocks() {
    let points = [(0., 0.), (3., 0.), (0., 4.)].map(|(x, y)| Point::new(x, y).unwrap());
    let mut arena = Arena::new(points.to_vec()).unwrap();
    let [a, b, c] = [0, 1, 2].map(|i| arena.site(i).unwrap());
    let ab = arena.placement(&[b, a]).unwrap();
    let bc = arena.placement(&[c, b]).unwrap();
    let all = arena.placement(&[c, b, a]).unwrap();
    let two = arena
        .push(
            ab,
            Op::Diagonal {
                cardinality: NonZeroU32::new(2).unwrap(),
            },
        )
        .unwrap();
    let three = arena
        .push(
            bc,
            Op::Diagonal {
                cardinality: NonZeroU32::new(3).unwrap(),
            },
        )
        .unwrap();
    let lift_two = arena.push(all, Op::Lift { child: two }).unwrap();
    let lift_three = arena.push(all, Op::Lift { child: three }).unwrap();
    let product = arena
        .push(
            all,
            Op::Product {
                children: vec![two, three],
            },
        )
        .unwrap();
    let power = arena
        .push(
            all,
            Op::Power {
                child: product,
                copies: NonZeroU128::new(2).unwrap(),
            },
        )
        .unwrap();
    let block = arena
        .push(
            all,
            Op::BlockSum {
                terms: vec![
                    BlockTerm {
                        child: lift_two,
                        copies: NonZeroU128::new(2).unwrap(),
                    },
                    BlockTerm {
                        child: lift_three,
                        copies: NonZeroU128::new(1).unwrap(),
                    },
                ],
            },
        )
        .unwrap();
    let nested = arena
        .push(
            all,
            Op::Product {
                children: vec![block, power],
            },
        )
        .unwrap();
    let l = Limits::default();

    let p = materialize(&arena, product, BridgeLimits::default())
        .unwrap()
        .tensor;
    assert_eq!(p.shape().extents(), &[2, 6, 3]);
    let product_entries: Vec<_> = (0..2)
        .flat_map(|x| (0..3).map(move |y| ([x, 3 * x + y, y], 1)))
        .collect();
    assert_eq!(
        p,
        SparseTensor::new(&[2, 6, 3], &product_entries, l).unwrap()
    );

    let d = materialize(&arena, block, BridgeLimits::default()).unwrap();
    assert_eq!(d.sites, vec![0, 1, 2]);
    let expected = [
        ([0, 0, 0], 1),
        ([1, 1, 0], 1),
        ([2, 2, 1], 1),
        ([3, 3, 1], 1),
        ([4, 4, 2], 1),
        ([4, 5, 3], 1),
        ([4, 6, 4], 1),
    ];
    assert_eq!(
        d.tensor,
        SparseTensor::new(&[5, 7, 5], &expected, l).unwrap()
    );

    for root in [lift_two, lift_three, product, power, block, nested] {
        let x = materialize(&arena, root, BridgeLimits::default())
            .unwrap()
            .tensor;
        let scalar = expression_invariants(&arena, root, InvariantLimits::default()).unwrap();
        assert_eq!(
            scalar.nonzero_entry_count().checked_value(),
            Some(x.entries().len() as u128)
        );
        for (extent, n) in x.shape().extents().iter().zip(scalar.local_dimensions()) {
            assert_eq!(Some(*extent as u128), n.checked_value());
        }
        for mask in 0..8 {
            let cut = [0, 1, 2].map(|i| (mask >> i) & 1 == 1);
            let matrix = x.flatten(&cut, l).unwrap();
            let expected = expression_cut_rank(&arena, root, &cut, InvariantLimits::default())
                .unwrap()
                .checked_value();
            for field in [Field::Rational, Field::F2, Field::F3] {
                assert_eq!(Some(matrix.rank(field, l).unwrap() as u128), expected);
            }
        }
    }

    let mut model = TensorProduct::new(points);
    model.add_index(&[0, 1], 2).unwrap();
    model.add_index(&[1, 2], 3).unwrap();
    let (a2, r2) = Arena::from_tensor_product(&model).unwrap();
    let converted = materialize(&a2, r2, BridgeLimits::default())
        .unwrap()
        .tensor;
    assert_eq!(converted, p);
}

#[test]
fn bridge_refuses_expansion_and_invalid_arena_but_unit_powers_are_logarithmic() {
    let mut arena = Arena::new(vec![
        Point::new(0., 0.).unwrap(),
        Point::new(1., 0.).unwrap(),
    ])
    .unwrap();
    let s = [0, 1].map(|i| arena.site(i).unwrap());
    let p = arena.placement(&s).unwrap();
    let count = NonZeroU128::new(u128::MAX).unwrap();
    let one = arena.push(p, Op::Unit).unwrap();
    let bit = arena
        .push(
            p,
            Op::Diagonal {
                cardinality: NonZeroU32::new(2).unwrap(),
            },
        )
        .unwrap();
    let huge = arena
        .push(
            p,
            Op::Power {
                child: bit,
                copies: count,
            },
        )
        .unwrap();
    let huge_sum = arena
        .push(
            p,
            Op::BlockSum {
                terms: vec![BlockTerm {
                    child: one,
                    copies: count,
                }],
            },
        )
        .unwrap();
    let huge_unit = arena
        .push(
            p,
            Op::Power {
                child: one,
                copies: count,
            },
        )
        .unwrap();
    assert!(matches!(
        materialize(&arena, huge, BridgeLimits::default()),
        Err(BridgeError::Explicit(
            Error::LimitExceeded(Resource::Entries) | Error::ShapeOverflow
        ))
    ));
    assert!(matches!(
        materialize(&arena, huge_sum, BridgeLimits::default()),
        Err(BridgeError::Explicit(Error::ShapeOverflow))
    ));
    assert_eq!(
        materialize(&arena, huge_unit, BridgeLimits::default())
            .unwrap()
            .tensor
            .entries(),
        &[(0, 1)]
    );
    assert!(matches!(
        materialize(
            &arena,
            huge_unit,
            BridgeLimits {
                max_nodes: 1,
                ..BridgeLimits::default()
            }
        ),
        Err(BridgeError::Circuit(_))
    ));
    assert!(matches!(
        materialize(
            &arena,
            huge_unit,
            BridgeLimits {
                materialization: Limits {
                    max_bytes: 16,
                    ..Limits::default()
                },
                ..BridgeLimits::default()
            }
        ),
        Err(BridgeError::Explicit(Error::LimitExceeded(Resource::Bytes)))
    ));
    let other = Arena::new(vec![Point::new(0., 0.).unwrap()]).unwrap();
    assert!(matches!(
        materialize(&other, bit, BridgeLimits::default()),
        Err(BridgeError::Circuit(_))
    ));
}

#[test]
fn a_general_zero_one_tensor_need_not_have_field_independent_rank() {
    let l = Limits::default();
    let x = DenseTensor::new(&[3, 3], &[1, 1, 0, 1, 0, 1, 0, 1, 1], l).unwrap();
    let a = x.flatten(&[true, false], l).unwrap();
    assert_eq!(determinant(a.entries(), 3, &[0, 1, 2], &[0, 1, 2]), -2);
    assert_eq!(a.rank(Field::Rational, l), Ok(3));
    assert_eq!(a.rank(Field::F2, l), Ok(2));
    assert_eq!(a.rank(Field::F3, l), Ok(3));
}
