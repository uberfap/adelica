use tensor_geometry::explicit::{
    CubicPivotCandidate, CubicPivotError, Error, Field, Limits, Resource, SparseMatrix,
    SparseTensor, choose_cubic_pivot, cubic_pivot,
};

fn sparse<const R: usize, const C: usize>(a: [[i64; C]; R]) -> SparseMatrix {
    let limits = Limits::default();
    let mut entries = Vec::new();
    for (r, row) in a.into_iter().enumerate() {
        for (c, x) in row.into_iter().enumerate() {
            if x != 0 {
                entries.push(([r, c], x));
            }
        }
    }
    SparseTensor::new(&[R, C], &entries, limits)
        .unwrap()
        .flatten(&[true, false], limits)
        .unwrap()
}

fn determinant(a: &[Vec<i64>]) -> i64 {
    if a.is_empty() {
        return 1;
    }
    a[0].iter()
        .enumerate()
        .map(|(c, &x)| {
            let minor: Vec<Vec<i64>> = a[1..]
                .iter()
                .map(|row| row[..c].iter().chain(&row[c + 1..]).copied().collect())
                .collect();
            let term = x * determinant(&minor);
            if c % 2 == 0 { term } else { -term }
        })
        .sum()
}

fn minor_rank(matrix: &SparseMatrix, field: Field) -> usize {
    let (rows, cols) = matrix.dimensions();
    let mut a = vec![vec![0; cols]; rows];
    for &(i, x) in matrix.entries() {
        a[i / cols][i % cols] = x;
    }
    for k in (1..=rows.min(cols)).rev() {
        for rr in (1usize..(1 << rows)).filter(|r| r.count_ones() as usize == k) {
            for cc in (1usize..(1 << cols)).filter(|c| c.count_ones() as usize == k) {
                let sub = a
                    .iter()
                    .enumerate()
                    .filter(|(r, _)| rr & (1 << r) != 0)
                    .map(|(_, row)| {
                        row.iter()
                            .enumerate()
                            .filter(|(c, _)| cc & (1 << c) != 0)
                            .map(|(_, &x)| x)
                            .collect::<Vec<_>>()
                    })
                    .collect::<Vec<_>>();
                let d = determinant(&sub);
                if match field {
                    Field::Rational => d != 0,
                    Field::F2 => d % 2 != 0,
                    Field::F3 => d % 3 != 0,
                } {
                    return k;
                }
            }
        }
    }
    0
}

#[test]
fn cube_pivot_matches_minors_and_preserves_input() {
    let cube = sparse([[0, 1, 1, 1], [1, 0, 1, 1], [1, 1, 0, 1], [1, 1, 1, 0]]);
    let original = cube.entries().to_vec();
    for field in [Field::Rational, Field::F2, Field::F3] {
        let p = cubic_pivot(&cube, [0, 1], field, Limits::default()).unwrap();
        assert_eq!((p.overlaps, p.cancellations), (2, 2));
        assert_eq!(p.residual.dimensions(), (4, 4));
        assert_eq!(p.residual.entries().len(), 7);
        assert!(
            p.residual
                .entries()
                .iter()
                .all(|&(i, _)| i / 4 != 0 && i % 4 != 1)
        );
        assert_eq!(1 + minor_rank(&p.residual, field), minor_rank(&cube, field));
    }
    assert_eq!(cube.entries(), original.as_slice());
}

#[test]
fn heawood_has_no_safe_cubic_pivot() {
    let a: [[i64; 7]; 7] = std::array::from_fn(|r| {
        std::array::from_fn(|c| i64::from([0, 1, 3].contains(&((c + 7 - r) % 7))))
    });
    let heawood = sparse(a);
    for &(i, _) in heawood.entries() {
        assert_eq!(
            cubic_pivot(&heawood, [i / 7, i % 7], Field::Rational, Limits::default()).unwrap_err(),
            CubicPivotError::NoOverlap
        );
    }
}

#[test]
fn field_zero_and_budget_failures_are_distinct() {
    let a = sparse([[1, 2, 1], [1, 1, 0], [1, 0, 1]]);
    assert_eq!(
        cubic_pivot(&a, [0, 0], Field::F2, Limits::default()).unwrap_err(),
        CubicPivotError::NotCubic {
            row_degree: 2,
            column_degree: 3,
        }
    );
    let limits = Limits {
        max_work: 0,
        ..Limits::default()
    };
    assert_eq!(
        cubic_pivot(&a, [0, 0], Field::Rational, limits).unwrap_err(),
        CubicPivotError::Explicit(Error::LimitExceeded(Resource::Work))
    );
    let overflow = sparse([[i64::MAX, 1, 1], [i64::MAX, 3, 0], [1, 0, 0]]);
    assert_eq!(
        cubic_pivot(&overflow, [0, 0], Field::Rational, Limits::default()).unwrap_err(),
        CubicPivotError::Explicit(Error::ArithmeticOverflow)
    );
}

#[test]
fn exhaustive_signed_target_blocks_match_independent_minors() {
    for values in 0..3_usize.pow(9) {
        let mut code = values;
        let a = std::array::from_fn::<_, 3, _>(|_| {
            std::array::from_fn::<_, 3, _>(|_| {
                let x = (code % 3) as i64 - 1;
                code /= 3;
                x
            })
        });
        if (0..3).any(|i| a[0][i] == 0 || a[i][0] == 0) {
            continue;
        }
        let matrix = sparse(a);
        for field in [Field::Rational, Field::F2, Field::F3] {
            match cubic_pivot(&matrix, [0, 0], field, Limits::default()) {
                Ok(p) => {
                    assert!(p.overlaps >= 1);
                    assert_eq!(
                        1 + minor_rank(&p.residual, field),
                        minor_rank(&matrix, field)
                    );
                }
                Err(CubicPivotError::NoOverlap) => {
                    assert!((1..3).all(|r| (1..3).all(|c| a[r][c] == 0)));
                }
                Err(error) => panic!("unexpected admission error: {error}"),
            }
        }
    }
}

#[test]
fn same_support_sign_flip_controls_the_leaf_cascade() {
    use tensor_geometry::sparse_rank::{LimitsForAnalysis, Strategy, rank};

    const LAYERS: usize = 8;
    const DIM: usize = 2 * LAYERS + 9;
    let x = |t, j| 6 + 2 * t + j;
    let mut positive = [[0_i64; DIM]; DIM];
    positive[0][..3].fill(1);
    for j in 0..2 {
        positive[1 + j][..3].fill(1);
        positive[1 + j][x(0, j)] = 1;
    }
    positive[3][1] = 1;
    positive[4][2] = 1;
    for row in &mut positive[3..6] {
        row[3..6].fill(1);
    }
    for t in 1..=LAYERS {
        for j in 0..2 {
            let row = &mut positive[6 + 2 * (t - 1) + j];
            row[x(t - 1, 0)] = 1;
            row[x(t - 1, 1)] = 1;
            row[x(t, j)] = 1;
        }
    }
    for row in &mut positive[DIM - 3..] {
        row[DIM - 3..].fill(1);
    }
    let mut negative = positive;
    negative[0][0] = -1;
    let choices = [
        (sparse(positive), 4, 2 * LAYERS + 6),
        (sparse(negative), 0, 0),
    ];
    let options = LimitsForAnalysis::default();
    let strategy = Strategy::PeelCyclesAndComponents;
    for field in [Field::Rational, Field::F3] {
        for (input, cancellations, leaves) in &choices {
            let baseline = rank(input, field, strategy, options).unwrap();
            assert_eq!(baseline.rank, 2 * LAYERS + 7);
            assert_eq!(baseline.leaf_pivots, 0);

            let pivot = cubic_pivot(input, [0, 0], field, options.backend).unwrap();
            assert_eq!((pivot.overlaps, pivot.cancellations), (4, *cancellations));
            let after = rank(&pivot.residual, field, strategy, options).unwrap();
            assert_eq!(1 + after.rank, baseline.rank);
            assert_eq!(after.leaf_pivots, *leaves);
            assert_eq!(after.total_block_cells == 0, *leaves > 0);
        }
    }
}

fn oracle_choice(matrix: &SparseMatrix, field: Field) -> Option<CubicPivotCandidate> {
    let (_, columns) = matrix.dimensions();
    let live_before = matrix
        .entries()
        .iter()
        .filter(|&&(_, v)| match field {
            Field::Rational => v != 0,
            Field::F2 => v.rem_euclid(2) != 0,
            Field::F3 => v.rem_euclid(3) != 0,
        })
        .count();
    let mut best: Option<CubicPivotCandidate> = None;
    for &(i, _) in matrix.entries() {
        let position = [i / columns, i % columns];
        match cubic_pivot(matrix, position, field, Limits::default()) {
            Ok(pivot) => {
                let live_entries_removed = live_before - pivot.residual.entries().len();
                if best.is_none_or(|old| old.live_entries_removed < live_entries_removed) {
                    best = Some(CubicPivotCandidate {
                        position,
                        overlaps: pivot.overlaps,
                        cancellations: pivot.cancellations,
                        live_entries_removed,
                    });
                }
            }
            Err(
                CubicPivotError::NotCubic { .. }
                | CubicPivotError::NoOverlap
                | CubicPivotError::MissingPivot
                | CubicPivotError::Explicit(Error::ArithmeticOverflow),
            ) => {}
            Err(error) => panic!("unexpected pivot error: {error}"),
        }
    }
    best
}

#[test]
fn choice_matches_all_materialized_candidates_and_independent_minors() {
    let mut state = 0x26e2_b8c3_u32;
    for _ in 0..512 {
        let a: [[i64; 4]; 4] = std::array::from_fn(|_| {
            std::array::from_fn(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                i64::from((state >> 16) % 7) - 3
            })
        });
        let matrix = sparse(a);
        for field in [Field::Rational, Field::F2, Field::F3] {
            let got = choose_cubic_pivot(&matrix, field, Limits::default()).unwrap();
            assert_eq!(got, oracle_choice(&matrix, field));
            if let Some(choice) = got {
                let pivot =
                    cubic_pivot(&matrix, choice.position, field, Limits::default()).unwrap();
                assert_eq!(
                    1 + minor_rank(&pivot.residual, field),
                    minor_rank(&matrix, field)
                );
            }
        }
    }
}

#[test]
fn choice_is_row_major_and_limits_are_not_partial_success() {
    let tied = sparse([[1; 3]; 3]);
    assert_eq!(
        choose_cubic_pivot(&tied, Field::Rational, Limits::default()).unwrap(),
        Some(CubicPivotCandidate {
            position: [0, 0],
            overlaps: 4,
            cancellations: 4,
            live_entries_removed: 9,
        })
    );
    let budget = Limits {
        max_work: 150,
        ..Limits::default()
    };
    assert_eq!(
        choose_cubic_pivot(&tied, Field::Rational, budget),
        Err(Error::LimitExceeded(Resource::Work))
    );
    let budget = Limits {
        max_bytes: 0,
        ..Limits::default()
    };
    assert_eq!(
        choose_cubic_pivot(&tied, Field::Rational, budget),
        Err(Error::LimitExceeded(Resource::Bytes))
    );

    let heawood: [[i64; 7]; 7] = std::array::from_fn(|r| {
        std::array::from_fn(|c| i64::from([0, 1, 3].contains(&((c + 7 - r) % 7))))
    });
    let heawood = sparse(heawood);
    assert_eq!(
        choose_cubic_pivot(&heawood, Field::Rational, Limits::default()).unwrap(),
        None
    );
    assert_eq!(
        choose_cubic_pivot(&tied, Field::F2, Limits::default()).unwrap(),
        oracle_choice(&tied, Field::F2)
    );
}

#[test]
fn choice_checks_unmodified_scaled_entries_without_rejecting_replaced_extrema() {
    let replaced = sparse([[2, 1, 1], [i64::MAX, i64::MAX, 0], [1, 0, 1]]);
    let untouched = sparse([[2, 1, 1, 0], [1, 1, 0, i64::MAX], [1, 0, 1, 0]]);
    let schur_overflow = sparse([[i64::MAX, 1, 1], [i64::MAX, 3, 0], [1, 0, 0]]);
    let default = Limits::default();
    let good = choose_cubic_pivot(&replaced, Field::Rational, default)
        .unwrap()
        .unwrap();
    assert_eq!(good.position, [0, 0]);
    assert_eq!(good, oracle_choice(&replaced, Field::Rational).unwrap());
    assert_eq!(
        cubic_pivot(&untouched, [0, 0], Field::Rational, default).unwrap_err(),
        CubicPivotError::Explicit(Error::ArithmeticOverflow)
    );
    for matrix in [&untouched, &schur_overflow] {
        assert_eq!(
            choose_cubic_pivot(matrix, Field::Rational, default).unwrap(),
            oracle_choice(matrix, Field::Rational)
        );
    }
    assert_eq!(
        choose_cubic_pivot(&schur_overflow, Field::Rational, default).unwrap(),
        None
    );
}

#[test]
fn choice_uses_no_ambient_dense_storage() {
    let limits = Limits {
        max_entries: 16,
        max_bytes: 4096,
        ..Limits::default()
    };
    let entries: Vec<_> = (999_997..1_000_000)
        .flat_map(|r| (250..253).map(move |c| ([r, c], 1)))
        .collect();
    let matrix = SparseTensor::new(&[1_000_000, 256], &entries, limits)
        .unwrap()
        .flatten(&[true, false], limits)
        .unwrap();
    assert_eq!(
        choose_cubic_pivot(&matrix, Field::Rational, limits)
            .unwrap()
            .unwrap()
            .position,
        [999_997, 250]
    );
}
