use tensor_geometry::explicit::{
    Error as ExplicitError, Field, Limits, Resource, SparseMatrix, SparseTensor,
};
use tensor_geometry::sparse_rank::{
    AutomaticError, AutomaticLimits, Error, LimitsForAnalysis, ReductionStop, Strategy, rank,
    rank_automatically, reduce_automatically,
};

const FIELDS: [Field; 3] = [Field::Rational, Field::F2, Field::F3];

fn sparse(rows: usize, columns: usize, values: &[i64]) -> SparseMatrix {
    assert_eq!(values.len(), rows * columns);
    let entries: Vec<_> = values
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, v)| v != 0)
        .map(|(i, v)| ([i / columns, i % columns], v))
        .collect();
    SparseTensor::new(&[rows, columns], &entries, Limits::default())
        .unwrap()
        .flatten(&[true, false], Limits::default())
        .unwrap()
}

fn determinant(a: &[i128], n: usize) -> i128 {
    if n == 0 {
        return 1;
    }
    a[..n].iter().enumerate().fold(0, |sum, (j, &x)| {
        if x == 0 {
            return sum;
        }
        let minor: Vec<_> = a[n..]
            .chunks_exact(n)
            .flat_map(|r| r[..j].iter().chain(&r[j + 1..]))
            .copied()
            .collect();
        let term = x * determinant(&minor, n - 1);
        if j & 1 == 0 { sum + term } else { sum - term }
    })
}

// Independent tiny-matrix oracle: search minors rather than perform elimination.
fn minor_rank(matrix: &SparseMatrix, field: Field) -> usize {
    let (rows, cols) = matrix.dimensions();
    let mut dense = vec![0_i128; rows * cols];
    for &(offset, value) in matrix.entries() {
        dense[offset] = i128::from(value);
    }
    for k in (1..=rows.min(cols)).rev() {
        for rr in (1_usize..1 << rows).filter(|r| r.count_ones() as usize == k) {
            for cc in (1_usize..1 << cols).filter(|c| c.count_ones() as usize == k) {
                let minor: Vec<_> = (0..rows)
                    .filter(|i| rr & (1 << i) != 0)
                    .flat_map(|i| {
                        (0..cols)
                            .filter(move |j| cc & (1 << j) != 0)
                            .map(move |j| i * cols + j)
                    })
                    .map(|index| dense[index])
                    .collect();
                let d = determinant(&minor, k);
                if match field {
                    Field::Rational => d != 0,
                    Field::F2 => d.rem_euclid(2) != 0,
                    Field::F3 => d.rem_euclid(3) != 0,
                } {
                    return k;
                }
            }
        }
    }
    0
}

fn cube_with_leaf() -> SparseMatrix {
    // All four cube rows originally have degree four; there is no
    // cubic candidate before the last row peels the shared hub column.
    sparse(
        5,
        5,
        &[
            0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 1,
        ],
    )
}

#[test]
fn leaf_can_unlock_cubic_and_exact_fallback() {
    let m = cube_with_leaf();
    let original = m.entries().to_vec();
    let limits = AutomaticLimits {
        max_cubic_pivots: 1,
        ..AutomaticLimits::default()
    };
    for field in FIELDS {
        assert_eq!(
            tensor_geometry::explicit::choose_cubic_pivot(&m, field, limits.cubic).unwrap(),
            None,
        );
        let reduced = reduce_automatically(&m, field, limits).unwrap();
        assert_eq!(reduced.field(), field);
        assert_eq!(reduced.stats().leaf_pivots, 1);
        assert_eq!(reduced.stats().cubic_pivots, 1);
        assert_eq!(reduced.residual().dimensions(), m.dimensions());
        assert_eq!(
            reduced.rank_offset() + minor_rank(reduced.residual(), field),
            minor_rank(&m, field)
        );
        let solved = rank_automatically(&m, field, limits).unwrap();
        assert_eq!(solved.rank, minor_rank(&m, field));
        assert_eq!(solved.rank_offset, reduced.rank_offset());
        assert_eq!(solved.residual.rank, minor_rank(reduced.residual(), field));
    }
    assert_eq!(m.entries(), original.as_slice());
    let q = rank_automatically(&m, Field::Rational, limits).unwrap();
    assert_eq!((q.rank, q.rank_offset, q.residual.rank), (5, 2, 3));
    assert_eq!(q.stop, ReductionStop::CubicLimit);
    assert_eq!(q.residual.total_block_cells, 9);
}

#[test]
fn bounded_completion_can_avoid_the_exact_dense_block() {
    let m = cube_with_leaf();
    let mut limits = AutomaticLimits {
        max_cubic_pivots: 1,
        analysis: LimitsForAnalysis {
            max_block_cells: 0,
            ..LimitsForAnalysis::default()
        },
        ..AutomaticLimits::default()
    };
    assert!(matches!(
        rank_automatically(&m, Field::Rational, limits),
        Err(AutomaticError::Fallback(Error::BlockCells { limit: 0, .. }))
    ));
    limits.max_cubic_pivots = 2;
    let q = rank_automatically(&m, Field::Rational, limits).unwrap();
    assert_eq!(q.stop, ReductionStop::EmptyResidual);
    assert_eq!(q.reduction.cubic_pivots, 2);
    assert_eq!(q.reduction.cycle_components, 1);
    assert_eq!((q.rank, q.rank_offset, q.residual.rank), (5, 5, 0));
    assert_eq!(q.residual.total_block_cells, 0);
}

#[test]
fn cycle_only_and_no_supported_cubic_candidate() {
    let cycle = sparse(3, 3, &[1, 1, 0, 1, 1, 0, 0, 0, 2]);
    for (field, rank_expected, leaves) in [
        (Field::Rational, 2, 1),
        (Field::F2, 1, 0),
        (Field::F3, 2, 1),
    ] {
        let q = rank_automatically(&cycle, field, AutomaticLimits::default()).unwrap();
        assert_eq!(q.rank, rank_expected);
        assert_eq!(q.reduction.cycle_components, 1);
        assert_eq!(q.reduction.leaf_pivots, leaves);
        assert_eq!(q.reduction.cubic_pivots, 0);
        assert_eq!(q.stop, ReductionStop::EmptyResidual);
    }
    let dense: Vec<_> = (0..7)
        .flat_map(|r| (0..7).map(move |c| i64::from([0, 1, 3].contains(&((c + 7 - r) % 7)))))
        .collect();
    let heawood = sparse(7, 7, &dense);
    let limits = AutomaticLimits::default();
    let reduced = reduce_automatically(&heawood, Field::Rational, limits).unwrap();
    assert_eq!(reduced.stop(), ReductionStop::NoAdmissiblePivot);
    assert_eq!(reduced.rank_offset(), 0);
    assert!(std::ptr::eq(reduced.residual(), &heawood));
    assert_eq!(
        rank_automatically(&heawood, Field::Rational, limits)
            .unwrap()
            .rank,
        minor_rank(&heawood, Field::Rational),
    );
}

#[test]
fn budget_errors_remain_typed_and_cumulative() {
    let m = cube_with_leaf();
    let default = AutomaticLimits::default();
    let zero_work = AutomaticLimits {
        cubic: Limits {
            max_work: 0,
            ..default.cubic
        },
        ..default
    };
    assert!(matches!(
        reduce_automatically(&m, Field::Rational, zero_work),
        Err(AutomaticError::Selection(ExplicitError::LimitExceeded(
            Resource::Work
        )))
    ));
    // A selector and pivot have distinct scratch footprints. The exact
    // replay still receives its own budget; no stage can silently bypass it.
    let no_cubic = AutomaticLimits {
        max_cubic_pivots: 0,
        ..default
    };
    let before = reduce_automatically(&m, Field::Rational, no_cubic).unwrap();
    assert_eq!(before.stop(), ReductionStop::CubicLimit);
    let tight_bytes = LimitsForAnalysis {
        max_analysis_bytes: before.stats().analysis_bytes,
        ..default.analysis
    };
    assert!(matches!(
        reduce_automatically(
            &m,
            Field::Rational,
            AutomaticLimits {
                analysis: tight_bytes,
                ..default
            }
        ),
        Err(AutomaticError::Reduction(Error::AnalysisBytes))
    ));
    assert!(matches!(
        rank_automatically(
            &m,
            Field::Rational,
            AutomaticLimits {
                analysis: tight_bytes,
                ..no_cubic
            }
        ),
        Err(AutomaticError::Fallback(Error::AnalysisBytes))
    ));
    let cycle = sparse(2, 2, &[1, 1, 1, 1]);
    let no_cycle_work = AutomaticLimits {
        analysis: LimitsForAnalysis {
            max_cycle_work: 0,
            ..default.analysis
        },
        ..default
    };
    assert!(matches!(
        reduce_automatically(&cycle, Field::F2, no_cycle_work),
        Err(AutomaticError::Reduction(Error::CycleWork))
    ));
}

#[test]
fn seeded_matrices_match_minors_across_limits_and_fields() {
    let mut state = 0xb8a5_21c7_u32;
    let default = AutomaticLimits::default();
    for trial in 0..384 {
        let (rows, cols) = (1 + trial % 5, 1 + (trial / 5) % 5);
        let entries: Vec<_> = (0..rows * cols)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let b = state >> 16;
                if b & 3 > (trial as u32 & 3) {
                    0
                } else {
                    i64::from(b % 7) - 3
                }
            })
            .collect();
        let m = sparse(rows, cols, &entries);
        for field in FIELDS {
            let expected = minor_rank(&m, field);
            let baseline = rank(
                &m,
                field,
                Strategy::PeelCyclesAndComponents,
                default.analysis,
            )
            .unwrap();
            assert_eq!(baseline.rank, expected);
            for max_cubic_pivots in [0, 1, 2] {
                let limits = AutomaticLimits {
                    max_cubic_pivots,
                    ..default
                };
                let reduced = reduce_automatically(&m, field, limits).unwrap();
                assert_eq!(reduced.residual().dimensions(), (rows, cols));
                assert!(reduced.stats().cubic_pivots <= max_cubic_pivots);
                assert_eq!(
                    reduced.rank_offset() + minor_rank(reduced.residual(), field),
                    expected
                );
                let full = rank_automatically(&m, field, limits).unwrap();
                assert_eq!(full.rank, expected);
                assert_eq!(full.rank, full.rank_offset + full.residual.rank);
            }
        }
    }
}
