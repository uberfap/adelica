use adelica::explicit::{
    Error as ExplicitError, Field, Limits, Resource, SparseMatrix, SparseTensor,
};
use adelica_scalable_exact_rank_experiment::{Error, LimitsForAnalysis, Strategy, rank};

const FIELDS: [Field; 3] = [Field::Rational, Field::F2, Field::F3];
const STRATEGIES: [Strategy; 2] = [Strategy::Components, Strategy::PeelAndComponents];

fn matrix(rows: usize, columns: usize, coords: &[([usize; 2], i64)]) -> SparseMatrix {
    let limits = Limits::default();
    SparseTensor::new(&[rows, columns], coords, limits)
        .unwrap()
        .flatten(&[true, false], limits)
        .unwrap()
}

fn from_dense(rows: usize, columns: usize, dense: &[i64]) -> SparseMatrix {
    let entries: Vec<_> = dense
        .iter()
        .enumerate()
        .filter(|&(_, v)| *v != 0)
        .map(|(i, &v)| ([i / columns, i % columns], v))
        .collect();
    matrix(rows, columns, &entries)
}

fn determinant(dense: &[i128], n: usize) -> i128 {
    if n == 0 {
        return 1;
    }
    let mut total = 0;
    for (column, &first) in dense[..n].iter().enumerate() {
        let submatrix: Vec<_> = dense[n..]
            .chunks_exact(n)
            .flat_map(|row| {
                row.iter()
                    .enumerate()
                    .filter(|(i, _)| *i != column)
                    .map(|(_, v)| *v)
            })
            .collect();
        let term = first * determinant(&submatrix, n - 1);
        total += if column & 1 == 0 { term } else { -term };
    }
    total
}

fn minor_rank(dense: &[i64], rows: usize, columns: usize, field: Field) -> usize {
    let sets = |k: usize, len: usize| {
        (1usize..(1usize << len))
            .filter(move |s| s.count_ones() as usize == k)
            .map(move |s| (0..len).filter(|i| (s >> *i) & 1 != 0).collect::<Vec<_>>())
    };
    for k in (1..=rows.min(columns)).rev() {
        for row_set in sets(k, rows) {
            for column_set in sets(k, columns) {
                let submatrix: Vec<_> = row_set
                    .iter()
                    .flat_map(|r| {
                        column_set
                            .iter()
                            .map(move |c| i128::from(dense[r * columns + c]))
                    })
                    .collect();
                let d = determinant(&submatrix, k);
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

fn random(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

#[test]
fn exact_rank_matches_independent_minors_in_all_fields() {
    let mut seed = 0x85e2_179b_6499_4a61;
    for trial in 0_usize..600 {
        let rows = 1 + trial % 6;
        let columns = 1 + (trial / 6) % 6;
        let mut dense: Vec<i64> = (0..rows * columns)
            .map(|_| {
                let z = random(&mut seed);
                if z & 3 > (trial & 3) as u64 {
                    0
                } else {
                    ((z >> 16) % 13) as i64 - 6
                }
            })
            .collect();
        if trial & 7 == 0 {
            for (i, v) in dense.iter_mut().enumerate() {
                if ((i / columns) ^ (i % columns)) & 1 != 0 {
                    *v = 0;
                }
            }
        }
        let m = from_dense(rows, columns, &dense);
        let limits = LimitsForAnalysis::default();
        for field in FIELDS {
            let expected = minor_rank(&dense, rows, columns, field);
            assert_eq!(m.rank(field, limits.backend), Ok(expected));
            for mode in STRATEGIES {
                let got = rank(&m, field, mode, limits).unwrap();
                assert_eq!(got.rank, expected, "{trial} {field:?} {mode:?}");
                assert!(got.leaf_pivots <= got.rank);
                assert!(got.peak_block_cells <= got.total_block_cells);
            }
        }
    }
}

#[test]
fn components_are_field_specific_and_preserve_rank() {
    let m = from_dense(2, 2, &[2, 1, 1, 2]);
    let l = LimitsForAnalysis::default();
    let b = rank(&m, Field::F2, Strategy::Components, l).unwrap();
    let q = rank(&m, Field::Rational, Strategy::PeelAndComponents, l).unwrap();
    let t = rank(&m, Field::F3, Strategy::PeelAndComponents, l).unwrap();
    assert_eq!(
        (
            b.rank,
            b.live_entries,
            b.residual_components,
            b.peak_block_cells
        ),
        (2, 2, 2, 1)
    );
    assert_eq!(
        (
            q.rank,
            q.live_entries,
            q.residual_components,
            q.peak_block_cells
        ),
        (2, 4, 1, 4)
    );
    assert_eq!(
        (
            t.rank,
            t.live_entries,
            t.residual_components,
            t.peak_block_cells
        ),
        (1, 4, 1, 4)
    );
}

#[test]
fn disconnected_blocks_reduce_peak_fill_and_total_budget_stays_bounded() {
    let mut entries = Vec::new();
    let n = 2_000;
    // Components are interleaved globally, not already contiguous blocks.
    for i in 0..n {
        for (r, c, v) in [(i, i, 1), (i, n + i, 1), (n + i, i, 1), (n + i, n + i, -1)] {
            entries.push(([3 * r, 4 * c], v));
        }
    }
    let m = matrix(20_000, 20_000, &entries);
    let limits = LimitsForAnalysis::default();
    assert_eq!(
        m.rank(Field::Rational, limits.backend),
        Err(ExplicitError::LimitExceeded(Resource::Entries))
    );
    let q = rank(&m, Field::Rational, Strategy::PeelAndComponents, limits).unwrap();
    let b = rank(&m, Field::F2, Strategy::PeelAndComponents, limits).unwrap();
    assert_eq!(
        (
            q.rank,
            q.leaf_pivots,
            q.residual_components,
            q.peak_block_cells,
            q.total_block_cells
        ),
        (2 * n, 0, n, 4, 4 * n)
    );
    assert_eq!(b.rank, n);
    let strict = LimitsForAnalysis {
        max_total_block_cells: 4 * n - 1,
        ..limits
    };
    assert_eq!(
        rank(&m, Field::Rational, Strategy::Components, strict),
        Err(Error::TotalBlockCells)
    );
}

#[test]
fn peel_unblocks_a_connected_chain_but_not_its_closed_cycle() {
    let n = 1_024;
    let mut entries = Vec::new();
    for i in 0..n {
        entries.push(([i, i], 1));
        if i + 1 < n {
            entries.push(([i, i + 1], 1));
        }
    }
    let m = matrix(n, n, &entries);
    let limits = LimitsForAnalysis::default();
    assert_eq!(
        m.rank(Field::Rational, limits.backend),
        Err(ExplicitError::LimitExceeded(Resource::Entries))
    );
    let blocked = Error::BlockCells {
        rows: n,
        columns: n,
        limit: 1_000_000,
    };
    assert_eq!(
        rank(&m, Field::Rational, Strategy::Components, limits),
        Err(blocked)
    );
    for field in FIELDS {
        let q = rank(&m, field, Strategy::PeelAndComponents, limits).unwrap();
        assert_eq!(
            (
                q.rank,
                q.leaf_pivots,
                q.residual_components,
                q.total_block_cells
            ),
            (n, n, 0, 0)
        );
    }
    entries.push(([n - 1, 0], 1));
    let circle = matrix(n, n, &entries);
    assert_eq!(
        rank(
            &circle,
            Field::Rational,
            Strategy::PeelAndComponents,
            limits
        ),
        Err(blocked)
    );
}

#[test]
fn no_fill_leaf_pivots_can_avoid_real_rational_coefficient_growth() {
    let m = i64::MAX;
    let a = from_dense(
        4,
        4,
        &[
            0,
            0,
            -(m - 7),
            0,
            -(m - 52),
            0,
            -(m - 35),
            0,
            -m,
            -(m - 31),
            0,
            -(m - 51),
            m - 2,
            m - 51,
            m - 28,
            0,
        ],
    );
    // Unique nonzero determinant term: columns [2,0,3,1].
    // All four selected coefficients are nonzero; its product needs >i128.
    let limits = LimitsForAnalysis::default();
    assert_eq!(
        a.rank(Field::Rational, limits.backend),
        Err(ExplicitError::ArithmeticOverflow)
    );
    assert_eq!(
        rank(&a, Field::Rational, Strategy::Components, limits),
        Err(Error::Backend(ExplicitError::ArithmeticOverflow))
    );
    let peeled = rank(&a, Field::Rational, Strategy::PeelAndComponents, limits).unwrap();
    assert_eq!(
        (peeled.rank, peeled.leaf_pivots, peeled.total_block_cells),
        (4, 4, 0)
    );
}

#[test]
fn fixed_budget_errors_and_zero_field_support() {
    let a = from_dense(2, 2, &[6, 12, 0, 18]);
    let l = LimitsForAnalysis::default();
    for f in [Field::F2, Field::F3] {
        assert_eq!(rank(&a, f, Strategy::PeelAndComponents, l).unwrap().rank, 0);
    }
    let run = |budget| rank(&a, Field::Rational, Strategy::PeelAndComponents, budget);
    assert_eq!(
        run(LimitsForAnalysis {
            max_input_entries: 2,
            ..l
        }),
        Err(Error::InputEntries)
    );
    assert_eq!(
        run(LimitsForAnalysis {
            max_analysis_bytes: 0,
            ..l
        }),
        Err(Error::AnalysisBytes)
    );
    assert_eq!(
        run(LimitsForAnalysis {
            max_support_vertices: 3,
            ..l
        }),
        Err(Error::SupportVertices)
    );
}
