use tensor_geometry::explicit::{
    Error as ExplicitError, Field, Limits, Resource, SparseMatrix, SparseTensor,
};
use tensor_geometry::sparse_rank::{Error, LimitsForAnalysis, Strategy, rank};

const FIELDS: [Field; 3] = [Field::Rational, Field::F2, Field::F3];
const STRATEGIES: [Strategy; 3] = [
    Strategy::Components,
    Strategy::PeelAndComponents,
    Strategy::PeelCyclesAndComponents,
];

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

fn signed_cycle(a: &[i64], b: &[i64]) -> (SparseMatrix, Vec<i64>) {
    let n = a.len();
    let mut dense = vec![0; n * n];
    for i in 0..n {
        dense[i * n + i] = a[i];
        dense[i * n + (i + 1) % n] = b[i];
    }
    (from_dense(n, n, &dense), dense)
}

#[test]
fn signed_cycles_match_independent_permutation_minors() {
    let mut seed = 0x07d8_a691_6e2b_908f;
    let limits = LimitsForAnalysis::default();
    for trial in 0_usize..450 {
        let n = 2 + trial % 5;
        let mut sample = || (random(&mut seed) % 17) as i64 - 8;
        let mut a: Vec<_> = (0..n).map(|_| sample()).collect();
        let mut b: Vec<_> = (0..n).map(|_| sample()).collect();
        // Many true cycles even modulo 2 and 3, interleaved with
        // controls where literal or field zeros destroy the cycle.
        if trial & 1 == 0 {
            let units = [-5, -1, 1, 5];
            for v in a.iter_mut().chain(&mut b) {
                *v = units[v.unsigned_abs() as usize % 4];
            }
        }
        let (m, dense) = signed_cycle(&a, &b);
        for f in FIELDS {
            let reference = minor_rank(&dense, n, n, f);
            let got = rank(&m, f, Strategy::PeelCyclesAndComponents, limits).unwrap();
            assert_eq!(got.rank, reference, "trial {trial} {f:?}: a={a:?}, b={b:?}");
            let normalized_live = |&x: &i64| match f {
                Field::Rational => x != 0,
                Field::F2 => x & 1 != 0,
                Field::F3 => x.rem_euclid(3) != 0,
            };
            assert_eq!(
                got.cycle_components,
                usize::from(a.iter().chain(&b).all(normalized_live))
            );
        }
    }
}

#[test]
fn exact_bit_cap_and_shortcuts_are_separate_from_work_cap() {
    let strategy = Strategy::PeelCyclesAndComponents;
    let l = LimitsForAnalysis::default();
    let (a, _) = signed_cycle(&[3, 5], &[5, 3]);
    let four = LimitsForAnalysis {
        max_product_bits: 4,
        ..l
    };
    let got = rank(&a, Field::Rational, strategy, four).unwrap();
    assert_eq!(
        (got.rank, got.cycle_components, got.peak_product_bits),
        (1, 1, 4)
    );
    let three = LimitsForAnalysis {
        max_product_bits: 3,
        ..l
    };
    assert_eq!(
        rank(&a, Field::Rational, strategy, three),
        Err(Error::ProductBits)
    );
    let no_recheck = LimitsForAnalysis {
        max_cycle_work: 2,
        ..l
    };
    assert_eq!(
        rank(&a, Field::Rational, strategy, no_recheck),
        Err(Error::CycleWork)
    );

    let no_bigint = LimitsForAnalysis {
        max_product_bits: 0,
        ..l
    };
    // Same-signed monomials at odd order; unequal dyadic valuations;
    // disjoint magnitude intervals; aligned odd terms after stripping 2s.
    for (a, b, expected) in [
        (&[i64::MAX; 3][..], &[i64::MAX - 2; 3][..], 3),
        (&[2, 1][..], &[1, 1][..], 2),
        (&[3, 1][..], &[1, 1][..], 2),
        (&[i64::MIN, 3][..], &[-1, 3][..], 2),
        (&[i64::MIN, 3][..], &[i64::MIN, 3][..], 1),
    ] {
        let (m, _) = signed_cycle(a, b);
        let got = rank(&m, Field::Rational, strategy, no_bigint).unwrap();
        assert_eq!((got.rank, got.peak_product_bits), (expected, 0));
    }
}

#[test]
fn rational_products_beyond_i128_are_checked_without_modular_substitution() {
    let m = i64::MAX;
    let a: Vec<_> = (0..6).map(|k| m - 2 * k).collect();
    let b: Vec<_> = a.iter().cycle().skip(1).take(a.len()).copied().collect();
    let (cycle, _) = signed_cycle(&a, &b);
    let s = Strategy::PeelCyclesAndComponents;
    let ample = LimitsForAnalysis {
        max_product_bits: 400,
        ..LimitsForAnalysis::default()
    };
    let exact = rank(&cycle, Field::Rational, s, ample).unwrap();
    // Exactly equal products of permuted factors, with determinant sign
    // negative at even order. The encoded rank is exactly n-1.
    assert_eq!(exact.rank, 5);
    assert!(exact.peak_product_bits > 128);
    let strict = LimitsForAnalysis {
        max_product_bits: 128,
        ..ample
    };
    assert_eq!(
        rank(&cycle, Field::Rational, s, strict),
        Err(Error::ProductBits)
    );
}

#[test]
fn leaf_peeling_preserves_or_breaks_a_unicyclic_core_exactly() {
    let f = Field::Rational;
    let l = LimitsForAnalysis::default();
    let s = Strategy::PeelCyclesAndComponents;
    let tail = from_dense(3, 3, &[1, 1, 2, 1, 1, 0, 0, 0, 3]);
    let got = rank(&tail, f, s, l).unwrap();
    assert_eq!(
        (
            got.rank,
            got.leaf_pivots,
            got.cycle_components,
            got.peak_block_cells
        ),
        (2, 1, 1, 0)
    );
    let one_leaf = from_dense(3, 2, &[1, 1, 1, 1, 2, 0]);
    let got = rank(&one_leaf, f, s, l).unwrap();
    assert_eq!((got.rank, got.leaf_pivots, got.cycle_components), (2, 2, 0));
}

#[test]
fn huge_cycles_need_no_backend_and_noncycles_still_reject_under_fill_cap() {
    let n = 16_384;
    let mut entries = Vec::new();
    for i in 0..n {
        entries.push(([i, i], 1));
        entries.push(([i, (i + 1) % n], 1));
    }
    let cycle = matrix(n, n, &entries);
    let l = LimitsForAnalysis::default();
    assert_eq!(
        cycle.rank(Field::F2, l.backend),
        Err(ExplicitError::LimitExceeded(Resource::Entries))
    );
    for f in FIELDS {
        let got = rank(&cycle, f, Strategy::PeelCyclesAndComponents, l).unwrap();
        assert_eq!(
            (got.rank, got.cycle_components, got.peak_block_cells),
            (n - 1, 1, 0)
        );
    }
    entries.push(([0, n / 2], 1));
    let chord = matrix(n, n, &entries);
    assert_eq!(
        rank(&chord, Field::F2, Strategy::PeelCyclesAndComponents, l),
        Err(Error::BlockCells {
            rows: n,
            columns: n,
            limit: 1_000_000
        })
    );
}

#[test]
fn cycle_work_is_cumulative_across_disconnected_blocks() {
    let m = from_dense(4, 4, &[1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1]);
    let l = LimitsForAnalysis::default();
    let got = rank(&m, Field::F2, Strategy::PeelCyclesAndComponents, l).unwrap();
    assert_eq!((got.rank, got.cycle_components, got.cycle_work), (2, 2, 2));
    let l = LimitsForAnalysis {
        max_cycle_work: 1,
        ..l
    };
    assert_eq!(
        rank(&m, Field::F2, Strategy::PeelCyclesAndComponents, l),
        Err(Error::CycleWork)
    );
}

#[test]
fn odd_rational_cycle_uses_the_two_signed_matchings() {
    let a = from_dense(3, 3, &[1, -1, 0, 0, 1, 1, 1, 0, 1]);
    for field in FIELDS {
        let limits = LimitsForAnalysis {
            max_block_cells: 0,
            ..LimitsForAnalysis::default()
        };
        let report = rank(&a, field, Strategy::PeelCyclesAndComponents, limits).unwrap();
        assert_eq!(
            (
                report.rank,
                report.cycle_components,
                report.peak_block_cells
            ),
            (2, 1, 0)
        );
    }
}
