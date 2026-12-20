//! Small, deliberately materialized reference tensors.
//!
//! The oracle fills every entry from its site-basis labels, then performs
//! exact integer elimination. It does not derive ranks from crossing
//! supports or compare products of those supports.

use adelica::{Point, TensorError, TensorProduct, block_sum_rank};

#[derive(Clone, Debug)]
struct Index {
    sites: Vec<usize>,
    radices: usize,
}

fn index(mask: usize, sites: usize, dimension: usize) -> Index {
    Index {
        sites: (0..sites).filter(|i| mask & (1 << i) != 0).collect(),
        radices: dimension,
    }
}

fn tensor(positions: &[Point], factors: &[Index]) -> TensorProduct {
    let mut t = TensorProduct::new(positions.to_vec());
    for idx in factors {
        t.add_index(&idx.sites, u32::try_from(idx.radices).unwrap())
            .unwrap();
    }
    t
}

fn point(x: f64, y: f64) -> Point {
    Point::new(x, y).unwrap()
}

fn site_basis(site: usize, indices: &[Index]) -> Vec<(usize, usize)> {
    indices
        .iter()
        .enumerate()
        .filter_map(|(j, idx)| idx.sites.contains(&site).then_some((j, idx.radices)))
        .collect()
}

fn side_basis(side: &[bool], wanted: bool, indices: &[Index]) -> Vec<Vec<(usize, usize)>> {
    let mut rows = vec![vec![]];
    for site in (0..side.len()).filter(|&i| side[i] == wanted) {
        for (index, radix) in site_basis(site, indices) {
            rows = rows
                .into_iter()
                .flat_map(|row| {
                    (0..radix).map(move |label| {
                        let mut row = row.clone();
                        row.push((index, label));
                        row
                    })
                })
                .collect();
        }
    }
    rows
}

fn entry(a: &[(usize, usize)], b: &[(usize, usize)], indices: usize) -> i128 {
    let mut seen: Vec<Option<usize>> = vec![None; indices];
    for &(i, label) in a.iter().chain(b) {
        match seen[i] {
            None => seen[i] = Some(label),
            Some(previous) if previous != label => return 0,
            Some(_) => (),
        }
    }
    1
}

fn flatten(side: &[bool], factors: &[Index]) -> Vec<Vec<i128>> {
    let rows = side_basis(side, false, factors);
    let columns = side_basis(side, true, factors);
    rows.iter()
        .map(|r| columns.iter().map(|c| entry(r, c, factors.len())).collect())
        .collect()
}

// Bareiss elimination, with checked exact divisions and skipped zero
// pivot columns. These bounded test matrices fit comfortably in i128.
fn exact_rank(mut a: Vec<Vec<i128>>) -> usize {
    let mut rank = 0;
    let mut last = 1;
    for c in 0..a[0].len() {
        let Some(p) = (rank..a.len()).find(|&r| a[r][c] != 0) else {
            continue;
        };
        a.swap(p, rank);
        let pivot_row = a[rank].clone();
        let pivot = pivot_row[c];
        for row in a.iter_mut().skip(rank + 1) {
            let below = row[c];
            for (value, &top) in row.iter_mut().zip(&pivot_row).skip(c + 1) {
                let numerator = *value * pivot - below * top;
                assert_eq!(numerator % last, 0, "oracle division was not exact");
                *value = numerator / last;
            }
            row[c] = 0;
        }
        last = pivot;
        rank += 1;
    }
    rank
}

fn partition(n: usize, mask: usize) -> Vec<bool> {
    (0..n).map(|i| mask & (1 << i) != 0).collect()
}

fn diagonal_blocks(blocks: &[Vec<Vec<i128>>]) -> Vec<Vec<i128>> {
    let mut output =
        vec![vec![0; blocks.iter().map(|b| b[0].len()).sum()]; blocks.iter().map(Vec::len).sum()];
    let (mut r, mut c) = (0, 0);
    for block in blocks {
        for row in block {
            output[r][c..c + row.len()].copy_from_slice(row);
            r += 1;
        }
        c += block[0].len();
    }
    output
}

#[test]
fn elimination_oracle_handles_pivots_and_dependent_rows() {
    assert_eq!(exact_rank(vec![vec![0, 2, 1], vec![0, 4, 2]]), 1);
    assert_eq!(
        exact_rank(vec![vec![0, 1, 1], vec![2, 0, 0], vec![4, 2, 2]]),
        2
    );
    assert_eq!(exact_rank(vec![vec![0, 0], vec![0, 0]]), 0);
}

#[test]
fn exhaust_small_formats_and_flattenings() {
    let n = 3;
    // Coincident coordinates are still different tensor slots.
    let points = [point(0., 0.), point(0., 0.), point(1., 0.)];
    for a in 1..1 << n {
        for b in 1..1 << n {
            for (d, e) in [(1, 2), (2, 2), (2, 3), (3, 2)] {
                let indices = [index(a, n, d), index(b, n, e)];
                let model = tensor(&points, &indices);
                let mut nontrivial_values = Vec::new();
                for m in 0..1 << n {
                    let side = partition(n, m);
                    let dense = flatten(&side, &indices);
                    assert_eq!(
                        model.ambient_entry_count().checked_value(),
                        Some((dense.len() * dense[0].len()) as u128),
                    );
                    let expect = exact_rank(dense) as u128;
                    assert_eq!(
                        model.cut_rank(&side).unwrap().checked_value(),
                        Some(expect),
                        "supports {a:b}/{b:b}; dimensions {d}/{e}; cut {m:b}",
                    );
                    if m != 0 && m & 1 == 0 {
                        nontrivial_values.push((m, expect));
                    }
                }
                for site in 0..n {
                    let one_site = partition(n, 1 << site);
                    let dimension = side_basis(&one_site, true, &indices).len();
                    assert_eq!(
                        model.local_dimension(site).unwrap().checked_value(),
                        Some(dimension as u128),
                    );
                    assert_eq!(
                        model.local_dimensions()[site].checked_value(),
                        Some(dimension as u128),
                    );
                }
                let cuts = model.cuts(3).unwrap();
                for (cut, &(mask, rank)) in cuts.zip(&nontrivial_values) {
                    assert_eq!(cut.side, partition(n, mask));
                    assert_eq!(cut.rank.checked_value(), Some(rank));
                }
                let extremes = model.cut_extrema(3).unwrap().unwrap();
                let min = nontrivial_values.iter().min_by_key(|v| (v.1, v.0)).unwrap();
                let max = nontrivial_values
                    .iter()
                    .min_by_key(|v| (std::cmp::Reverse(v.1), v.0))
                    .unwrap();
                assert_eq!(extremes.minimum.side, partition(n, min.0));
                assert_eq!(extremes.maximum.side, partition(n, max.0));
                assert!(model.cuts(2).is_err());
            }
        }
    }
}

#[test]
fn explicit_blocks_and_overlap_control() {
    let points = [point(0., 0.), point(2., 0.), point(0., 3.), point(1., 1.)];
    let families = [
        vec![index(0b1111, 4, 3), index(0b0010, 4, 2)],
        vec![index(0b0111, 4, 2), index(0b1100, 4, 2)],
        vec![],
    ];
    let models: Vec<_> = families.iter().map(|f| tensor(&points, f)).collect();
    for m in 1..15 {
        let side = partition(4, m);
        let blocks: Vec<_> = families.iter().map(|f| flatten(&side, f)).collect();
        let blocked = diagonal_blocks(&blocks);
        let ranks: Vec<_> = models.iter().map(|t| t.cut_rank(&side).unwrap()).collect();
        assert_eq!(
            block_sum_rank(ranks.iter()).checked_value(),
            Some(exact_rank(blocked) as u128),
        );
    }

    // Ordinary addition in the same format need not add ranks.
    let a = flatten(&[false, true], &[index(0b11, 2, 2)]);
    let cancelled = a
        .iter()
        .map(|row| {
            row.iter()
                .zip(row)
                .map(|(&left, &right)| left - right)
                .collect()
        })
        .collect();
    assert_eq!(exact_rank(a), 2);
    assert_eq!(exact_rank(cancelled), 0);
}

#[test]
fn malformed_hypotheses_leave_tensor_unchanged() {
    let p = point(0., 0.);
    let mut t = TensorProduct::new([p, p]);
    t.add_index(&[0, 1], 2).unwrap();
    for (support, d, expected) in [
        (&[][..], 2, TensorError::EmptySupport),
        (&[0, 1], 0, TensorError::ZeroCardinality),
        (&[0, 0], 2, TensorError::DuplicateSite(0)),
        (&[0, 2], 2, TensorError::UnknownSite(2)),
    ] {
        assert_eq!(t.add_index(support, d), Err(expected));
        assert_eq!(t.cut_rank(&[true, false]).unwrap().checked_value(), Some(2));
        assert_eq!(t.ambient_entry_count().checked_value(), Some(4));
    }
    assert!(matches!(
        t.cut_rank(&[true]),
        Err(TensorError::PartitionLength {
            expected: 2,
            actual: 1
        }),
    ));
}

#[path = "independent_oracles/numeric_fixtures.rs"]
mod numeric_fixtures;

#[test]
fn high_precision_geometry_and_spectral_fixtures() {
    fn close(actual: f64, expected: u64, name: &str) {
        assert!(
            actual.is_finite() && actual >= 0. && actual.to_bits().abs_diff(expected) <= 8,
            "{name}: got {actual:.17e}, expected {:.17e}",
            f64::from_bits(expected),
        );
    }

    for case in numeric_fixtures::CASES {
        let sites: Vec<_> = case
            .sites
            .iter()
            .map(|&(x, y)| point(f64::from_bits(x), f64::from_bits(y)))
            .collect();
        let mut blocks: Vec<_> = case
            .blocks
            .iter()
            .map(|factors| {
                let mut t = TensorProduct::new(sites.clone());
                for &(sites, dimension) in *factors {
                    t.add_index(sites, dimension).unwrap();
                }
                t
            })
            .collect();
        close(
            adelica::semiperimeter(&sites).unwrap(),
            case.half,
            case.name,
        );
        close(adelica::diameter(&sites).unwrap(), case.diameter, case.name);
        close(
            adelica::spectral_direct_sum_cost(&blocks).unwrap(),
            case.spectral,
            case.name,
        );
        blocks.reverse();
        close(
            adelica::spectral_direct_sum_cost(&blocks).unwrap(),
            case.spectral,
            case.name,
        );
    }
}
