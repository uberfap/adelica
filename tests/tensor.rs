use tensor_geometry::{Point, TensorError, TensorProduct};

fn sites() -> [Point; 4] {
    [(0., 0.), (3., 0.), (3., 4.), (0., 4.)].map(|(x, y)| Point::new(x, y).unwrap())
}

#[test]
fn rejected_changes_leave_product_intact() {
    use TensorError::*;
    let mut t = TensorProduct::new(sites());
    t.add_index(&[0, 1], 2).unwrap();
    assert_eq!(t.add_index(&[], 2), Err(EmptySupport));
    assert_eq!(t.add_index(&[0], 0), Err(ZeroCardinality));
    assert_eq!(t.add_index(&[2, 4], 2), Err(UnknownSite(4)));
    assert_eq!(t.add_index(&[1, 2, 1], 2), Err(DuplicateSite(1)));
    assert_eq!(
        t.cut_rank(&[true]).unwrap_err(),
        PartitionLength {
            expected: 4,
            actual: 1
        }
    );
    assert_eq!(t.geometric_cost(), Some(3.));
    assert_eq!(
        t.cut_rank(&[true, false, false, false]).unwrap().factors(),
        [2]
    );
}

#[test]
fn geometry_and_partition_are_independent() {
    let a = sites()[0];
    let mut t = TensorProduct::new([a, a]);
    t.add_index(&[1, 0], 3).unwrap();
    assert_eq!(t.geometric_cost(), Some(0.));
    assert_eq!(t.cut_rank(&[true, false]).unwrap().checked_value(), Some(3));
    let empty = TensorProduct::new([]);
    assert_eq!(empty.geometric_cost(), Some(0.));
    assert_eq!(empty.cut_rank(&[]).unwrap().checked_value(), Some(1));
}

#[test]
fn rank_survives_overflow() {
    let mut t = TensorProduct::new(sites());
    let cut = [true, false, false, false];
    for _ in 0..127 {
        t.add_index(&[0, 1], 2).unwrap();
    }
    assert_eq!(t.cut_rank(&cut).unwrap().checked_value(), Some(1 << 127));
    t.add_index(&[0, 1], 2).unwrap();
    let r = t.cut_rank(&cut).unwrap();
    assert_eq!(r.checked_value(), None);
    assert_eq!(r.factors(), [2; 128]);
    assert_eq!(r.log2(), 128.);
    assert_eq!(t.geometric_cost(), Some(384.));
}

// Enumerate copy-tensor basis terms. A row or column is the ordered tuple
// of local labels on that side. Drop all-zero rows and columns, then
// eliminate over GF(2). The copy-tensor rank formula holds over any field.
fn matrix_rank(indices: &[(&[usize], u32)], side: [bool; 4]) -> u32 {
    use std::collections::BTreeMap;
    let mut rows = BTreeMap::new();
    let mut cols = BTreeMap::new();
    let mut matrix = [0_u64; 64];
    let terms = indices.iter().map(|(_, d)| d).product::<u32>();
    assert!(terms <= 64);
    for mut n in 0..terms {
        let mut keys = [Vec::new(), Vec::new()];
        for &(ids, d) in indices {
            let label = n % d;
            n /= d;
            for &site in ids {
                keys[usize::from(side[site])].push(label);
            }
        }
        let [a, b] = keys;
        let r = rows.len();
        let c = cols.len();
        let row = *rows.entry(a).or_insert(r);
        let col = *cols.entry(b).or_insert(c);
        matrix[row] ^= 1_u64 << col;
    }
    let mut pivots = [0_u64; 64];
    let mut rank = 0;
    for mut row in matrix {
        while row != 0 {
            let pivot = &mut pivots[row.trailing_zeros() as usize];
            if *pivot == 0 {
                *pivot = row;
                rank += 1;
                break;
            }
            row ^= *pivot;
        }
    }
    rank
}

#[test]
fn all_pairs_of_nonempty_supports_and_all_cuts() {
    let supports: Vec<Vec<usize>> = (1..16)
        .map(|bits| (0..4).filter(|i| bits & (1 << i) != 0).collect())
        .collect();
    for a in &supports {
        for b in &supports {
            let indices: [(&[usize], u32); 3] = [(a, 2), (b, 3), (&[0, 2, 3], 2)];
            let mut t = TensorProduct::new(sites());
            for (ids, d) in indices {
                t.add_index(ids, d).unwrap();
            }
            for mask in 0..16 {
                let side = std::array::from_fn(|i| mask & (1 << i) != 0);
                assert_eq!(
                    t.cut_rank(&side).unwrap().checked_value(),
                    Some(matrix_rank(&indices, side).into()),
                    "{indices:?} {side:?}"
                );
            }
        }
    }
}
