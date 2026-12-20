use adelica::{Point, TensorError, TensorProduct};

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
