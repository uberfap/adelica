use adelica::{CutLimit, Point, TensorProduct};

fn product(n: usize) -> TensorProduct {
    TensorProduct::new(vec![Point::new(0., 0.).unwrap(); n])
}

#[test]
fn no_partitions_or_insufficient_budget() {
    for n in 0..=1 {
        let t = product(n);
        assert_eq!(t.cuts(0).unwrap().len(), 0);
        assert!(t.cut_extrema(0).unwrap().is_none());
    }
    let t = product(4);
    assert_eq!(
        t.cut_extrema(6).unwrap_err(),
        CutLimit { sites: 4, limit: 6 }
    );
    assert_eq!(t.cuts(7).unwrap().len(), 7);
}

#[test]
fn count_boundaries_and_lazy_iteration() {
    let n = usize::BITS as usize + 1;
    let t = product(n);
    assert_eq!(t.cut_count(), Some(usize::MAX));
    let mut cuts = t.cuts(usize::MAX).unwrap();
    assert_eq!(cuts.len(), usize::MAX);
    assert_eq!(cuts.next().unwrap().side[0..3], [false, true, false]);
    assert!(cuts.next().is_some());
    let large = product(n + 1);
    assert_eq!(large.cut_count(), None);
    assert!(large.cuts(usize::MAX).is_err());
}

#[test]
fn triangle_and_wire_have_deterministic_witnesses() {
    let mut t = product(3);
    t.add_index(&[0, 1, 2], 2).unwrap();
    t.add_index(&[0, 1], 4).unwrap();
    let result = t.cut_extrema(3).unwrap().unwrap();
    assert_eq!(result.minimum.rank.checked_value(), Some(2));
    assert_eq!(result.minimum.side, [false, false, true]);
    assert_eq!(result.maximum.rank.checked_value(), Some(8));
    assert_eq!(result.maximum.side, [false, true, false]);
}
