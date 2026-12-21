use tensor_geometry::{CutLimit, Point, TensorProduct};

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

#[test]
fn near_equal_ranks_above_u128_keep_their_order() {
    // All nontrivial cuts have a common factor of 2^128. The two
    // single-wire cuts differ by one before scaling, below f64 resolution.
    let mut t = product(3);
    for _ in 0..128 {
        t.add_index(&[0, 1, 2], 2).unwrap();
    }
    let n = 1u32 << 30;
    for d in [n, n] {
        t.add_index(&[0, 1], d).unwrap();
    }
    for d in [n - 1, n + 1] {
        t.add_index(&[0, 2], d).unwrap();
    }
    let result = t.cut_extrema(3).unwrap().unwrap();
    assert!(result.minimum.rank.checked_value().is_none());
    assert_eq!(result.minimum.side, [false, false, true]);
    assert_eq!(result.maximum.side, [false, true, true]);
    let first = t.cut_rank(&[false, true, false]).unwrap();
    assert!(first.cmp_value(&result.minimum.rank).is_gt());
    assert!(first.cmp_value(&result.maximum.rank).is_lt());
}

#[test]
fn equal_products_with_different_factorizations() {
    let mut t = product(3);
    for _ in 0..10 {
        t.add_index(&[0, 1], u32::MAX).unwrap();
        t.add_index(&[0, 2], 65535).unwrap();
        t.add_index(&[0, 2], 65537).unwrap();
    }
    let a = t.cut_rank(&[false, true, false]).unwrap();
    let b = t.cut_rank(&[false, false, true]).unwrap();
    assert!(a.cmp_value(&b).is_eq());
    assert_eq!(
        t.cut_extrema(3).unwrap().unwrap().minimum.side,
        [false, true, false]
    );
}

#[test]
fn complete_scan_matches_full_partitions_including_complements() {
    use std::collections::BTreeMap;
    for n in 2..=10 {
        let mut t = product(n);
        for i in 1..n {
            t.add_index(&[i - 1, i], i as u32 + 1).unwrap();
        }
        let mut expected = BTreeMap::new();
        for mask in 1..(1usize << n) - 1 {
            let mut side: Vec<_> = (0..n).map(|i| mask & (1 << i) != 0).collect();
            let rank = t.cut_rank(&side).unwrap().checked_value().unwrap();
            if side[0] {
                side.iter_mut().for_each(|f| *f = !*f);
            }
            expected.insert(side, rank);
        }
        let mut cuts = t.cuts(expected.len()).unwrap();
        assert_eq!(cuts.len(), expected.len());
        let result = t.cut_extrema(expected.len()).unwrap().unwrap();
        assert_eq!(
            result.minimum.rank.checked_value(),
            expected.values().min().copied()
        );
        assert_eq!(
            result.maximum.rank.checked_value(),
            expected.values().max().copied()
        );
        for cut in &mut cuts {
            assert_eq!(expected.remove(&cut.side), cut.rank.checked_value());
        }
        assert!(expected.is_empty());
    }
}

fn check_against_explicit_ranks(t: &TensorProduct) {
    let count = t.cut_count().unwrap();
    let result = t.cut_extrema(count).unwrap().unwrap();
    let mut cuts = t.cuts(count).unwrap();
    let mut min = cuts.next().unwrap();
    let mut max = min.clone();
    for cut in cuts {
        if cut.rank.cmp_value(&min.rank).is_lt() {
            min = cut;
        } else if cut.rank.cmp_value(&max.rank).is_gt() {
            max = cut;
        }
    }
    for (got, expected) in [(result.minimum, min), (result.maximum, max)] {
        assert_eq!(got.side, expected.side);
        assert_eq!(got.rank.factors(), expected.rank.factors());
    }
}

#[test]
fn binary_extrema_match_every_pair_of_five_site_supports() {
    let supports: Vec<Vec<usize>> = (1..32)
        .map(|mask| (0..5).filter(|i| mask & (1 << i) != 0).collect())
        .collect();
    for a in &supports {
        for b in &supports {
            let mut t = product(5);
            for (sites, d) in [(a, 4), (b, 16), (a, 8), (b, 1)] {
                t.add_index(sites, d).unwrap();
            }
            t.add_index(&[0, 2, 4], 2).unwrap();
            check_against_explicit_ranks(&t);
        }
    }
}

#[test]
fn binary_extrema_preserve_ties_and_overflowing_factors() {
    let mut t = product(4);
    check_against_explicit_ranks(&t);
    t.add_index(&[0, 1], 1).unwrap();
    t.add_index(&[3], 7).unwrap();
    check_against_explicit_ranks(&t);
    for _ in 0..10 {
        t.add_index(&[3, 0, 2], 1 << 31).unwrap();
        t.add_index(&[1, 2], 1 << 30).unwrap();
    }
    check_against_explicit_ranks(&t);
    t.add_index(&[2, 3], 3).unwrap();
    check_against_explicit_ranks(&t);
}

#[test]
fn constant_rank_still_respects_budget_and_returns_first_cut() {
    let mut t = product(6);
    t.add_index(&[0, 1, 2, 3, 4, 5], 3).unwrap();
    t.add_index(&[0, 1], 1).unwrap();
    assert!(t.cut_extrema(30).is_err());
    let result = t.cut_extrema(31).unwrap().unwrap();
    for cut in [result.minimum, result.maximum] {
        assert_eq!(cut.side, [false, true, false, false, false, false]);
        assert_eq!(cut.rank.factors(), &[3, 1]);
    }
}
