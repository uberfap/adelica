use tensor_geometry::{Direction, Point, TensorProduct};

fn p(x: f64, y: f64) -> Point {
    Point::new(x, y).unwrap()
}

fn direction(x: f64, y: f64) -> Direction {
    Direction::new(x, y).unwrap()
}

#[test]
fn active_factors_match_direct_ranks_on_generated_tied_sweeps() {
    // At least 48 groups and 600 support entries: exercise both paths.
    // The integer projection oracle never uses the sweep comparator.
    const SITES: usize = 128;
    let mut seed = 113u64;
    let mut next = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (seed >> 32) as usize
    };
    for trial in 0..24 {
        let projected = (0..SITES)
            .map(|site| (197 * site + trial * 3) % SITES / 2)
            .collect::<Vec<_>>();
        let mut tensor = TensorProduct::new(
            projected
                .iter()
                .enumerate()
                .map(|(i, &x)| p(x as f64, (i % 9) as f64))
                .collect::<Vec<_>>(),
        );
        for i in 0..240 {
            let start = next() % SITES;
            let len = 1 + next() % 9;
            let ids = (0..len)
                .map(|j| (start + j * 7) % SITES)
                .collect::<Vec<_>>();
            tensor.add_index(&ids, [1, 2, 9, u32::MAX][i % 4]).unwrap();
        }
        // Exactly the same support/cardinality is still a separate index.
        for _ in 0..4 {
            tensor.add_index(&[0, 100, 103], 1).unwrap();
            tensor.add_index(&[0, 100, 103], 11).unwrap();
        }

        for reverse in [false, true] {
            let d = direction(if reverse { -1.0 } else { 1.0 }, 0.0);
            let mut ids = (0..SITES).collect::<Vec<_>>();
            ids.sort_by_key(|&i| {
                (
                    if reverse {
                        usize::MAX - projected[i]
                    } else {
                        projected[i]
                    },
                    i,
                )
            });
            let gaps = tensor.projection_gaps(d).collect::<Vec<_>>();
            let mut expected = Vec::new();
            let mut side = vec![false; SITES];
            for i in 1..SITES {
                let a = ids[i - 1];
                let b = ids[i];
                side[a] = true;
                if projected[a] != projected[b] {
                    expected.push((
                        (a, b),
                        i,
                        projected[a].abs_diff(projected[b]) as f64,
                        tensor.cut_rank(&side).unwrap(),
                    ));
                }
            }
            assert_eq!(gaps.len(), expected.len());
            let mut prefix = tensor.projection_gaps(d).take(8);
            for (gap, (ends, left, width, rank)) in gaps.iter().zip(expected) {
                assert_eq!(gap.endpoints, ends);
                assert_eq!(gap.left_count, left);
                assert_eq!(gap.width, Some(width));
                assert_eq!(gap.rank.factors(), rank.factors());
                assert_eq!(gap.rank.checked_value(), rank.checked_value());
                if let Some(head) = prefix.next() {
                    assert_eq!(head.endpoints, ends);
                    assert_eq!(head.rank.factors(), rank.factors());
                }
            }
        }
    }
}

#[test]
fn unrepresentable_gap_width_distinguishes_rank_one_from_active_rank() {
    const HALF: usize = 64;
    let points = (0..2 * HALF)
        .map(|i| {
            let magnitude = f64::from_bits(f64::MAX.to_bits() - (i % HALF) as u64);
            p(if i < HALF { -magnitude } else { magnitude }, 0.0)
        })
        .collect::<Vec<_>>();
    let mut tensor = TensorProduct::new(points);
    let d = direction(1.0, 0.0);
    for _ in 0..144 {
        tensor.add_index(&[0, HALF], 1).unwrap();
    }
    let middle = tensor.projection_gaps(d).nth(HALF - 1).unwrap();
    assert_eq!(middle.left_count, HALF);
    assert_eq!(middle.width, None);
    assert_eq!(middle.rank.factors(), &[1; 144]);
    assert_eq!(middle.contribution(), Some(0.0));
    assert_eq!(tensor.swept_cost(d), Some(0.0));

    for _ in 0..144 {
        tensor.add_index(&[0, HALF], 2).unwrap();
    }
    let middle = tensor.projection_gaps(d).nth(HALF - 1).unwrap();
    assert_eq!(middle.width, None);
    assert_eq!(middle.rank.checked_value(), None);
    assert_eq!(
        middle.rank.factors(),
        &[&[1; 144][..], &[2; 144][..]].concat()
    );
    assert_eq!(middle.contribution(), None);
    assert_eq!(tensor.swept_cost(d), None);
}

#[test]
fn underflowed_positive_gaps_stay_unrepresentable_after_switching() {
    let mut tensor = TensorProduct::new(
        (0..128)
            .map(|i| p(f64::from_bits(i), 0.0))
            .collect::<Vec<_>>(),
    );
    let d = direction(1.0, 10.0);
    for _ in 0..128 {
        tensor.add_index(&[0, 127], 1).unwrap();
    }
    let count = tensor
        .projection_gaps(d)
        .inspect(|gap| {
            assert_eq!(gap.width, None);
            assert_eq!(gap.rank.factors(), &[1; 128]);
            assert_eq!(gap.contribution(), Some(0.0));
        })
        .count();
    assert_eq!(count, 127);
    tensor.add_index(&[1, 126], 2).unwrap();
    assert_eq!(
        tensor.projection_gaps(d).nth(64).unwrap().contribution(),
        None
    );
}
