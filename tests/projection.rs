use tensor_geometry::{Direction, Point, TensorProduct};
fn p(x: f64, y: f64) -> Point {
    Point::new(x, y).unwrap()
}
fn dir(x: f64, y: f64) -> Direction {
    Direction::new(x, y).unwrap()
}
fn wire(a: Point, b: Point) -> TensorProduct {
    let mut t = TensorProduct::new([a, b]);
    t.add_index(&[0, 1], 2).unwrap();
    t
}

#[test]
fn normalization_covers_the_finite_range() {
    for (x, y) in [(0., -0.), (f64::NAN, 1.), (1., f64::INFINITY)] {
        assert!(Direction::new(x, y).is_none());
    }
    let t = wire(p(0., 0.), p(3., 4.));
    for d in [f64::MAX, 1., -7., f64::from_bits(1)] {
        assert_eq!(t.directional_cost(dir(d, 0.)), Some(3.));
        assert_eq!(t.directional_cost(dir(0., d)), Some(4.));
        assert!((t.directional_cost(dir(d, d)).unwrap() - 7. / 2_f64.sqrt()).abs() < 1e-14);
    }
}

#[test]
fn extreme_offset_and_cancellation() {
    let big = f64::MAX;
    let t = wire(p(big, 1.), p(big, 2.));
    assert!((t.directional_cost(dir(1., 1.)).unwrap() - 1. / 2_f64.sqrt()).abs() < 1e-15);
    let t = wire(p(big, big), p(-big, -big));
    assert_eq!(t.directional_cost(dir(1., -1.)), Some(0.));
    assert_eq!(t.directional_cost(dir(1., 0.)), None);
    let tiny = f64::from_bits(1);
    assert_eq!(
        wire(p(0., 0.), p(tiny, 0.)).directional_cost(dir(1., 10.)),
        None
    );
}

fn triangle() -> TensorProduct {
    let mut t = TensorProduct::new([p(0., 0.), p(3., 0.), p(0., 4.)]);
    t.add_index(&[0, 1, 2], 2).unwrap();
    t.add_index(&[0, 1], 4).unwrap();
    t
}

#[test]
fn triangle_has_the_expected_gaps_and_integral() {
    let t = triangle();
    for (d, cost, rank, left) in [
        (dir(1., 0.), 9., 8, 2),
        (dir(0., 1.), 4., 2, 2),
        (dir(-1., 0.), 9., 8, 1),
    ] {
        assert_eq!(t.directional_cost(d), Some(cost));
        assert_eq!(t.swept_cost(d), Some(cost));
        let gaps: Vec<_> = t.projection_gaps(d).collect();
        assert_eq!(gaps.len(), 1);
        assert_eq!(gaps[0].rank.checked_value(), Some(rank));
        assert_eq!(gaps[0].left_count, left);
    }
    assert_eq!(t.midpoint_cost(0), None);
    for steps in [1, 8, 64, 1024, 4096] {
        let error = (t.midpoint_cost(steps).unwrap() - 12.).abs();
        assert!(error <= 12. * std::f64::consts::PI.powi(2) / (8. * steps as f64) + 1e-12);
    }
}

#[test]
fn exact_ties_and_rank_overflow() {
    let mut t = TensorProduct::new([p(0., 0.), p(3., -2.), p(0., 0.), p(1., 0.)]);
    for _ in 0..150 {
        t.add_index(&[0, 3], 2).unwrap();
    }
    let d = dir(2., 3.);
    let gaps: Vec<_> = t.projection_gaps(d).collect();
    assert_eq!(gaps.len(), 1);
    assert_eq!(gaps[0].endpoints, (2, 3));
    assert_eq!(gaps[0].left_count, 3);
    assert_eq!(gaps[0].rank.checked_value(), None);
    assert_eq!(gaps[0].rank.factors(), &[2; 150]);
    assert!((t.swept_cost(d).unwrap() - 300. / 13_f64.sqrt()).abs() < 1e-12);
}

#[test]
fn zero_cost_and_unrepresentable_spans() {
    let d = dir(1., 0.);
    for points in [vec![], vec![p(1., 1.)], vec![p(2., 0.), p(2., 1.)]] {
        let t = TensorProduct::new(points);
        assert_eq!(t.projection_gaps(d).count(), 0);
        assert_eq!(t.swept_cost(d), Some(0.));
        assert_eq!(t.midpoint_cost(3), Some(0.));
    }
    let mut t = TensorProduct::new([p(f64::MAX, 0.), p(-f64::MAX, 0.)]);
    t.add_index(&[0, 1], 1).unwrap();
    t.add_index(&[0], 3).unwrap();
    assert_eq!(t.swept_cost(d), Some(0.));
    t.add_index(&[0, 1], 2).unwrap();
    assert_eq!(t.swept_cost(d), None);
    assert_eq!(t.directional_cost(d), None);
}

#[test]
fn generated_integer_width_oracle() {
    // Project with integer arithmetic. Power-of-two cardinalities make the
    // weighted numerator exact. Only the final normalization needs rounding.
    let mut seed = 42u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 32) as i64
    };
    for _ in 0..300 {
        let xy: Vec<_> = (0..8)
            .map(|_| (next() % 21 - 10, next() % 21 - 10))
            .collect();
        let (x, y) = (next() % 13 + 1, next() % 25 - 12);
        let mut indices = Vec::new();
        let mut numerator = 0;
        for _ in 0..10 {
            let mask = 1 + next() % 255;
            let ids: Vec<usize> = (0..8).filter(|i| mask & (1 << i) != 0).collect();
            let bits = next() % 10;
            let projections = ids.iter().map(|&i| xy[i].0 * x + xy[i].1 * y);
            numerator += (projections.clone().max().unwrap() - projections.min().unwrap()) * bits;
            indices.push((ids, 1u32 << bits));
        }
        for (shift, s) in [(0., 1.), (2_f64.powi(48), 4.)] {
            let points = xy
                .iter()
                .map(|&(a, b)| p(a as f64 * s + shift, b as f64 * s - shift))
                .collect::<Vec<_>>();
            let mut t = TensorProduct::new(points);
            for (ids, d) in &indices {
                t.add_index(ids, *d).unwrap();
            }
            let expected = numerator as f64 * s / ((x * x + y * y) as f64).sqrt();
            for k in [1., -3.] {
                let d = dir(x as f64 * k, y as f64 * k);
                for actual in [t.directional_cost(d), t.swept_cost(d)] {
                    assert!((actual.unwrap() - expected).abs() <= 1e-12 * expected.max(1.));
                }
            }
        }
    }
}
