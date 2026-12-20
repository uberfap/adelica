use adelica::{Direction, Point, TensorProduct};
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
