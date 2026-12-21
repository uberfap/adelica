use tensor_geometry::{Point, TensorProduct, product_cost};

fn point(x: f64) -> Point {
    Point::new(x, 0.).unwrap()
}

#[test]
fn small_wires_count_in_both_orders() {
    // At 2^53 a single extra unit rounds away, but 4096 units are exact.
    let large = 2_f64.powi(53);
    let points = [point(0.), point(1.), point(large)];
    let long = [points[0], points[2]];
    let short = [points[0], points[1]];
    let expected = Some(large + 4096.);
    for large_at in [0, 2048, 4096] {
        let mut tensor = TensorProduct::new(points);
        let mut factors = Vec::new();
        for i in 0..=4096 {
            let (id, edge) = if i == large_at {
                (2, &long)
            } else {
                (1, &short)
            };
            tensor.add_index(&[0, id], 2).unwrap();
            factors.push((&edge[..], 2));
        }
        assert_eq!(product_cost(factors), expected);
        assert_eq!(tensor.geometric_cost(), expected);
    }
}

#[test]
fn accumulated_roundoff_can_carry_past_the_finite_range() {
    let points = [point(0.), point(f64::MAX), point(2_f64.powi(968))];
    let mut tensor = TensorProduct::new(points);
    tensor.add_index(&[0, 1], 2).unwrap();
    let extra = [points[0], points[2]];
    for _ in 0..8 {
        tensor.add_index(&[0, 2], 2).unwrap();
    }
    let factors = std::iter::once((&points[..2], 2)).chain(std::iter::repeat_n((&extra[..], 2), 8));
    assert_eq!(tensor.geometric_cost(), None);
    assert_eq!(product_cost(factors), None);
}
