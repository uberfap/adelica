use tensor_geometry::{Point, TensorProduct, placement_transport_cost};

fn p(x: f64, y: f64) -> Point {
    Point::new(x, y).unwrap()
}

#[test]
fn explicit_moves_use_euclidean_distance_and_leg_dimension() {
    let a = p(0., 0.);
    let b = p(3., 4.);
    let c = p(0., 3.);
    assert_eq!(
        placement_transport_cost([(a, b, 4), (a, c, 8), (a, a, u32::MAX)]),
        Some(19.),
    );
    assert_eq!(placement_transport_cost([(b, a, 4), (c, a, 8)]), Some(19.),);
    assert_eq!(placement_transport_cost([]), Some(0.));
}

#[test]
fn invalid_dimensions_and_overflow_are_not_silent() {
    let a = p(-f64::MAX, 0.);
    let b = p(f64::MAX, 0.);
    let o = p(0., 0.);
    assert_eq!(placement_transport_cost([(a, a, 0)]), None);
    assert_eq!(placement_transport_cost([(a, b, 1)]), Some(0.));
    assert_eq!(placement_transport_cost([(a, b, 2)]), None); // distance
    assert_eq!(placement_transport_cost([(o, b, 4)]), None); // one weighted move
    assert_eq!(placement_transport_cost([(o, b, 2), (a, o, 2)]), None); // sum
    let tiny = p(f64::from_bits(1), 0.);
    assert_eq!(
        placement_transport_cost([(o, tiny, 4)]),
        Some(f64::from_bits(2)),
    );
}

#[test]
fn tensor_transport_uses_site_ids_and_incident_dimensions() {
    let source = [p(0., 0.), p(0., 0.), p(-f64::MAX, 0.)];
    let destination = [p(3., 4.), p(0., 3.), p(f64::MAX, 0.)];
    let mut t = TensorProduct::new(source);
    t.add_index(&[0, 1], 4).unwrap();
    t.add_index(&[0], 8).unwrap();
    t.add_index(&[2], 1).unwrap();
    assert_eq!(t.transport_cost_to(&destination), Some(31.));
    assert_eq!(t.transport_cost_to(&source), Some(0.));
    assert_eq!(t.transport_cost_to(&destination[..2]), None);
    assert_eq!(TensorProduct::new([]).transport_cost_to(&[]), Some(0.));
}

#[test]
fn product_of_dimensions_need_not_fit_in_an_integer() {
    let mut t = TensorProduct::new([p(0., 0.)]);
    for _ in 0..16 {
        t.add_index(&[0], 1 << 30).unwrap();
    }
    assert_eq!(t.transport_cost_to(&[p(1., 0.)]), Some(480.));
}

#[test]
fn geometric_cost_change_is_bounded_for_diagonal_products() {
    let source = [p(0., 0.), p(3., 0.), p(0., 4.), p(1., 1.)];
    let alternatives = [p(-2., 2.), p(6., 0.), p(1., -4.), p(-2., 2.)];
    let mut original = TensorProduct::new(source);
    let indices: [(&[usize], u32); 4] = [(&[0, 1, 2], 2), (&[0, 3], 3), (&[1, 2], 8), (&[1], 4)];
    for (sites, d) in indices {
        original.add_index(sites, d).unwrap();
    }
    for mask in 0u32..16 {
        let destination = std::array::from_fn::<_, 4, _>(|i| {
            if mask & (1 << i) == 0 {
                source[i]
            } else {
                alternatives[i]
            }
        });
        let mut moved = TensorProduct::new(destination);
        for (sites, d) in indices {
            moved.add_index(sites, d).unwrap();
        }
        let change = (original.geometric_cost().unwrap() - moved.geometric_cost().unwrap()).abs();
        let bound = original.transport_cost_to(&destination).unwrap();
        assert!(change <= bound + 1e-12, "mask {mask}: {change} > {bound}");
    }
}
