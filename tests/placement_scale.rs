use tensor_geometry::{Point, TensorProduct, diameter, semiperimeter};

fn p(x: f64, y: f64) -> Point {
    Point::new(x, y).unwrap()
}

#[test]
fn empty_singleton_and_collinear_placements() {
    assert_eq!(diameter(&[]), None);
    assert_eq!(diameter(&[p(1., 2.)]), Some(0.));
    assert_eq!(diameter(&[p(0., -0.), p(-0., 0.)]), Some(0.));
    let sites = [p(3., 4.), p(0., 0.), p(1.5, 2.), p(3., 4.)];
    assert_eq!(diameter(&sites), Some(5.));
    assert_eq!(diameter(&sites), semiperimeter(&sites));
}

#[test]
fn placement_uses_all_sites_not_just_active_supports() {
    let mut tensor = TensorProduct::new([p(0., 0.), p(3., 0.), p(3., 4.), p(0., 4.)]);
    assert_eq!(tensor.placement_diameter(), Some(5.));
    tensor.add_index(&[0, 1], 2).unwrap();
    assert_eq!(tensor.geometric_cost(), Some(3.));
    assert_eq!(tensor.placement_diameter(), Some(5.));
    assert_eq!(TensorProduct::new([]).placement_diameter(), None);
}

#[test]
fn floating_point_range_edges() {
    let tiny = f64::from_bits(1);
    assert_eq!(diameter(&[p(0., 0.), p(tiny, 0.)]), Some(tiny));
    assert_eq!(diameter(&[p(0., 0.), p(f64::MAX, 0.)]), Some(f64::MAX));
    assert_eq!(diameter(&[p(-f64::MAX, 0.), p(f64::MAX, 0.)]), None);
    assert_eq!(diameter(&[p(0., 0.), p(f64::MAX, f64::MAX)]), None);

    let s = 0.625 * f64::MAX;
    let square = [p(0., 0.), p(s, 0.), p(s, s), p(0., s)];
    let d = diameter(&square).unwrap();
    // Normalize before testing the relative error, to stay away from overflow.
    assert!((d / s - 2_f64.sqrt()).abs() <= 4.0 * f64::EPSILON);
    assert_eq!(semiperimeter(&square), None);
}

#[test]
fn agrees_with_integer_all_pairs_on_every_grid_subset() {
    for mask in 1..512 {
        let grid: Vec<_> = (0_i32..9)
            .rev()
            .filter(|&i| mask & (1 << i) != 0)
            .map(|i| (i / 3, i % 3))
            .collect();
        let sites: Vec<_> = grid
            .iter()
            .map(|&(x, y)| p(f64::from(x), f64::from(y)))
            .collect();
        let mut squared = 0;
        for &(x, y) in &grid {
            for &(u, v) in &grid {
                squared = squared.max((x - u).pow(2) + (y - v).pow(2));
            }
        }
        let expected = f64::from(squared).sqrt();
        let actual = diameter(&sites).unwrap();
        assert!(
            (actual - expected).abs() <= 4.0 * f64::EPSILON,
            "mask {mask}: expected {expected}, got {actual}",
        );
    }
}
