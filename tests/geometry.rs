use tensor_geometry::{Point, convex_hull, product_cost, semiperimeter, site_cost};

fn p(x: f64, y: f64) -> Point {
    Point::new(x, y).unwrap()
}

#[test]
fn rectangle_ignores_duplicates_edge_and_interior_sites() {
    let points = [
        p(3., 4.),
        p(0., 0.),
        p(3., 0.),
        p(0., 4.),
        p(1., 1.),
        p(2., 0.),
        p(0., 0.),
    ];
    assert_eq!(
        convex_hull(&points),
        [points[1], points[2], points[0], points[3]]
    );
    assert_eq!(site_cost(&points, 4), Some(14.));
    let shifted = points.map(|point| {
        let (x, y) = point.coordinates();
        p(x - 1024., y + 4096.)
    });
    assert_eq!(semiperimeter(&shifted), Some(7.));
}

#[test]
fn triangle_wire_and_product() {
    let triangle = [p(0., 0.), p(1., 0.), p(0.5, 3_f64.sqrt() / 2.)];
    let wire = [p(0., 0.), p(3., 4.), p(1.5, 2.)];
    assert!((site_cost(&triangle, 2).unwrap() - 1.5).abs() < 1e-14);
    assert_eq!(site_cost(&wire, 8), Some(15.));
    assert!((product_cost([(&triangle[..], 2), (&wire[..], 8)]).unwrap() - 16.5).abs() < 1e-13);
    assert_eq!(product_cost([]), Some(0.));
    assert_eq!(product_cost([(&wire[..], 2), (&triangle[..], 0)]), None);
}

#[test]
fn invalid_and_degenerate_cases() {
    let origin = p(0., 0.);
    assert_eq!(site_cost(&[], 1), None);
    assert_eq!(semiperimeter(&[]), None);
    assert_eq!(site_cost(&[origin], 0), None);
    assert_eq!(site_cost(&[origin, origin], 32), Some(0.));
    let huge = [p(-f64::MAX, 0.), p(f64::MAX, 0.)];
    assert_eq!(site_cost(&huge, 1), Some(0.));
    assert_eq!(site_cost(&huge, 2), None);
    let wire = [origin, huge[1]];
    assert_eq!(site_cost(&wire, 4), None);
    assert_eq!(product_cost([(&wire[..], 2), (&wire[..], 2)]), None);
}

#[test]
fn square_near_range_limits() {
    for s in [f64::from_bits(1), f64::MAX / 2.] {
        let square = [p(0., 0.), p(s, 0.), p(s, s), p(0., s)];
        assert_eq!(semiperimeter(&square), Some(2. * s));
    }
}

// Independent supporting-line test. Each directed edge must have every
// other site on its left or on the segment. Grid arithmetic is exact.
#[test]
fn every_subset_of_three_by_three_grid() {
    for mask in 0..512 {
        let sites: Vec<_> = (0..9)
            .filter(|i| mask & (1 << i) != 0)
            .map(|i| p((i % 3) as f64, (i / 3) as f64))
            .collect();
        if sites.len() < 2 {
            continue;
        }
        let mut edges = Vec::new();
        for &a in &sites {
            for &b in &sites {
                if a == b {
                    continue;
                }
                let (x, y) = a.coordinates();
                let (u, v) = b.coordinates();
                if sites.iter().all(|q| {
                    let (i, j) = q.coordinates();
                    let cross = (u - x) * (j - y) - (v - y) * (i - x);
                    cross > 0. || (cross == 0. && (i - x) * (i - u) + (j - y) * (j - v) <= 0.)
                }) {
                    edges.push((a, b));
                }
            }
        }
        let hull = convex_hull(&sites);
        assert_eq!(hull.len(), edges.len(), "mask {mask}");
        for (i, &a) in hull.iter().enumerate() {
            assert!(
                edges.contains(&(a, hull[(i + 1) % hull.len()])),
                "mask {mask}"
            );
        }
    }
}
