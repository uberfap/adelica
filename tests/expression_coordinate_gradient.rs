use tensor_geometry::Point;
use tensor_geometry::expression::{
    Arena, BlockTerm, CircuitError, CoordinateSensitivityError, NodeId, Op, PlacementId,
    SensitivityError,
};
use std::num::{NonZeroU32, NonZeroU128};

fn points(xs: &[(f64, f64)]) -> Vec<Point> {
    xs.iter().map(|&(x, y)| Point::new(x, y).unwrap()).collect()
}

fn placement(arena: &mut Arena, labels: &[usize]) -> PlacementId {
    let labels: Vec<_> = labels.iter().map(|&i| arena.site(i).unwrap()).collect();
    arena.placement(&labels).unwrap()
}

fn diagonal(arena: &mut Arena, p: PlacementId, d: u32) -> NodeId {
    arena
        .push(
            p,
            Op::Diagonal {
                cardinality: NonZeroU32::new(d).unwrap(),
            },
        )
        .unwrap()
}

fn term(child: NodeId, n: u128) -> BlockTerm {
    BlockTerm {
        child,
        copies: NonZeroU128::new(n).unwrap(),
    }
}

fn close(got: f64, expected: f64, tolerance: f64) {
    assert!(
        (got - expected).abs() <= tolerance,
        "{got:.18e} vs {expected:.18e} (absolute tolerance {tolerance:.1e})"
    );
}

fn close_vectors(got: &[(f64, f64)], want: &[(f64, f64)], tol: f64) {
    assert_eq!(got.len(), want.len());
    for (&(x, y), &(u, v)) in got.iter().zip(want) {
        close(x, u, tol);
        close(y, v, tol);
    }
}

fn single_scale(xs: &[(f64, f64)], labels: &[usize]) -> (f64, Vec<(f64, f64)>) {
    let mut arena = Arena::new(points(xs)).unwrap();
    let placement = placement(&mut arena, labels);
    let root = diagonal(&mut arena, placement, 2);
    let plan = arena.plan(&[root]).unwrap();
    let snapshot = plan.sensitivity().unwrap();
    (
        snapshot.height(root).unwrap(),
        snapshot
            .coordinate_gradient(root)
            .unwrap()
            .components()
            .to_vec(),
    )
}

fn balance(xs: &[(f64, f64)], gradient: &[(f64, f64)], h: f64, tol: f64) {
    let (mut fx, mut fy, mut torque, mut euler) = (0., 0., 0., 0.);
    for (&(x, y), &(u, v)) in xs.iter().zip(gradient) {
        fx += u;
        fy += v;
        torque += x * v - y * u;
        euler += x * u + y * v;
    }
    close(fx, 0., tol);
    close(fy, 0., tol);
    close(torque, 0., tol);
    close(euler, h, tol);
}

#[test]
fn polygon_interior_boundary_and_unrelated_labels_have_zero_force() {
    // Triangle, strict interior label, edge interior label, excluded site.
    let xs = [(0., 0.), (3., 0.), (0., 4.), (1., 1.), (1., 0.), (20., 20.)];
    let support = [0, 1, 2, 3, 4];
    let (h, g) = single_scale(&xs, &support);
    assert_eq!(h, 6.);
    let want = [
        (-0.5, -0.5),
        (0.8, -0.4),
        (-0.3, 0.9),
        (0., 0.),
        (0., 0.),
        (0., 0.),
    ];
    close_vectors(&g, &want, 2e-15);
    balance(&xs, &g, h, 2e-15);

    let shifted = xs.map(|(x, y)| (x - 12., y + 7.));
    close_vectors(&single_scale(&shifted, &support).1, &g, 2e-15);
    let rotated = xs.map(|(x, y)| (-y, x));
    let rotated_g: Vec<_> = g.iter().map(|&(x, y)| (-y, x)).collect();
    close_vectors(&single_scale(&rotated, &support).1, &rotated_g, 2e-15);
}

const VELOCITIES: [(f64, f64); 3] = [(1., 2.), (-3., 4.), (3., -1.)];
const STEP: f64 = 1. / 1_048_576.;

fn moved(xs: [(f64, f64); 3], step: f64) -> [(f64, f64); 3] {
    std::array::from_fn(|i| {
        (
            xs[i].0 + step * VELOCITIES[i].0,
            xs[i].1 + step * VELOCITIES[i].1,
        )
    })
}

fn predicted(gradient: &[(f64, f64)]) -> f64 {
    gradient
        .iter()
        .zip(VELOCITIES)
        .map(|(&(x, y), (dx, dy))| x * dx + y * dy)
        .sum()
}

#[test]
fn a_collinear_triple_has_only_endpoint_derivatives_on_both_sides() {
    let xs = [(0., 0.), (2., 0.), (5., 0.)];
    let labels = [2, 0, 1];
    let (h, g) = single_scale(&xs, &labels);
    assert_eq!(h, 5.);
    assert_eq!(g, [(-1., 0.), (0., 0.), (1., 0.)]);
    assert_eq!(predicted(&g), 2.);
    let fore = (single_scale(&moved(xs, STEP), &labels).0 - h) / STEP;
    let back = (h - single_scale(&moved(xs, -STEP), &labels).0) / STEP;
    // Independent 100-digit direct triangular perimeter differences;
    // these steps move the middle label onto opposite sides of the hull.
    close(fore, 2.000_002_892_809_049, 1e-9);
    close(back, 1.999_997_107_184_863, 1e-9);
    close(predicted(&g), 1.999_999_999_996_956_2, 4e-12);
}

fn nested(xs: &[(f64, f64)]) -> (Arena, NodeId) {
    let mut arena = Arena::new(points(xs)).unwrap();
    let ab = placement(&mut arena, &[0, 1]);
    let ac = placement(&mut arena, &[0, 2]);
    let abc = placement(&mut arena, &[0, 1, 2]);
    let a = diagonal(&mut arena, ab, 2);
    let b = diagonal(&mut arena, ac, 2);
    let a = arena.push(abc, Op::Lift { child: a }).unwrap();
    let b = arena.push(abc, Op::Lift { child: b }).unwrap();
    let block = arena
        .push(
            abc,
            Op::BlockSum {
                terms: vec![term(a, 2), term(b, 3)],
            },
        )
        .unwrap();
    let power = arena
        .push(
            abc,
            Op::Power {
                child: block,
                copies: NonZeroU128::new(6).unwrap(),
            },
        )
        .unwrap();
    let root = arena
        .push(
            abc,
            Op::Product {
                children: vec![block, power],
            },
        )
        .unwrap();
    (arena, root)
}

#[test]
fn nested_counted_gradient_matches_decimal_and_covariance_identities() {
    let xs = [(0., 0.), (3., 0.), (0., 4.)];
    let (arena, root) = nested(&xs);
    let plan = arena.plan(&[root]).unwrap();
    let snapshot = plan.sensitivity().unwrap();
    let g = snapshot.coordinate_gradient(root).unwrap();
    let h = snapshot.height(root).unwrap();
    balance(&xs, g.components(), h, 7e-13);
    close(predicted(g.components()), -142.142_792_713_560_8, 2e-9);
    let (plus, pr) = nested(&moved(xs, STEP));
    let (minus, mr) = nested(&moved(xs, -STEP));
    close(
        (plus.evaluate(pr).unwrap() - h) / STEP,
        -142.142_776_976_411_7,
        6e-8,
    );
    close(
        (h - minus.evaluate(mr).unwrap()) / STEP,
        -142.142_808_450_709_9,
        6e-8,
    );
    let rotated = xs.map(|(x, y)| (-y + 5., x - 2.));
    let (rotated, rr) = nested(&rotated);
    let rp = rotated.plan(&[rr]).unwrap();
    let rs = rp.sensitivity().unwrap();
    let rg = rs.coordinate_gradient(rr).unwrap();
    let expected: Vec<_> = g.components().iter().map(|&(x, y)| (-y, x)).collect();
    close_vectors(rg.components(), &expected, 5e-14);
    assert_eq!(rg.site(arena.site(0).unwrap()), None);
    assert_eq!(g.site(arena.site(1).unwrap()), Some(g.components()[1]));
    assert!(matches!(snapshot.coordinate_gradient(rr),
        Err(CoordinateSensitivityError::Sensitivity(SensitivityError::OutsidePlan(id))) if id==rr));
}

#[test]
fn singleton_counted_block_stays_constant_and_ordinary_scalar_rejection_remains() {
    let mut a = Arena::new(points(&[(0., 0.), (3., 4.), (9., 9.)])).unwrap();
    let p = placement(&mut a, &[0]);
    let q = placement(&mut a, &[0, 1]);
    let constant_child = diagonal(&mut a, p, 17);
    let constant = a
        .push(
            p,
            Op::BlockSum {
                terms: vec![term(constant_child, u128::MAX)],
            },
        )
        .unwrap();
    let wire = diagonal(&mut a, q, 2);
    let root = a
        .push(
            q,
            Op::Product {
                children: vec![constant, wire],
            },
        )
        .unwrap();
    let plan = a.plan(&[root, constant]).unwrap();
    let s = plan.sensitivity().unwrap();
    assert!(
        matches!(s.scalar_adjoints(root),Err(SensitivityError::ZeroScaleBlock(id)) if id == constant)
    );
    assert_eq!(
        s.coordinate_gradient(constant).unwrap().components(),
        [(0., 0.); 3]
    );
    close_vectors(
        s.coordinate_gradient(root).unwrap().components(),
        &[(-0.6, -0.8), (0.6, 0.8), (0., 0.)],
        2e-15,
    );
    assert!(matches!(
        Arena::new(points(&[(0., 0.), (-0., 0.)])),
        Err(CircuitError::CoincidentSites { .. })
    ));
}

#[test]
fn subnormal_edges_have_normalized_directions() {
    let t = f64::from_bits(1);
    let (_, gradient) = single_scale(&[(0., 0.), (t, t)], &[0, 1]);
    let inv = std::f64::consts::FRAC_1_SQRT_2;
    close_vectors(&gradient, &[(-inv, -inv), (inv, inv)], 2e-15);
}

#[test]
fn finite_height_can_have_an_unrepresentable_coordinate_gradient() {
    let mut a = Arena::new(points(&[(0., 0.), (f64::MIN_POSITIVE, 0.)])).unwrap();
    let p = placement(&mut a, &[0, 1]);
    let mut root = diagonal(&mut a, p, 2);
    for _ in 0..9 {
        root = a
            .push(
                p,
                Op::Power {
                    child: root,
                    copies: NonZeroU128::MAX,
                },
            )
            .unwrap();
    }
    let plan = a.plan(&[root]).unwrap();
    let s = plan.sensitivity().unwrap();
    assert!(s.height(root).unwrap().is_finite());
    assert!(matches!(s.coordinate_gradient(root),
        Err(CoordinateSensitivityError::Unrepresentable { site }) if site == a.site(0).unwrap()));
}

fn amplified(xs: &[(f64, f64)]) -> (f64, Vec<(f64, f64)>) {
    let mut arena = Arena::new(points(xs)).unwrap();
    let support: Vec<_> = (0..xs.len()).collect();
    let p = placement(&mut arena, &support);
    let leaf = diagonal(&mut arena, p, 2);
    let root = arena
        .push(
            p,
            Op::Power {
                child: leaf,
                copies: NonZeroU128::new(1 << 127).unwrap(),
            },
        )
        .unwrap();
    let plan = arena.plan(&[root]).unwrap();
    let s = plan.sensitivity().unwrap();
    (
        s.height(root).unwrap(),
        s.coordinate_gradient(root).unwrap().components().to_vec(),
    )
}

#[test]
fn scalar_power_restores_a_coordinate_component_below_the_subnormal_range() {
    // Independent exact-scale control: in real arithmetic y ≈ 2^-947 / 10.
    // The full 100-digit Decimal expression is generated by the oracle.
    let tiny = f64::from_bits(1);
    let (height, gradient) = amplified(&[(0., 0.), (10., tiny)]);
    let want = 8.406_091_369_059_075e-287;
    assert!(height.is_finite() && gradient[1].1.is_normal());
    close(gradient[0].1 / want, -1., 5e-13);
    close(gradient[1].1 / want, 1., 5e-13);
    close(gradient[1].0 / 2_f64.powi(127), 1., 3e-15);
}

#[test]
fn polygon_half_sum_keeps_tiny_opposing_components_until_after_weighting() {
    let tiny = f64::from_bits(1);
    let (_, gradient) = amplified(&[(0., 0.), (10., tiny), (20., 3. * tiny)]);
    // The middle vertex combines opposite y contributions before halving.
    // The Decimal oracle returns -2^-947 / 20 to displayed precision.
    let want = -4.203_045_684_529_537_5e-287;
    assert!(gradient[1].1.is_normal());
    close(gradient[1].1 / want, 1., 5e-13);
    close(
        (gradient[0].1 + gradient[1].1 + gradient[2].1) / want,
        0.,
        1e-12,
    );
}
