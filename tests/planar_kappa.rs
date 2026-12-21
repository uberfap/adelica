use std::f64::consts::PI;
use tensor_geometry::planar_kappa::{
    KAPPA_INTERVAL_DENOMINATOR as Q, KappaInterval, KappaReferenceAnalysis, KappaReferenceError,
    KappaReferenceLimits, planar_kappa_reference,
};

fn analyze(p: &[(i32, i32)]) -> KappaReferenceAnalysis {
    planar_kappa_reference(p, KappaReferenceLimits::default()).unwrap()
}

fn contains(x: KappaInterval, numerator: u128, denominator: u128) {
    assert!(
        x.lower_units * denominator <= numerator * Q
            && numerator * Q <= x.upper_units * denominator,
        "{x:?} does not contain {numerator}/{denominator}",
    );
}

fn overlap(a: KappaInterval, b: KappaInterval) {
    assert!(a.lower_units <= b.upper_units && b.lower_units <= a.upper_units);
}

#[test]
fn hand_values_and_cut_table() {
    // All normals are in one open cell when the only event is the seam.
    let pair = analyze(&[(0, 0), (0, 7)]);
    assert_eq!(pair.angular_cells, 1);
    contains(pair.kappa, 1, 1);
    contains(pair.cuts[0].measure, 7, 1);
    contains(analyze(&[(0, 0), (3, 4)]).kappa, 1, 1);
    for n in 3..=5 {
        let line: Vec<_> = (0..n).map(|i| (i * i, 2 * i * i)).collect();
        contains(analyze(&line).kappa, (n - 1) as u128, 1);
    }
    let square = analyze(&[(0, 0), (1, 0), (1, 1), (0, 1)]);
    contains(square.kappa, 2, 1);
    assert!(square.cuts.iter().all(|c| c.minimum_distance_squared == 1));
    let tri = analyze(&[(0, 0), (3, 0), (0, 4)]);
    contains(tri.kappa, 7, 4);
    let mut hull_measure = KappaInterval::default();
    for cut in tri.cuts {
        let (measure, squared, pair) = match cut.side_mask {
            1 => (1, 9, (0, 1)),  // {A}
            5 => (2, 9, (0, 1)),  // {A,C} = complement of {B}
            3 => (3, 16, (0, 2)), // {A,B} = complement of {C}
            other => panic!("unexpected cut {other}"),
        };
        contains(cut.measure, measure, 1);
        assert_eq!(cut.minimum_distance_squared, squared);
        assert_eq!(cut.crossing_pair, pair);
        hull_measure.lower_units += cut.measure.lower_units;
        hull_measure.upper_units += cut.measure.upper_units;
    }
    contains(hull_measure, 6, 1);
}

#[test]
fn transforms_ties_and_witnesses() {
    let source = [(0, 0), (2, 0), (1, 1), (3, 1), (1, 2)];
    let base = analyze(&source);
    let translate: Vec<_> = source
        .iter()
        .map(|&(x, y)| (x + 12345, y - 67890))
        .collect();
    assert_eq!(base, analyze(&translate));
    let scaled: Vec<_> = source.iter().map(|&(x, y)| (5 * x, 5 * y)).collect();
    let rotated: Vec<_> = source
        .iter()
        .map(|&(x, y)| (3 * x - 4 * y, 4 * x + 3 * y))
        .collect();
    let reflected: Vec<_> = source.iter().map(|&(x, y)| (-x, y)).collect();
    let reversed: Vec<_> = source.iter().rev().copied().collect();
    for other in [&scaled, &rotated, &reflected, &reversed] {
        overlap(base.kappa, analyze(other).kappa);
    }
    let lattice: Vec<_> = (0..3).flat_map(|x| (0..3).map(move |y| (x, y))).collect();
    let g = analyze(&lattice);
    for c in &g.cuts {
        assert_eq!(c.minimum_distance_squared, 1);
        let (i, j) = c.crossing_pair;
        assert_ne!((c.side_mask >> i) & 1, (c.side_mask >> j) & 1);
        for ii in 0..lattice.len() {
            for jj in ii + 1..lattice.len() {
                if (c.side_mask >> ii) & 1 != (c.side_mask >> jj) & 1 {
                    let (x, y) = lattice[ii];
                    let (u, v) = lattice[jj];
                    if (x - u) * (x - u) + (y - v) * (y - v) == 1 {
                        assert!((i, j) <= (ii, jj));
                    }
                }
            }
        }
    }
}

// Numerical smoke oracle: uniform midpoint quadrature, no event grouping,
// primitive evaluation, fixed-point scaling or reference cut table.
fn quadrature(p: &[(i32, i32)]) -> f64 {
    let samples = 8192;
    let mut sum = 0.0;
    for s in 0..samples {
        let theta = PI * (f64::from(s) + 0.5) / f64::from(samples);
        let mut order: Vec<_> = p
            .iter()
            .map(|&(x, y)| {
                let (x, y) = (f64::from(x), f64::from(y));
                (x * theta.cos() + y * theta.sin(), x, y)
            })
            .collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        for j in 1..p.len() {
            let mut d = f64::INFINITY;
            for &(_, ax, ay) in &order[..j] {
                for &(_, bx, by) in &order[j..] {
                    d = d.min((ax - bx).hypot(ay - by));
                }
            }
            sum += (order[j].0 - order[j - 1].0) / d;
        }
    }
    sum * PI / (2.0 * f64::from(samples))
}

#[test]
fn agrees_with_numerical_quadrature_on_small_seeded_grids() {
    let mut rng = 0x5028_u32;
    let mut draw = || {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        (rng % 13) as i32 - 6
    };
    for n in 3..=6 {
        let mut p = Vec::new();
        while p.len() < n {
            let q = (draw(), draw());
            if !p.contains(&q) {
                p.push(q);
            }
        }
        let exact = analyze(&p).kappa;
        let v = quadrature(&p);
        assert!(exact.lower_units as f64 / Q as f64 <= v + 1e-4);
        assert!(v <= exact.upper_units as f64 / Q as f64 + 1e-4);
        assert!(exact.upper_units - exact.lower_units < Q / 10_000);
    }
}

#[test]
fn extreme_coordinates_nearly_collinear_and_resource_failures() {
    let extreme = [(i32::MIN, i32::MIN), (i32::MAX, i32::MAX)];
    contains(analyze(&extreme).kappa, 1, 1);
    let near = analyze(&[(0, 0), (1_000_000, 0), (2_000_000, 0), (1_000_000, 1)]);
    assert!(near.kappa.lower_units > 299 * Q / 100);
    assert!(near.kappa.upper_units < 301 * Q / 100);
    let limits = KappaReferenceLimits::default();
    assert_eq!(
        planar_kappa_reference(&[(0, 0)], limits),
        Err(KappaReferenceError::TooFewSites)
    );
    assert_eq!(
        planar_kappa_reference(&[(0, 0), (0, 0)], limits),
        Err(KappaReferenceError::DuplicateSites {
            first: 0,
            second: 1
        })
    );
    assert_eq!(
        planar_kappa_reference(
            &extreme,
            KappaReferenceLimits {
                max_cells: 0,
                ..limits
            }
        ),
        Err(KappaReferenceError::BudgetExhausted {
            stage: "angular cells"
        })
    );
    assert!(matches!(
        planar_kappa_reference(
            &extreme,
            KappaReferenceLimits {
                max_work: 3,
                ..limits
            }
        ),
        Err(KappaReferenceError::BudgetExhausted { .. })
    ));
    assert_eq!(
        planar_kappa_reference(
            &extreme,
            KappaReferenceLimits {
                max_sites: 1,
                ..limits
            }
        ),
        Err(KappaReferenceError::BudgetExhausted { stage: "sites" })
    );
}
