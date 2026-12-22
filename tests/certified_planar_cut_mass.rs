use tensor_geometry::Point;
use tensor_geometry::certified_costs::{Enclosure, EnclosureError};
use tensor_geometry::planar_cuts::{
    PlanarCutError, PlanarCutSeparation, certified_planar_cut_mass,
};

fn p(x: f64, y: f64) -> Point {
    Point::new(x, y).unwrap()
}

fn rectangles(gap: f64) -> Vec<Point> {
    let mut sites = vec![p(0.0, 0.0), p(1.0, 0.0), p(1.0, 1.0), p(0.0, 1.0)];
    sites.extend([
        p(1.0 + gap, 0.0),
        p(2.0 + gap, 0.0),
        p(2.0 + gap, 1.0),
        p(1.0 + gap, 1.0),
    ]);
    sites
}

const SIDES: [bool; 8] = [false, false, false, false, true, true, true, true];

#[test]
fn separated_rectangles_and_exact_zero_support() {
    let result = certified_planar_cut_mass(&rectangles(2.0), &SIDES, 16).unwrap();
    assert_eq!(result.separation, PlanarCutSeparation::Strict);
    let bounds = result.mass.unwrap();
    // Difference hull's visible edge has length 2, replaced by two sqrt(5)
    // edges. Check against a narrow independent decimal bracket of sqrt(5)-1.
    assert!(bounds.lower() <= 1.236_067_977_499_789_8);
    assert!(bounds.upper() >= 1.236_067_977_499_789_6);
    assert!(bounds.upper() - bounds.lower() <= 4.0 * f64::EPSILON);
    let reversed = SIDES.map(|x| !x);
    assert_eq!(
        certified_planar_cut_mass(&rectangles(2.0), &reversed, 16).unwrap(),
        result,
    );
    for (gap, expected) in [
        (0.0, PlanarCutSeparation::ZeroBoundary),
        (-0.5, PlanarCutSeparation::ZeroInterior),
    ] {
        let result = certified_planar_cut_mass(&rectangles(gap), &SIDES, 16).unwrap();
        assert_eq!(result.separation, expected);
        assert_eq!(result.mass, Enclosure::exact(0.0));
    }
}

#[test]
fn degenerate_segments_duplicates_and_limits() {
    let a = p(-f64::MAX, 0.0);
    let b = p(f64::MAX, 0.0);
    let sites = [a, p(0.0, 0.0), p(1.0, 0.0), b, a, b];
    let side = [false, false, true, true, false, true];
    let result = certified_planar_cut_mass(&sites, &side, 4).unwrap();
    assert_eq!(result.separation, PlanarCutSeparation::Strict);
    assert_eq!(result.mass, Enclosure::exact(1.0));
    assert_eq!(
        certified_planar_cut_mass(&sites, &side, 3),
        Err(PlanarCutError::DifferenceBudget)
    );
    assert_eq!(
        certified_planar_cut_mass(&sites, &[true; 6], 4),
        Err(PlanarCutError::TrivialPartition)
    );
    assert_eq!(
        certified_planar_cut_mass(&sites, &[true; 1], 4),
        Err(PlanarCutError::PartitionLength {
            expected: 6,
            actual: 1
        })
    );
}

#[test]
fn tiny_strict_cut_and_overflow_are_not_zero_mass() {
    let unit = f64::from_bits(1);
    let tiny = [p(0.0, 0.0), p(0.0, 0.0), p(unit, 0.0), p(unit, 0.0)];
    let side = [false, false, true, true];
    let result = certified_planar_cut_mass(&tiny, &side, 1).unwrap();
    assert_eq!(result.separation, PlanarCutSeparation::Strict);
    assert_eq!(result.mass, Enclosure::exact(unit));
    let huge = [
        p(-f64::MAX, 0.0),
        p(-f64::MAX, 0.0),
        p(f64::MAX, 0.0),
        p(f64::MAX, 0.0),
    ];
    let result = certified_planar_cut_mass(&huge, &side, 1).unwrap();
    assert_eq!(result.separation, PlanarCutSeparation::Strict);
    assert_eq!(result.mass, Err(EnclosureError::Unrepresentable));
}

#[test]
fn outward_limits_keep_exact_support_when_lower_is_zero_or_upper_is_unresolved() {
    let a = p(f64::from_bits(1), -1.0);
    let b = p(f64::from_bits(1), 1.0);
    let origin = p(0.0, 0.0);
    let side = [false, false, true, true];
    let near = certified_planar_cut_mass(&[a, b, origin, origin], &side, 2).unwrap();
    assert_eq!(near.separation, PlanarCutSeparation::Strict);
    let bounds = near.mass.unwrap();
    assert_eq!(bounds.lower(), 0.0);
    assert!(bounds.upper() > 0.0 && bounds.upper() < 1e-18);

    let far = p(f64::MAX, 1.0);
    let uncertain = certified_planar_cut_mass(&[far, far, origin, origin], &side, 1).unwrap();
    assert_eq!(uncertain.separation, PlanarCutSeparation::Strict);
    assert_eq!(uncertain.mass, Err(EnclosureError::UnresolvedUpperBound));
}

#[test]
fn finite_mass_even_when_replaced_edges_exceed_binary64() {
    let m = f64::MAX;
    let sites = [p(0.0, -m), p(0.0, m), p(m / 4.0, -m), p(m / 4.0, m)];
    // D is a segment whose length is 4m. The two origin edges each
    // have length m*sqrt(4+1/16). The true mass is m/(16*(sqrt(4+1/16)+2)).
    let result = certified_planar_cut_mass(&sites, &[false, false, true, true], 4).unwrap();
    assert_eq!(result.separation, PlanarCutSeparation::Strict);
    let bounds = result.mass.unwrap();
    assert!(bounds.lower() > m / 65.0);
    assert!(bounds.upper() < m / 64.0);
    assert!(bounds.upper() - bounds.lower() <= m * 1.0e-16);
}

type P = (i64, i64);

fn cross(a: P, b: P, c: P) -> i64 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

fn norm2(a: P, b: P) -> u128 {
    let x = a.0.abs_diff(b.0);
    let y = a.1.abs_diff(b.1);
    u128::from(x * x + y * y)
}

// Independent gift-wrap hull of all point differences, not of side-hull
// vertices. Recompute the entire hull after inserting the origin, without
// sharing the production visible-chain computation.
fn gift_wrap(points: &[P]) -> Vec<P> {
    let first = *points.iter().min().unwrap();
    let mut hull = Vec::new();
    let mut a = first;
    loop {
        hull.push(a);
        let Some(mut b) = points.iter().copied().find(|&q| q != a) else {
            return hull;
        };
        for &c in points {
            let turn = cross(a, b, c);
            if turn < 0 || (turn == 0 && norm2(a, b) < norm2(a, c)) {
                b = c;
            }
        }
        if b == first {
            return hull;
        }
        a = b;
        assert!(hull.len() < points.len());
    }
}

const GRID_BITS: u32 = 55;

fn integer_perimeter(points: &[P]) -> (u128, u128) {
    let hull = gift_wrap(points);
    hull.iter()
        .zip(hull.iter().cycle().skip(1))
        .fold((0, 0), |(lo, hi), (&a, &b)| {
            let n = norm2(a, b) << (2 * GRID_BITS);
            let root = n.isqrt();
            (lo + root, hi + root + u128::from(root * root != n))
        })
}

// Round a binary64 endpoint after multiplying by 2*GRID into an
// integer interval, without rounding away bits on conversion.
fn scaled_endpoint(x: f64) -> (u128, u128) {
    if x == 0.0 {
        return (0, 0);
    }
    let bits = x.to_bits();
    let mantissa = u128::from((bits & ((1 << 52) - 1)) | (1 << 52));
    let shift = ((bits >> 52) & 0x7ff) as i32 - 1023 - 52 + GRID_BITS as i32 + 1;
    if shift >= 0 {
        (mantissa << shift, mantissa << shift)
    } else if shift <= -128 {
        (0, 1)
    } else {
        let denom = 1 << (-shift);
        (mantissa / denom, mantissa.div_ceil(denom))
    }
}

#[test]
fn generated_cuts_against_an_independent_integer_perimeter_oracle() {
    let mut seed = 0x2d0b_1977_u64;
    let mut next = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        ((seed >> 32) % 17) as i64 - 8
    };
    let mut strict = 0;
    for run in 0..300 {
        let a: Vec<_> = (0..5).map(|_| (next(), next())).collect();
        let delta = if run % 3 == 0 { 0 } else { 21 };
        let b: Vec<_> = (0..7).map(|_| (next() + delta, next())).collect();
        let points: Vec<_> = a
            .iter()
            .chain(&b)
            .map(|&(x, y)| p(x as f64, y as f64))
            .collect();
        let side: Vec<_> = (0..points.len()).map(|i| i >= a.len()).collect();
        let mut d: Vec<_> = a
            .iter()
            .flat_map(|&(x, y)| b.iter().map(move |&(u, v)| (x - u, y - v)))
            .collect();
        let (old_lo, old_hi) = integer_perimeter(&d);
        d.push((0, 0));
        let (new_lo, new_hi) = integer_perimeter(&d);
        let oracle_lo = new_lo.saturating_sub(old_hi);
        let oracle_hi = new_hi - old_lo;
        let result = certified_planar_cut_mass(&points, &side, 35).unwrap();
        let bounds = result.mass.unwrap();
        if oracle_lo > 0 {
            strict += 1;
            assert_eq!(result.separation, PlanarCutSeparation::Strict, "run {run}");
        }
        if result.separation != PlanarCutSeparation::Strict {
            assert_eq!(bounds, Enclosure::exact(0.0).unwrap());
        }
        // The certificates must intersect the independently bounded true mass.
        // A wide interval is also a regression on these well-scaled fixtures.
        assert!(scaled_endpoint(bounds.lower()).1 <= oracle_hi, "run {run}");
        assert!(scaled_endpoint(bounds.upper()).0 >= oracle_lo, "run {run}");
        assert!(bounds.upper() - bounds.lower() < 1e-12, "run {run}");
        let mut permuted = points.clone();
        let mut flags = side.clone();
        permuted.reverse();
        flags.reverse();
        assert_eq!(
            result,
            certified_planar_cut_mass(&permuted, &flags, 35).unwrap()
        );
    }
    assert!(strict >= 200);
}
