use adelica::Point;
use adelica_planar_cut_measures::{
    CutBudget, CutSeparation, MeasureError, cut_measure, realizable_cuts,
};

fn p(x: f64, y: f64) -> Point {
    Point::new(x, y).unwrap()
}

fn measure(sites: &[Point], side: &[bool]) -> f64 {
    cut_measure(sites, side, 1024)
        .unwrap()
        .estimated_mass
        .unwrap()
}

fn close(got: f64, expected: f64, tolerance: f64) {
    assert!((got - expected).abs() <= tolerance, "{got} vs {expected}");
}

#[test]
fn rectangle_and_triangle_masses_are_known_independently() {
    let square = [p(0.0, 0.0), p(3.0, 0.0), p(3.0, 4.0), p(0.0, 4.0)];
    let cuts = realizable_cuts(
        &square,
        CutBudget {
            max_candidates: 7,
            max_differences: 24,
        },
    )
    .unwrap();
    let mut masses: Vec<_> = cuts
        .iter()
        .map(|c| c.measure.estimated_mass.unwrap())
        .collect();
    masses.sort_by(f64::total_cmp);
    assert_eq!(masses.len(), 6);
    for (got, expected) in masses.into_iter().zip([1.0, 1.0, 1.0, 1.0, 1.0, 2.0]) {
        close(got, expected, 3e-15);
    }
    let a = [false, true, false, true];
    let cross = cut_measure(&square, &a, 4).unwrap();
    assert_eq!(cross.separation, CutSeparation::ZeroInterior);
    assert_eq!(cross.estimated_mass, Some(0.0));
    let triangle = [square[0], square[1], square[3]];
    for (i, expected) in [1.0, 2.0, 3.0].into_iter().enumerate() {
        let side = std::array::from_fn::<_, 3, _>(|j| j == i);
        close(measure(&triangle, &side), expected, 3e-15);
        close(measure(&triangle, &side.map(|b| !b)), expected, 3e-15);
    }
}

#[test]
fn touch_overlap_shared_coordinate_and_collinear_separation_are_exact() {
    for (points, expected) in [
        (
            [p(0.0, 0.0), p(2.0, 0.0), p(2.0, 0.0), p(4.0, 0.0)],
            CutSeparation::ZeroBoundary,
        ),
        (
            [p(-1.0, 0.0), p(1.0, 0.0), p(0.0, -1.0), p(0.0, 1.0)],
            CutSeparation::ZeroInterior,
        ),
        (
            [p(0.0, 0.0), p(0.0, -0.0), p(0.0, 0.0), p(0.0, 0.0)],
            CutSeparation::ZeroBoundary,
        ),
        (
            [p(0.0, 0.0), p(1.0, 0.0), p(4.0, 0.0), p(5.0, 0.0)],
            CutSeparation::Strict,
        ),
    ] {
        let got = cut_measure(&points, &[false, false, true, true], 4).unwrap();
        assert_eq!(got.separation, expected);
        let target = if expected == CutSeparation::Strict {
            3.0
        } else {
            0.0
        };
        close(got.estimated_mass.unwrap(), target, 1e-15);
    }
}

#[test]
fn narrow_wedges_and_unrepresentable_pairwise_coordinates() {
    let long = 1e16;
    let sites = [p(0.0, 0.0), p(1.0, -long), p(1.0, long)];
    let got = measure(&sites, &[false, true, true]);
    // Rationalized sqrt(long²+1)−long, rounded very near 1/(2·long).
    close(got / (0.5 / long), 1.0, 3e-15);

    let width = 1e154;
    let high = f64::MAX;
    let sites = [p(0.0, -high), p(0.0, high), p(width, -high), p(width, high)];
    let got = measure(&sites, &[false, false, true, true]);
    let expected = 0.25 * (width / high) * width;
    close(got / expected, 1.0, 4e-15);

    let tiny = f64::from_bits(1);
    let far = cut_measure(&[p(-high, 0.0), p(high, 0.0)], &[false, true], 1).unwrap();
    assert_eq!(
        (far.separation, far.estimated_mass),
        (CutSeparation::Strict, None)
    );
    assert_eq!(measure(&[p(0.0, 0.0), p(tiny, 0.0)], &[false, true]), tiny);
}

#[test]
fn positive_mass_below_binary64_is_not_a_zero_cut() {
    // The true mass is sqrt(1 + tiny²) − 1 = tiny²/(sqrt(1 + tiny²) + 1).
    // For tiny = 2⁻¹⁰⁷⁴ this is positive but less than tiny/2, so rounds to zero.
    let tiny = f64::from_bits(1);
    let separated = [p(0.0, 0.0), p(tiny, -1.0), p(tiny, 1.0)];
    let touching = [p(0.0, 0.0), p(0.0, -1.0), p(0.0, 1.0)];
    let side = [false, true, true];
    let strict = cut_measure(&separated, &side, 2).unwrap();
    let zero = cut_measure(&touching, &side, 2).unwrap();
    assert_eq!(
        (strict.separation, strict.estimated_mass),
        (CutSeparation::Strict, None)
    );
    assert_eq!(
        (zero.separation, zero.estimated_mass),
        (CutSeparation::ZeroBoundary, Some(0.0))
    );

    let budget = CutBudget {
        max_candidates: 3,
        max_differences: 6,
    };
    let cuts = realizable_cuts(&separated, budget).unwrap();
    assert_eq!(
        cuts.iter()
            .find(|cut| cut.side == side)
            .map(|cut| cut.measure),
        Some(strict)
    );
    assert!(
        realizable_cuts(&touching, budget)
            .unwrap()
            .iter()
            .all(|cut| cut.side != side)
    );
}

// This uses projections of original sites, not the difference-hull
// recurrence or angular endpoints in the implementation.
fn angular_oracle(sites: &[Point], side: &[bool]) -> f64 {
    let steps = 16_384;
    let step = std::f64::consts::PI / steps as f64;
    let mut total = 0.0;
    for i in 0..steps {
        let (s, c) = (step * (i as f64 + 0.5)).sin_cos();
        let mut min = [f64::INFINITY; 2];
        let mut max = [f64::NEG_INFINITY; 2];
        for (&site, &which) in sites.iter().zip(side) {
            let (x, y) = site.coordinates();
            let dot = c * x + s * y;
            let j = usize::from(which);
            min[j] = min[j].min(dot);
            max[j] = max[j].max(dot);
        }
        total += 0.0_f64.max(min[0] - max[1]).max(min[1] - max[0]);
    }
    total * step / 2.0
}

#[test]
fn independent_projection_integral_on_split_small_grids() {
    let mut state = 139u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (state >> 32) as usize
    };
    for _trial in 0..64 {
        let sites = std::array::from_fn::<_, 8, _>(|_| {
            p((next() % 21) as f64 - 10.0, (next() % 21) as f64 - 10.0)
        });
        let mask = 1 + next() % 127;
        let side = std::array::from_fn::<_, 8, _>(|i| i > 0 && (mask & (1 << (i - 1))) != 0);
        close(measure(&sites, &side), angular_oracle(&sites, &side), 4e-7);
    }
}

#[test]
fn both_budgets_are_hard_and_complements_are_not_repeated() {
    let sites = [p(0.0, 0.0), p(3.0, 0.0), p(3.0, 4.0), p(0.0, 4.0)];
    let a = realizable_cuts(
        &sites,
        CutBudget {
            max_candidates: 6,
            max_differences: 24,
        },
    );
    assert_eq!(a.unwrap_err(), MeasureError::CandidateBudget);
    let b = realizable_cuts(
        &sites,
        CutBudget {
            max_candidates: 7,
            max_differences: 23,
        },
    );
    assert_eq!(b.unwrap_err(), MeasureError::DifferenceBudget);
    let cuts = realizable_cuts(
        &sites,
        CutBudget {
            max_candidates: 7,
            max_differences: 24,
        },
    )
    .unwrap();
    let masks: Vec<_> = cuts
        .iter()
        .map(|c| {
            assert!(!c.side[0]);
            c.side[1..]
                .iter()
                .enumerate()
                .fold(0, |acc, (i, flag)| acc | (usize::from(*flag) << i))
        })
        .collect();
    assert_eq!(masks, [1, 2, 3, 4, 6, 7]);
    assert_eq!(
        cut_measure(&sites, &[], 0).unwrap_err(),
        MeasureError::PartitionLength {
            expected: 4,
            actual: 0
        }
    );
    assert_eq!(
        cut_measure(&sites, &[true; 4], 20).unwrap_err(),
        MeasureError::TrivialPartition
    );
}

#[test]
fn determinant_one_is_not_rounded_into_a_contact() {
    let n = 2.0_f64.powi(51);
    // det((n,n−1), (n+1,n)) = 1 exactly, even though its two
    // products are indistinguishable as binary64 values.
    let sites = [p(0.0, 0.0), p(2.0 * n, 2.0 * (n - 1.0)), p(n + 1.0, n)];
    let cut = cut_measure(&sites, &[false, false, true], 2).unwrap();
    assert_eq!(cut.separation, CutSeparation::Strict);
    let half_len = n.hypot(n - 1.0);
    // The projected foot is within two units of the midpoint. The
    // perpendicular height is 1/half_len. Rationalizing each radial
    // difference gives mass within binary64 precision of this value.
    let expected = 0.5 / half_len / half_len / half_len;
    close(cut.estimated_mass.unwrap() / expected, 1.0, 8e-15);

    let touching = [sites[0], sites[1], p(n, n - 1.0)];
    let cut = cut_measure(&touching, &[false, false, true], 2).unwrap();
    assert_eq!(
        (cut.separation, cut.estimated_mass),
        (CutSeparation::ZeroBoundary, Some(0.0))
    );
}
