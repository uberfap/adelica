use std::num::{NonZeroU32, NonZeroU128};

use tensor_geometry::Point;
use tensor_geometry::certified_costs::{Enclosure, EnclosureError};
use tensor_geometry::expression::{
    Arena, BlockTerm, CertifiedGapError, CertifiedGapLimits, NodeId, Op, SpectralGapEquality,
    certified_small_cut_mass, certified_two_term_gap,
};
use tensor_geometry::planar_cuts::PlanarCutSeparation;

fn p(x: f64, y: f64) -> Point {
    Point::new(x, y).unwrap()
}

fn nonzero(n: u128) -> NonZeroU128 {
    NonZeroU128::new(n).unwrap()
}

fn triangle(scale: f64, same: bool, copies: [u128; 2], power: u128) -> (Arena, NodeId) {
    let mut arena = Arena::new(vec![p(0., 0.), p(3. * scale, 0.), p(0., 4. * scale)]).unwrap();
    let [a, b, c] = [0, 1, 2].map(|i| arena.site(i).unwrap());
    let place = arena.placement(&[a, b, c]).unwrap();
    let ab = arena.placement(&[a, b]).unwrap();
    let ac = arena.placement(&[a, c]).unwrap();
    let wire = Op::Diagonal {
        cardinality: NonZeroU32::new(2).unwrap(),
    };
    let mut left = arena.push(ab, wire.clone()).unwrap();
    if power != 1 {
        left = arena
            .push(
                ab,
                Op::Power {
                    child: left,
                    copies: nonzero(power),
                },
            )
            .unwrap();
    }
    let right = if same {
        left
    } else {
        arena.push(ac, wire).unwrap()
    };
    let left = arena.push(place, Op::Lift { child: left }).unwrap();
    let right = arena.push(place, Op::Lift { child: right }).unwrap();
    let terms = [left, right]
        .into_iter()
        .zip(copies)
        .map(|(child, count)| BlockTerm {
            child,
            copies: nonzero(count),
        })
        .collect();
    let root = arena.push(place, Op::BlockSum { terms }).unwrap();
    (arena, root)
}

fn endpoints(a: Enclosure) -> (f64, f64) {
    (a.lower(), a.upper())
}

fn contains(a: Enclosure, value: f64) {
    assert!(
        a.lower() <= value && value <= a.upper(),
        "{value:e} not within {a:?}"
    );
}

fn report(name: &str, a: Enclosure) {
    println!(
        "certified-probe {name} {:016x} {:016x}",
        a.lower().to_bits(),
        a.upper().to_bits()
    );
}

#[test]
fn principal_ab_ac_has_exact_witness_and_rigorous_positive_enclosures() {
    let (a, root) = triangle(1., false, [1, 1], 1);
    let r = certified_two_term_gap(&a, root, CertifiedGapLimits::default()).unwrap();
    let SpectralGapEquality::Strict(w) = r.equality else {
        panic!("strict exact wedge");
    };
    assert_eq!(w.node, root);
    assert_eq!(
        (w.reference_cut, w.other_cut, w.anchor_term, w.other_term),
        (0, 1, 0, 1)
    );
    let masks = [
        [false, false, true],
        [false, true, false],
        [false, true, true],
    ];
    for (i, cut) in r.cuts.iter().enumerate() {
        assert_eq!(cut.side, masks[i]);
        assert_eq!(
            cut.child_ranks.each_ref().map(|rank| rank.checked_value()),
            [[Some(1), Some(2)], [Some(2), Some(1)], [Some(2), Some(2)]][i]
        );
        assert_eq!(cut.root_rank.checked_value(), Some([3, 3, 4][i]));
        let m = [3., 2., 1.][i];
        assert_eq!(endpoints(cut.mass.unwrap()), (m, m));
    }

    let i = r.integrated_cut_cost.unwrap();
    let c = r.spectral_cost.unwrap();
    let d = r.gap.unwrap();
    contains(i, 9.924_812_503_605_78);
    contains(c, 9.514_432_543_290_734);
    contains(d, 0.410_379_960_315_047_2);
    assert!(d.lower() > 0.372 && d.upper() < 0.419);
    report("triangle-integrated", i);
    report("triangle-spectral", c);
    report("triangle-gap", d);
}

#[test]
fn identical_rank_profiles_and_zero_width_are_exact_equalities() {
    let (arena, root) = triangle(1., true, [3, 5], 1);
    let r = certified_two_term_gap(&arena, root, CertifiedGapLimits::default()).unwrap();
    assert_eq!(r.equality, SpectralGapEquality::Equal);
    assert_eq!(endpoints(r.gap.unwrap()), (0., 0.));
    assert_eq!(r.spectral_cost, r.integrated_cut_cost);

    let mut a = Arena::new(vec![p(0., 0.)]).unwrap();
    let place = a.placement(&[a.site(0).unwrap()]).unwrap();
    let child = a.push(place, Op::Unit).unwrap();
    let root = a
        .push(
            place,
            Op::BlockSum {
                terms: vec![
                    BlockTerm {
                        child,
                        copies: nonzero(1)
                    };
                    2
                ],
            },
        )
        .unwrap();
    let point = certified_two_term_gap(&a, root, CertifiedGapLimits::default()).unwrap();
    assert!(point.cuts.is_empty());
    assert_eq!(point.equality, SpectralGapEquality::Equal);
    assert_eq!(endpoints(point.spectral_cost.unwrap()), (0., 0.));
}

#[test]
fn highly_imbalanced_counts_do_not_require_subtracting_rounded_total_costs() {
    let (a, root) = triangle(1., false, [u128::MAX, 1], 1);
    let r = certified_two_term_gap(&a, root, CertifiedGapLimits::default()).unwrap();
    assert!(matches!(r.equality, SpectralGapEquality::Strict(_)));
    assert!(
        r.cuts
            .iter()
            .any(|row| row.root_rank.checked_value().is_none())
    );
    let gap = r.gap.unwrap();
    assert!(gap.lower() > 0. && gap.upper() < 1e-37);
    assert!(gap.upper() > gap.lower());
    report("unbalanced-gap", gap);
}

#[test]
fn narrow_and_underflowed_positive_masses_are_not_exact_zero() {
    let min = f64::from_bits(1);
    let points = [p(min, 0.), p(0., -1.), p(0., 1.)];
    let thin = certified_small_cut_mass(&points, &[false, true, true]).unwrap();
    assert_eq!(thin.separation, PlanarCutSeparation::Strict);
    let m = thin.mass.unwrap();
    assert_eq!(m.lower(), 0.);
    assert!(m.upper() > 0.);
    report("positive-thin-mass", m);

    let points = [p(0., 0.), p(0., -1.), p(0., 1.)];
    let touch = certified_small_cut_mass(&points, &[false, true, true]).unwrap();
    assert_eq!(touch.separation, PlanarCutSeparation::ZeroBoundary);
    assert_eq!(endpoints(touch.mass.unwrap()), (0., 0.));

    let scale = 2.0_f64.powi(-1000);
    let (a, root) = triangle(scale, false, [1, 1], 1);
    let r = certified_two_term_gap(&a, root, CertifiedGapLimits::default()).unwrap();
    let gap = r.gap.unwrap();
    assert!(gap.lower() / scale > 0.372);
    assert!(gap.upper() / scale < 0.419);

    let (a, root) = triangle(min, false, [1, 1], 1);
    let r = certified_two_term_gap(&a, root, CertifiedGapLimits::default()).unwrap();
    assert!(matches!(r.equality, SpectralGapEquality::Strict(_)));
    assert_eq!(r.cuts.len(), 3);
    let gap = r.gap.unwrap();
    assert_eq!(gap.lower(), 0.);
    assert!(gap.upper() >= min);
    report("underflowed-triangle-gap", gap);
}

#[test]
fn range_failures_preserve_support_and_do_not_claim_final_overflow() {
    let h = f64::MAX;
    let long = certified_small_cut_mass(&[p(-h, 0.), p(h, 0.)], &[false, true]).unwrap();
    assert_eq!(long.separation, PlanarCutSeparation::Strict);
    assert_eq!(long.mass, Err(EnclosureError::Unrepresentable));

    // The true mass is 1. Distances from the left site to the other two
    // are representable as exact real numbers but exceed binary64.
    let points = [p(-h, 0.), p(0., 0.), p(1., 0.)];
    let gap = certified_small_cut_mass(&points, &[false, false, true]).unwrap();
    assert_eq!(gap.separation, PlanarCutSeparation::Strict);
    assert_eq!(gap.mass, Err(EnclosureError::UnresolvedUpperBound));

    let (a, root) = triangle(h / 4., true, [1, 1], 1);
    let r = certified_two_term_gap(&a, root, CertifiedGapLimits::default()).unwrap();
    assert_eq!(r.equality, SpectralGapEquality::Equal);
    assert_eq!(endpoints(r.gap.unwrap()), (0., 0.));
    assert!(r.integrated_cut_cost.is_err());
}

#[test]
fn integer_logs_survive_a_rank_larger_than_binary64() {
    let (a, root) = triangle(1., false, [1, 1], 1100);
    let r = certified_two_term_gap(&a, root, CertifiedGapLimits::default()).unwrap();
    assert!(matches!(r.equality, SpectralGapEquality::Strict(_)));
    assert!(r.cuts.iter().any(|row| row.root_rank.limbs_le().len() > 32));
    assert!(r.integrated_cut_cost.unwrap().lower() >= 3300.);
    // The variance upper bound remains useful, even if the tiny curvature
    // is not available and the lower endpoint conservatively falls to zero.
    let gap = r.gap.unwrap();
    assert_eq!(gap.lower(), 0.);
    assert!(gap.upper() > 0.);
}

#[test]
fn shape_and_work_budget_failures_are_explicit() {
    let (mut arena, root) = triangle(1., false, [1, 1], 1);
    let at = arena.node(root).unwrap().placement;
    let unit = arena.push(at, Op::Unit).unwrap();
    assert!(matches!(
        certified_two_term_gap(&arena, unit, CertifiedGapLimits::default()),
        Err(CertifiedGapError::NotTwoTermBlockSum)
    ));
    let nested = arena
        .push(
            at,
            Op::BlockSum {
                terms: [root, unit]
                    .into_iter()
                    .map(|child| BlockTerm {
                        child,
                        copies: nonzero(1),
                    })
                    .collect(),
            },
        )
        .unwrap();
    assert!(
        matches!(certified_two_term_gap(&arena, nested, CertifiedGapLimits::default()),
        Err(CertifiedGapError::NestedBlockSum(id)) if id == root)
    );
    let mut budget = CertifiedGapLimits::default();
    budget.exact.max_work = 0;
    assert!(matches!(
        certified_two_term_gap(&arena, root, budget),
        Err(CertifiedGapError::Exact(_))
    ));
    assert!(matches!(
        certified_small_cut_mass(&[p(0., 0.); 4], &[false; 4]),
        Err(CertifiedGapError::TooManySites)
    ));
    assert!(matches!(
        certified_small_cut_mass(&[p(0., 0.), p(0., 1.)], &[true]),
        Err(CertifiedGapError::Geometry(_))
    ));
}
