//! Certify the strict AB/AC triangle gap, then inspect a coordinate gradient.

use tensor_geometry::Point;
use tensor_geometry::certified_costs::{CertificationLimits, evaluate_with_limits};
use tensor_geometry::expression::{
    Arena, BlockTerm, CertifiedGapLimits, Op, SpectralGapEquality, certified_two_term_gap,
};
use std::error::Error;
use std::num::{NonZeroU32, NonZeroU128};

fn main() -> Result<(), Box<dyn Error>> {
    let points = [(0., 0.), (3., 0.), (0., 4.)].map(|(x, y)| Point::new(x, y).unwrap());
    let mut arena = Arena::new(points.to_vec())?;
    let [a, b, c] = [arena.site(0)?, arena.site(1)?, arena.site(2)?];
    let full = arena.placement(&[a, b, c])?;
    let ab = arena.placement(&[a, b])?;
    let ac = arena.placement(&[a, c])?;
    let bit = Op::Diagonal {
        cardinality: NonZeroU32::new(2).unwrap(),
    };
    let wire_ab = arena.push(ab, bit.clone())?;
    let wire_ac = arena.push(ac, bit)?;
    let wire_ab = arena.push(full, Op::Lift { child: wire_ab })?;
    let wire_ac = arena.push(full, Op::Lift { child: wire_ac })?;
    let root = arena.push(
        full,
        Op::BlockSum {
            terms: vec![
                BlockTerm {
                    child: wire_ab,
                    copies: NonZeroU128::MIN,
                },
                BlockTerm {
                    child: wire_ac,
                    copies: NonZeroU128::MIN,
                },
            ],
        },
    )?;

    let plan = arena.plan(&[root])?;
    let cost = evaluate_with_limits(&plan, CertificationLimits::new(1_000_000))?[0];
    println!(
        "certified spectral cost: [{:.12}, {:.12}]",
        cost.lower(),
        cost.upper()
    );

    let report = certified_two_term_gap(&arena, root, CertifiedGapLimits::default())?;
    assert!(matches!(report.equality, SpectralGapEquality::Strict(_)));
    let interval = report.gap?;
    assert!(
        interval.lower() > 0.
            && interval.lower() < 0.410_379_960_315_047
            && interval.upper() > 0.410_379_960_315_047
    );
    println!(
        "certified strict gap: [{:.12}, {:.12}]",
        interval.lower(),
        interval.upper()
    );

    // An independent certified spectral enclosure can tighten the structural
    // curvature bound when ordinary subtraction is well conditioned.
    let direct = report.integrated_cut_cost?.nonnegative_difference(cost);
    let lo = interval.lower().max(direct.lower());
    let hi = interval.upper().min(direct.upper());
    assert!(lo > 0. && lo < 0.410_379_960_315_047 && hi > 0.410_379_960_315_047);
    println!("intersection with direct enclosure: [{lo:.12}, {hi:.12}]");

    let snapshot = plan.sensitivity()?;
    let gradient = snapshot.coordinate_gradient(root)?;
    let mut euler = 0.0;
    for (point, &(gx, gy)) in points.iter().zip(gradient.components()) {
        let (x, y) = point.coordinates();
        euler += x * gx + y * gy;
    }
    // This numerical consistency check is not a gradient certificate.
    assert!((euler - arena.evaluate(root)?).abs() < 1e-12);
    println!("Euler check from coordinate gradient (estimate): {euler:.12}");
    Ok(())
}
