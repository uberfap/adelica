//! Generate a lower witness and replay independent bounds at two placements.
use std::num::NonZeroU32;
use tensor_geometry::Point;
use tensor_geometry::expression::{
    Arena, CertificateRational as Q, Op, PlacementDomain, RationalAnchor, RationalFreeSite,
    WireLowerWitnessLimits, synthesize_two_anchor_wire_lower_witness,
    verify_anchored_placement_gap,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut arena = Arena::new(vec![
        Point::new(0.0, 0.0).unwrap(),
        Point::new(1.0, 0.0).unwrap(),
        Point::new(2.0, 0.0).unwrap(),
    ])?;
    let [a, b, c] = [arena.site(0)?, arena.site(1)?, arena.site(2)?];
    let full = arena.placement(&[a, b, c])?;
    let ab = arena.placement(&[a, b])?;
    let bc = arena.placement(&[b, c])?;
    let first = arena.push(
        ab,
        Op::Diagonal {
            cardinality: NonZeroU32::new(2).unwrap(),
        },
    )?;
    let second = arena.push(
        bc,
        Op::Diagonal {
            cardinality: NonZeroU32::new(4).unwrap(),
        },
    )?;
    let root = arena.push(
        full,
        Op::Product {
            children: vec![first, second],
        },
    )?;
    let anchors = [
        RationalAnchor {
            site: a,
            point: [Q::ZERO; 2],
        },
        RationalAnchor {
            site: c,
            point: [Q::integer(3), Q::integer(4)],
        },
    ];
    let limits = WireLowerWitnessLimits::default();
    let result = synthesize_two_anchor_wire_lower_witness(&arena, root, &anchors, limits)?;
    println!(
        "Generated {} lower-witness components; verified lower: {}",
        result.components.len(),
        result.lower
    );
    let relaxed = verify_anchored_placement_gap(
        &arena,
        root,
        &anchors,
        &result.components,
        &result.relaxed_free_sites,
        PlacementDomain::CollisionRelaxed,
        limits.certificate,
    )?;
    println!(
        "Relaxed cut placement: upper {}, gap {}",
        relaxed.upper, relaxed.gap_bound
    );
    assert!(relaxed.proves_attainment());

    let distinct = verify_anchored_placement_gap(
        &arena,
        root,
        &anchors,
        &result.components,
        &[RationalFreeSite {
            site: b,
            point: [Q::new(3, 2)?, Q::integer(2)],
        }],
        PlacementDomain::Distinct,
        limits.certificate,
    )?;
    println!(
        "Distinct midpoint: upper {}, gap at most {}",
        distinct.upper, distinct.gap_bound
    );
    assert_eq!(distinct.gap_bound, Q::new(5, 2)?);
    Ok(())
}
