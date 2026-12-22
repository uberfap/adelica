//! Improve a two-wire placement and replay the returned certificate.

use std::{
    error::Error,
    num::{NonZeroU32, NonZeroUsize},
};
use tensor_geometry::Point;
use tensor_geometry::expression::{
    AnchoredCertificateLimits, AnchoredNodeWitness, AnchoredWitnessComponent, Arena,
    CertificateArc, CertificateRational as Q, Op, PlacementDomain, RationalAnchor,
    RationalFreeSite, SingleSiteSearchOptions, SingleSiteSearchStop,
    search_anchored_single_site_gap, verify_anchored_placement_gap,
};

fn main() -> Result<(), Box<dyn Error>> {
    // The arena positions define labels and support structure. The replay
    // uses the exact anchors and the free coordinates in each query.
    let points = [(0., 0.), (2., 2.), (4., 0.)].map(|(x, y)| Point::new(x, y).unwrap());
    let mut arena = Arena::new(points.to_vec())?;
    let (a, b, c) = (arena.site(0)?, arena.site(1)?, arena.site(2)?);
    let all = arena.placement(&[a, b, c])?;
    let mut nodes = Vec::new();
    let mut children = Vec::new();
    for [left, right] in [[a, b], [b, c]] {
        let wire = arena.placement(&[left, right])?;
        let node = arena.push(
            wire,
            Op::Diagonal {
                cardinality: NonZeroU32::new(2).unwrap(),
            },
        )?;
        let lift = arena.push(all, Op::Lift { child: node })?;
        nodes.push(AnchoredNodeWitness::Diagonal {
            node,
            log2_lower: Q::ONE,
            arcs: vec![
                CertificateArc {
                    end: [Q::ZERO, Q::ONE],
                    positive: right,
                    negative: left,
                },
                CertificateArc {
                    end: [Q::integer(-1), Q::ZERO],
                    positive: left,
                    negative: right,
                },
            ],
        });
        nodes.push(AnchoredNodeWitness::Deterministic(lift));
        children.push(lift);
    }
    let root = arena.push(all, Op::Product { children })?;
    nodes.push(AnchoredNodeWitness::Deterministic(root));
    // Opposite forces at B certify the same lower bound as the triangle
    // inequality |A-B| + |B-C| ≥ |A-C| = 4.
    let lower = [AnchoredWitnessComponent {
        weight: Q::ONE,
        nodes,
    }];
    let anchors = [
        RationalAnchor {
            site: a,
            point: [Q::ZERO; 2],
        },
        RationalAnchor {
            site: c,
            point: [Q::integer(4), Q::ZERO],
        },
    ];
    let options = SingleSiteSearchOptions {
        initial: RationalFreeSite {
            site: b,
            point: [Q::integer(2); 2],
        },
        step: Q::ONE,
        max_evaluations: NonZeroUsize::new(30).unwrap(),
        domain: PlacementDomain::Distinct,
        limits: AnchoredCertificateLimits::default(),
    };
    let result = search_anchored_single_site_gap(&arena, root, &anchors, &lower, options)?;
    let checked = verify_anchored_placement_gap(
        &arena,
        root,
        &anchors,
        &lower,
        &[result.placement],
        options.domain,
        options.limits,
    )?;
    assert_eq!(result.verified, checked);
    assert_eq!(result.stop, SingleSiteSearchStop::ProvedAttainment);
    assert_eq!(checked.upper, Q::integer(4));
    let [x, y] = result.placement.point;
    println!(
        "B=({x}, {y}) after {} evaluations: certified range [{}, {}], gap ≤ {}",
        result.evaluations, checked.lower, checked.upper, checked.gap_bound
    );
    Ok(())
}
