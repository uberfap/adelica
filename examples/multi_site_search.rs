//! Improve and independently replay a placement with two free labels.

use std::{
    error::Error,
    num::{NonZeroU32, NonZeroUsize},
};
use tensor_geometry::Point;
use tensor_geometry::expression::{
    AnchoredCertificateLimits, AnchoredNodeWitness, AnchoredWitnessComponent, Arena,
    CertificateArc, CertificateRational as Q, MultiSiteSearchOptions, MultiSiteSearchStop, Op,
    PlacementDomain, RationalAnchor, RationalFreeSite, search_anchored_multi_site_gap,
    verify_anchored_placement_gap,
};

fn main() -> Result<(), Box<dyn Error>> {
    let points = [(0., 0.), (2., 2.), (4., -2.), (6., 0.)].map(|(x, y)| Point::new(x, y).unwrap());
    let mut arena = Arena::new(points.to_vec())?;
    let sites = [
        arena.site(0)?,
        arena.site(1)?,
        arena.site(2)?,
        arena.site(3)?,
    ];
    let [a, b, c, d] = sites;
    let all = arena.placement(&sites)?;
    let mut nodes = Vec::new();
    let mut children = Vec::new();
    for [left, right] in [[a, b], [b, c], [c, d]] {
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
    // Opposite forces at B and C certify the same lower bound as the triangle
    // inequality |A-B| + |B-C| + |C-D| >= |A-D| = 6.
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
            site: d,
            point: [Q::integer(6), Q::ZERO],
        },
    ];
    let initial = [
        RationalFreeSite {
            site: b,
            point: [Q::integer(2), Q::integer(2)],
        },
        RationalFreeSite {
            site: c,
            point: [Q::integer(4), Q::integer(-2)],
        },
    ];
    let options = MultiSiteSearchOptions {
        step: Q::ONE,
        max_evaluations: NonZeroUsize::new(64).unwrap(),
        domain: PlacementDomain::Distinct,
        limits: AnchoredCertificateLimits::default(),
    };
    let result = search_anchored_multi_site_gap(&arena, root, &anchors, &lower, &initial, options)?;
    let checked = verify_anchored_placement_gap(
        &arena,
        root,
        &anchors,
        &lower,
        &result.placement,
        options.domain,
        options.limits,
    )?;
    assert_eq!(result.verified, checked);
    assert_eq!(result.stop, MultiSiteSearchStop::ProvedAttainment);
    assert_eq!(checked.upper, Q::integer(6));
    let [x_b, y_b] = result.placement[0].point;
    let [x_c, y_c] = result.placement[1].point;
    assert_eq!([y_b, y_c], [Q::ZERO; 2]);
    println!(
        "B=({x_b}, {y_b}), C=({x_c}, {y_c}) after {} evaluations: certified range [{}, {}], gap ≤ {}",
        result.evaluations, checked.lower, checked.upper, checked.gap_bound,
    );
    Ok(())
}
