//! Use the same verifier for an attained bound and an unattained infimum.

use std::error::Error;
use std::num::{NonZeroU32, NonZeroU128};
use tensor_geometry::Point;
use tensor_geometry::expression::{
    AnchoredCertificateLimits, AnchoredNodeWitness, AnchoredWitnessComponent, Arena, BlockTerm,
    CertificateArc, CertificateGroup, CertificateRational as Q, Op, RationalAnchor, SiteId,
    verify_anchored_lower_bound,
};

fn horizontal(toward: SiteId, away: SiteId) -> Vec<CertificateArc> {
    vec![
        CertificateArc {
            end: [Q::ZERO, Q::ONE],
            positive: toward,
            negative: away,
        },
        CertificateArc {
            end: [Q::integer(-1), Q::ZERO],
            positive: away,
            negative: toward,
        },
    ]
}

fn check(attained: bool) -> Result<(Q, f64), Box<dyn Error>> {
    // Placeholders fix the site IDs and provide one *illustrative* primal
    // evaluation. The exact anchor constraints are supplied independently.
    let x = if attained { 6. } else { 8. - 1. / 16. };
    let mut arena = Arena::new(vec![
        Point::new(0., 0.).expect("finite point"),
        Point::new(x, 0.).expect("finite point"),
        Point::new(8., 0.).expect("finite point"),
    ])?;
    let (a, b, c) = (arena.site(0)?, arena.site(1)?, arena.site(2)?);
    let ab = arena.placement(&[a, b])?;
    let bc = arena.placement(&[b, c])?;
    let abc = arena.placement(&[a, b, c])?;
    let (left_copies, right_copies, right_dimension, right_log, probs, entropy_logs) = if attained {
        (3, 1, 8, 3, [Q::new(3, 4)?, Q::new(1, 4)?], [2, 2])
    } else {
        (1, 2, 2, 1, [Q::new(1, 2)?; 2], [1, 2])
    };
    let left = arena.push(
        ab,
        Op::Diagonal {
            cardinality: NonZeroU32::new(2).expect("positive"),
        },
    )?;
    let right = arena.push(
        bc,
        Op::Diagonal {
            cardinality: NonZeroU32::new(right_dimension).expect("positive"),
        },
    )?;
    let left_lift = arena.push(abc, Op::Lift { child: left })?;
    let right_lift = arena.push(abc, Op::Lift { child: right })?;
    let root = arena.push(
        abc,
        Op::BlockSum {
            terms: vec![
                BlockTerm {
                    child: left_lift,
                    copies: NonZeroU128::new(left_copies).expect("positive"),
                },
                BlockTerm {
                    child: right_lift,
                    copies: NonZeroU128::new(right_copies).expect("positive"),
                },
            ],
        },
    )?;
    let component = AnchoredWitnessComponent {
        weight: Q::ONE,
        nodes: vec![
            AnchoredNodeWitness::Diagonal {
                node: left,
                log2_lower: Q::ONE,
                arcs: horizontal(b, a),
            },
            AnchoredNodeWitness::Diagonal {
                node: right,
                log2_lower: Q::integer(right_log),
                arcs: horizontal(c, b),
            },
            AnchoredNodeWitness::Deterministic(left_lift),
            AnchoredNodeWitness::Deterministic(right_lift),
            AnchoredNodeWitness::BlockSum {
                node: root,
                groups: probs
                    .into_iter()
                    .zip(entropy_logs)
                    .map(|(probability, h)| CertificateGroup {
                        probability,
                        log2_lower: Q::integer(h),
                    })
                    .collect(),
                arcs: horizontal(c, a),
            },
        ],
    };
    let anchors = [
        RationalAnchor {
            site: a,
            point: [Q::ZERO; 2],
        },
        RationalAnchor {
            site: c,
            point: [Q::integer(8), Q::ZERO],
        },
    ];
    let lower = verify_anchored_lower_bound(
        &arena,
        root,
        &anchors,
        &[component],
        AnchoredCertificateLimits::default(),
    )?;
    let illustrative_estimate = arena.plan(&[root])?.evaluate()?[0];
    Ok((lower, illustrative_estimate))
}

fn main() -> Result<(), Box<dyn Error>> {
    let (lower, estimate) = check(true)?;
    assert_eq!(lower, Q::integer(22));
    // The true child heights at x=6 are both 6 with scale 8; the
    // exact primal value is 6 + 8·log₂(3+1) = 22.
    println!(
        "Attained case: verified lower bound {lower}; estimated primal value {estimate} at B=(6,0)."
    );

    let (lower, estimate) = check(false)?;
    assert_eq!(lower, Q::integer(16));
    // Equality in both the Gibbs and width inequalities can occur
    // only at B=C, which is not an admissible distinct placement.
    println!(
        "Unattained case: verified lower bound {lower}; estimated feasible value {estimate:.9} near the collision."
    );
    Ok(())
}
