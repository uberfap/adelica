//! Replay an exact lower witness and check proposed rational coordinates.
//! Run with no arguments for the two worked cases, or pass x and y.

use std::{env, error::Error, io, num::NonZeroU32};
use tensor_geometry::Point;
use tensor_geometry::expression::{
    AnchoredCertificateLimits, AnchoredNodeWitness, AnchoredWitnessComponent, Arena,
    CertificateArc, CertificateRational as Q, Op, PlacementDomain, RationalAnchor,
    RationalFreeSite, SiteId, VerifiedPlacementGap, verify_anchored_placement_gap,
};

fn horizontal(positive: SiteId, negative: SiteId) -> Vec<CertificateArc> {
    vec![
        CertificateArc {
            end: [Q::ZERO, Q::ONE],
            positive,
            negative,
        },
        CertificateArc {
            end: [Q::integer(-1), Q::ZERO],
            positive: negative,
            negative: positive,
        },
    ]
}

fn check(point: [Q; 2]) -> Result<VerifiedPlacementGap, Box<dyn Error>> {
    // These placeholders create the labels and supports. The anchors and
    // proposed placement used by the verifier are the exact rationals below.
    let mut arena = Arena::new(vec![
        Point::new(0.0, 0.0).expect("finite placeholder"),
        Point::new(2.0, 0.0).expect("finite placeholder"),
        Point::new(4.0, 0.0).expect("finite placeholder"),
    ])?;
    let [a, b, c] = std::array::from_fn(|i| arena.site(i).expect("three sites"));
    let left = arena.placement(&[a, b])?;
    let right = arena.placement(&[b, c])?;
    let full = arena.placement(&[a, b, c])?;
    let wire = Op::Diagonal {
        cardinality: NonZeroU32::new(2).expect("two is nonzero"),
    };
    let ab = arena.push(left, wire.clone())?;
    let bc = arena.push(right, wire)?;
    let left = arena.push(full, Op::Lift { child: ab })?;
    let right = arena.push(full, Op::Lift { child: bc })?;
    let root = arena.push(
        full,
        Op::Product {
            children: vec![left, right],
        },
    )?;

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
    // Opposite horizontal forces cancel at B. The triangle inequality gives
    // the same bound independently: |A-B| + |B-C| ≥ |A-C| = 4.
    let lower = [AnchoredWitnessComponent {
        weight: Q::ONE,
        nodes: vec![
            AnchoredNodeWitness::Diagonal {
                node: ab,
                log2_lower: Q::ONE,
                arcs: horizontal(b, a),
            },
            AnchoredNodeWitness::Diagonal {
                node: bc,
                log2_lower: Q::ONE,
                arcs: horizontal(c, b),
            },
            AnchoredNodeWitness::Deterministic(left),
            AnchoredNodeWitness::Deterministic(right),
            AnchoredNodeWitness::Deterministic(root),
        ],
    }];
    Ok(verify_anchored_placement_gap(
        &arena,
        root,
        &anchors,
        &lower,
        &[RationalFreeSite { site: b, point }],
        PlacementDomain::Distinct,
        AnchoredCertificateLimits::default(),
    )?)
}

fn parse_rational(text: &str) -> Result<Q, Box<dyn Error>> {
    if let Some((n, d)) = text.split_once('/') {
        Ok(Q::new(n.parse()?, d.parse()?)?)
    } else {
        Ok(Q::integer(text.parse()?))
    }
}

fn exact(q: Q) -> String {
    if q.denominator() == 1 {
        q.numerator().to_string()
    } else {
        format!("{}/{}", q.numerator(), q.denominator())
    }
}

fn print_gap(point: [Q; 2]) -> Result<(), Box<dyn Error>> {
    let checked = check(point)?;
    println!(
        "B=({}, {}): lower={}, upper={}, gap ≤ {}; attainment {}",
        exact(point[0]),
        exact(point[1]),
        exact(checked.lower),
        exact(checked.upper),
        exact(checked.gap_bound),
        if checked.proves_attainment() {
            "proved"
        } else {
            "not established by this check"
        },
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [] => {
            print_gap([Q::integer(2), Q::ZERO])?;
            print_gap([Q::integer(2), Q::new(3, 2)?])?;
        }
        [x, y] => print_gap([parse_rational(x)?, parse_rational(y)?])?,
        _ => {
            return Err(io::Error::other(
                "usage: placement_gap [x y]; coordinates are integers or n/d",
            )
            .into());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensor_geometry::expression::PlacementReplayError;

    #[test]
    fn exact_optimum_positive_gap_and_infeasible_placement() -> Result<(), Box<dyn Error>> {
        let middle = check([Q::integer(2), Q::ZERO])?;
        assert_eq!(
            (middle.lower, middle.upper, middle.gap_bound),
            (Q::integer(4), Q::integer(4), Q::ZERO)
        );
        assert!(middle.proves_attainment());
        let off = check([parse_rational("2")?, parse_rational("3/2")?])?;
        assert_eq!(
            (off.lower, off.upper, off.gap_bound),
            (Q::integer(4), Q::integer(5), Q::ONE)
        );
        assert!(!off.proves_attainment());
        let err = check([Q::ZERO; 2]).unwrap_err();
        assert!(matches!(
            err.downcast_ref(),
            Some(PlacementReplayError::Infeasible)
        ));
        assert!(parse_rational("1/0").is_err());
        Ok(())
    }
}
