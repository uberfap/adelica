//! Write a v1 placement certificate or replay one produced by an external solver.
//!
//! The writer emits `tensor-geometry-placement 1`. Use `--emit` to write the
//! text to `placement-certificate.txt` and `--check placement-certificate.txt`
//! to replay it for the same problem.

use std::{
    env,
    error::Error,
    fs::File,
    io::{self, Read},
    num::NonZeroU32,
};

use tensor_geometry::Point;
use tensor_geometry::expression::placement_interchange::{
    PlacementInterchangeLimits, PlacementInterchangeProblem, encode_placement_certificate,
    replay_placement_certificate,
};
use tensor_geometry::expression::{
    AnchoredNodeWitness, AnchoredWitnessComponent, Arena, CertificateArc, CertificateRational as Q,
    Op, PlacementDomain, RationalAnchor, RationalFreeSite, SiteId,
};

fn arc_pair(positive: SiteId, negative: SiteId) -> Vec<CertificateArc> {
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

fn main() -> Result<(), Box<dyn Error>> {
    let limits = PlacementInterchangeLimits::default();
    let mut arena = Arena::new(vec![
        Point::new(0.0, 0.0).unwrap(),
        Point::new(2.0, 0.0).unwrap(),
        Point::new(4.0, 0.0).unwrap(),
    ])?;
    let (a, b, c) = (arena.site(0)?, arena.site(1)?, arena.site(2)?);
    let ab = arena.placement(&[a, b])?;
    let bc = arena.placement(&[b, c])?;
    let all = arena.placement(&[a, b, c])?;
    let wire = Op::Diagonal {
        cardinality: NonZeroU32::new(2).unwrap(),
    };
    let left = arena.push(ab, wire.clone())?;
    let right = arena.push(bc, wire)?;
    let root = arena.push(
        all,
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
    let problem = PlacementInterchangeProblem {
        arena: &arena,
        root,
        anchors: &anchors,
        domain: PlacementDomain::Distinct,
    };
    let witness = [AnchoredWitnessComponent {
        weight: Q::ONE,
        nodes: vec![
            AnchoredNodeWitness::Diagonal {
                node: left,
                log2_lower: Q::ONE,
                arcs: arc_pair(b, a),
            },
            AnchoredNodeWitness::Diagonal {
                node: right,
                log2_lower: Q::ONE,
                arcs: arc_pair(c, b),
            },
            AnchoredNodeWitness::Deterministic(root),
        ],
    }];
    let free = [RationalFreeSite {
        site: b,
        point: [Q::integer(2), Q::new(3, 2)?],
    }];
    let args: Vec<_> = env::args_os().skip(1).collect();
    let text = match args.as_slice() {
        [] => encode_placement_certificate(problem, &witness, &free, limits)?,
        [flag] if flag == "--emit" => {
            print!(
                "{}",
                encode_placement_certificate(problem, &witness, &free, limits)?
            );
            return Ok(());
        }
        [flag, file] if flag == "--check" => {
            let mut text = String::new();
            File::open(file)?
                .take(limits.max_bytes as u64 + 1)
                .read_to_string(&mut text)?;
            if text.len() > limits.max_bytes {
                return Err(io::Error::other("placement certificate file is too large").into());
            }
            text
        }
        _ => {
            return Err(
                io::Error::other("usage: placement_interchange [--emit | --check FILE]").into(),
            );
        }
    };
    let bounds = replay_placement_certificate(problem, &text, limits)?;
    if args.is_empty() {
        assert_eq!(
            (bounds.lower, bounds.upper, bounds.gap_bound),
            (Q::integer(4), Q::integer(5), Q::ONE)
        );
    }
    println!(
        "certified lower={}, feasible upper={}, gap ≤ {}",
        bounds.lower, bounds.upper, bounds.gap_bound
    );
    Ok(())
}
