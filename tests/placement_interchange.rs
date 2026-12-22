use std::num::{NonZeroU32, NonZeroU128};

use tensor_geometry::Point;
use tensor_geometry::expression::placement_interchange::{
    PlacementInterchangeError as Error, PlacementInterchangeLimits as Limits,
    PlacementInterchangeProblem as Problem, PlacementInterchangeResource as Resource,
    decode_placement_certificate, encode_placement_certificate, replay_placement_certificate,
};
use tensor_geometry::expression::{
    AnchoredCertificateError, AnchoredNodeWitness, AnchoredWitnessComponent, Arena, BlockTerm,
    CertificateArc, CertificateGroup, CertificateRational as Q, NodeId, Op, PlacementDomain,
    PlacementReplayError, RationalAnchor, RationalFreeSite, SiteId,
};

const EXTERNAL: &str = concat!(
    "tg-placement 1 distinct sites 2 0 1 anchors 2 0 0 1 0 1 1 4 1 0 1 ",
    "nodes 1 0 2 0 1 diagonal 2 free 0 components 1 1 1 1 1 2 ",
    "1 0 0 1 1 1 0 1 -1 1 0 1\n",
);

fn point(x: i128, y: i128) -> [Q; 2] {
    [Q::integer(x), Q::integer(y)]
}

fn arc_pair(positive: SiteId, negative: SiteId) -> Vec<CertificateArc> {
    vec![
        CertificateArc {
            end: point(0, 1),
            positive,
            negative,
        },
        CertificateArc {
            end: point(-1, 0),
            positive: negative,
            negative: positive,
        },
    ]
}

fn diagonal(cardinality: u32) -> Op {
    Op::Diagonal {
        cardinality: NonZeroU32::new(cardinality).unwrap(),
    }
}

fn copies(n: u128) -> NonZeroU128 {
    NonZeroU128::new(n).unwrap()
}

fn two_anchor() -> (Arena, NodeId, [RationalAnchor; 2]) {
    let mut arena = Arena::new(vec![
        Point::new(0.0, 0.0).unwrap(),
        Point::new(1.0, 0.0).unwrap(),
    ])
    .unwrap();
    let a = arena.site(0).unwrap();
    let b = arena.site(1).unwrap();
    let support = arena.placement(&[a, b]).unwrap();
    let root = arena.push(support, diagonal(2)).unwrap();
    let anchors = [
        RationalAnchor {
            site: a,
            point: point(0, 0),
        },
        RationalAnchor {
            site: b,
            point: point(4, 0),
        },
    ];
    (arena, root, anchors)
}

struct Chain {
    arena: Arena,
    root: NodeId,
    anchors: [RationalAnchor; 2],
    lower: [AnchoredWitnessComponent; 1],
    free: [RationalFreeSite; 1],
}

impl Chain {
    fn new(rebuilt: bool, power: u128, reverse: bool) -> Self {
        let coords = if rebuilt {
            [(1.0, 8.0), (-3.0, 4.0), (3.0, -6.0)]
        } else {
            [(0.0, 0.0), (2.0, 0.0), (4.0, 0.0)]
        };
        let mut arena = Arena::new(
            coords
                .into_iter()
                .map(|(x, y)| Point::new(x, y).unwrap())
                .collect(),
        )
        .unwrap();
        let [a, b, c] = std::array::from_fn(|i| arena.site(i).unwrap());
        let left = arena.placement(&[a, b]).unwrap();
        let right = arena.placement(&[b, c]).unwrap();
        let full = arena.placement(&[a, b, c]).unwrap();
        if rebuilt {
            // Different scoped IDs, same reachable graph and declared labels.
            arena.push(full, Op::Unit).unwrap();
        }
        let ab = arena.push(left, diagonal(2)).unwrap();
        let bc = arena.push(right, diagonal(2)).unwrap();
        let left = arena.push(full, Op::Lift { child: ab }).unwrap();
        let right = arena.push(full, Op::Lift { child: bc }).unwrap();
        let children = if reverse {
            vec![right, left]
        } else {
            vec![left, right]
        };
        let product = arena.push(full, Op::Product { children }).unwrap();
        let root = arena
            .push(
                full,
                Op::Power {
                    child: product,
                    copies: copies(power),
                },
            )
            .unwrap();
        Self {
            arena,
            root,
            anchors: [
                RationalAnchor {
                    site: a,
                    point: point(0, 0),
                },
                RationalAnchor {
                    site: c,
                    point: point(4, 0),
                },
            ],
            lower: [AnchoredWitnessComponent {
                weight: Q::ONE,
                nodes: vec![
                    AnchoredNodeWitness::Diagonal {
                        node: ab,
                        log2_lower: Q::ONE,
                        arcs: arc_pair(b, a),
                    },
                    AnchoredNodeWitness::Diagonal {
                        node: bc,
                        log2_lower: Q::ONE,
                        arcs: arc_pair(c, b),
                    },
                    AnchoredNodeWitness::Deterministic(left),
                    AnchoredNodeWitness::Deterministic(right),
                    AnchoredNodeWitness::Deterministic(product),
                    AnchoredNodeWitness::Deterministic(root),
                ],
            }],
            free: [RationalFreeSite {
                site: b,
                point: [Q::integer(2), Q::new(3, 2).unwrap()],
            }],
        }
    }

    fn problem(&self, domain: PlacementDomain) -> Problem<'_> {
        Problem {
            arena: &self.arena,
            root: self.root,
            anchors: &self.anchors,
            domain,
        }
    }
}

#[test]
fn externally_authored_golden_v1_has_exact_bound_and_canonical_round_trip() {
    let limits = Limits::default();
    let (arena, root, anchors) = two_anchor();
    // Caller order is not part of the binding; labels and exact points are.
    let anchors = [anchors[1], anchors[0]];
    let problem = Problem {
        arena: &arena,
        root,
        anchors: &anchors,
        domain: PlacementDomain::Distinct,
    };
    let decoded = decode_placement_certificate(problem, EXTERNAL, limits).unwrap();
    assert!(decoded.free_sites.is_empty());
    assert_eq!(decoded.components.len(), 1);
    let body = EXTERNAL.strip_prefix("tg-placement").unwrap();
    let canonical = format!("tensor-geometry-placement{body}");
    assert_eq!(
        encode_placement_certificate(problem, &decoded.components, &decoded.free_sites, limits)
            .unwrap(),
        canonical
    );
    let verified = replay_placement_certificate(problem, EXTERNAL, limits).unwrap();
    assert_eq!(
        replay_placement_certificate(problem, &canonical, limits).unwrap(),
        verified
    );
    assert_eq!(
        (verified.lower, verified.upper, verified.gap_bound),
        (Q::integer(4), Q::integer(4), Q::ZERO)
    );
    assert!(verified.proves_attainment());

    let multiline = EXTERNAL
        .split_ascii_whitespace()
        .collect::<Vec<_>>()
        .join("\t\r\n");
    assert_eq!(
        replay_placement_certificate(problem, &multiline, limits).unwrap(),
        verified
    );
}

#[test]
fn reconstruction_uses_scoped_plan_ids_but_not_placeholder_geometry() {
    let limits = Limits::default();
    let sender = Chain::new(false, 2, false);
    let receiver = Chain::new(true, 2, false);
    let domain = PlacementDomain::Distinct;
    assert_ne!(sender.root.index(), receiver.root.index());
    let text =
        encode_placement_certificate(sender.problem(domain), &sender.lower, &sender.free, limits)
            .unwrap();
    let witness = decode_placement_certificate(receiver.problem(domain), &text, limits).unwrap();
    assert_eq!(witness.free_sites, receiver.free);
    assert_eq!(
        encode_placement_certificate(
            receiver.problem(domain),
            &witness.components,
            &witness.free_sites,
            limits
        )
        .unwrap(),
        text
    );
    let gap = replay_placement_certificate(receiver.problem(domain), &text, limits).unwrap();
    assert_eq!(
        (gap.lower, gap.upper, gap.gap_bound),
        (Q::integer(8), Q::integer(10), Q::integer(2))
    );
    assert!(!gap.proves_attainment());
}

#[test]
fn structural_binding_rejects_graph_labels_coordinates_and_domain_mutation() {
    let limits = Limits::default();
    let original = Chain::new(false, 2, false);
    let domain = PlacementDomain::Distinct;
    let problem = original.problem(domain);
    let text =
        encode_placement_certificate(problem, &original.lower, &original.free, limits).unwrap();
    for other in [Chain::new(false, 3, false), Chain::new(false, 2, true)] {
        assert!(matches!(
            replay_placement_certificate(other.problem(domain), &text, limits),
            Err(Error::ProblemMismatch)
        ));
    }
    let mut anchors = original.anchors;
    anchors[1].point = point(5, 0);
    assert!(matches!(
        replay_placement_certificate(
            Problem {
                anchors: &anchors,
                ..problem
            },
            &text,
            limits
        ),
        Err(Error::ProblemMismatch)
    ));
    let other = Chain::new(true, 2, false);
    assert!(matches!(
        replay_placement_certificate(
            Problem {
                anchors: &other.anchors,
                ..problem
            },
            &text,
            limits
        ),
        Err(Error::ProblemMismatch)
    ));
    assert!(matches!(
        replay_placement_certificate(
            original.problem(PlacementDomain::CollisionRelaxed),
            &text,
            limits
        ),
        Err(Error::ProblemMismatch)
    ));

    for (before, after) in [
        ("sites 3 0 1 2", "sites 3 0 1 3"),
        ("diagonal 2", "diagonal 3"),
        ("2 0 1 diagonal", "2 0 2 diagonal"),
        ("product 2 2 3", "product 2 2 2"),
        ("power 4 2", "power 4 3"),
    ] {
        let altered = text.replacen(before, after, 1);
        assert_ne!(altered, text);
        assert!(matches!(
            replay_placement_certificate(problem, &altered, limits),
            Err(Error::ProblemMismatch)
        ));
    }
    let altered = text.replacen("free 1 1", "free 1 0", 1);
    assert_ne!(altered, text);
    assert!(matches!(
        replay_placement_certificate(problem, &altered, limits),
        Err(Error::WitnessShape)
    ));
}

#[test]
fn feasibility_domain_is_mathematical_not_a_file_claim() {
    let limits = Limits::default();
    let mut chain = Chain::new(false, 1, false);
    chain.free[0].point = point(0, 0); // Free site on its left anchor.
    let distinct = chain.problem(PlacementDomain::Distinct);
    let relaxed = chain.problem(PlacementDomain::CollisionRelaxed);
    let bad = encode_placement_certificate(distinct, &chain.lower, &chain.free, limits).unwrap();
    assert!(matches!(
        replay_placement_certificate(distinct, &bad, limits),
        Err(Error::Replay(PlacementReplayError::Infeasible))
    ));
    let allowed = encode_placement_certificate(relaxed, &chain.lower, &chain.free, limits).unwrap();
    let gap = replay_placement_certificate(relaxed, &allowed, limits).unwrap();
    assert_eq!((gap.lower, gap.upper), (Q::integer(4), Q::integer(4)));
    assert!(matches!(
        replay_placement_certificate(distinct, &allowed, limits),
        Err(Error::ProblemMismatch)
    ));
}

#[test]
fn counted_mixture_round_trip_and_second_counted_node_is_unsupported() {
    let limits = Limits::default();
    let (mut arena, _, anchors) = two_anchor();
    let [a, b] = [anchors[0].site, anchors[1].site];
    let place = arena.placement(&[a, b]).unwrap();
    let unit = arena.push(place, Op::Unit).unwrap();
    let first = arena
        .push(
            place,
            Op::BlockSum {
                terms: vec![BlockTerm {
                    child: unit,
                    copies: copies(2),
                }],
            },
        )
        .unwrap();
    let component = AnchoredWitnessComponent {
        weight: Q::new(1, 2).unwrap(),
        nodes: vec![
            AnchoredNodeWitness::Deterministic(unit),
            AnchoredNodeWitness::BlockSum {
                node: first,
                groups: vec![CertificateGroup {
                    probability: Q::ONE,
                    log2_lower: Q::ONE,
                }],
                arcs: arc_pair(b, a),
            },
        ],
    };
    let components = [component.clone(), component];
    let second = arena
        .push(
            place,
            Op::BlockSum {
                terms: vec![BlockTerm {
                    child: first,
                    copies: copies(3),
                }],
            },
        )
        .unwrap();
    let problem = Problem {
        arena: &arena,
        root: first,
        anchors: &anchors,
        domain: PlacementDomain::Distinct,
    };
    let text = encode_placement_certificate(problem, &components, &[], limits).unwrap();
    let expected = decode_placement_certificate(problem, &text, limits).unwrap();
    assert_eq!(expected.components.len(), 2);
    assert_eq!(expected.components[0].weight, Q::new(1, 2).unwrap());
    assert_eq!(
        encode_placement_certificate(problem, &expected.components, &expected.free_sites, limits)
            .unwrap(),
        text
    );
    assert!(
        replay_placement_certificate(problem, &text, limits)
            .unwrap()
            .proves_attainment()
    );
    let unsupported = Problem {
        root: second,
        ..problem
    };
    assert!(
        matches!(encode_placement_certificate(unsupported, &components, &[], limits), Err(Error::UnsupportedExpression(id)) if id == second)
    );
    assert!(
        matches!(replay_placement_certificate(unsupported, &text, limits), Err(Error::UnsupportedExpression(id)) if id == second)
    );
}

#[test]
fn parser_is_not_a_verifier_and_has_no_claimed_endpoint_fields() {
    let limits = Limits::default();
    let (arena, root, anchors) = two_anchor();
    let problem = Problem {
        arena: &arena,
        root,
        anchors: &anchors,
        domain: PlacementDomain::Distinct,
    };
    let bad = EXTERNAL.replace("components 1 1 1 1 1 2", "components 1 1 1 2 1 2");
    assert_ne!(bad, EXTERNAL);
    assert!(decode_placement_certificate(problem, &bad, limits).is_ok());
    assert!(matches!(
        replay_placement_certificate(problem, &bad, limits),
        Err(Error::Replay(PlacementReplayError::Lower(AnchoredCertificateError::LogBound(id))))
            if id == root
    ));
    assert!(matches!(
        replay_placement_certificate(
            problem,
            &format!("{EXTERNAL} lower 7 upper 7 gap 0"),
            limits
        ),
        Err(Error::Malformed { .. })
    ));
}

#[test]
fn format_names_are_case_sensitive_and_share_one_version() {
    let limits = Limits::default();
    let (arena, root, anchors) = two_anchor();
    let problem = Problem {
        arena: &arena,
        root,
        anchors: &anchors,
        domain: PlacementDomain::Distinct,
    };
    for text in ["tensor-geometry-placement 2", "tg-placement 2"] {
        assert!(matches!(
            decode_placement_certificate(problem, text, limits),
            Err(Error::UnsupportedVersion(2))
        ));
    }
    for text in [
        "Tensor-geometry-placement 1",
        "TG-placement 1",
        "tensor-geometry-placement-other 1",
        "tensor-geometry-linear-algebra 1",
    ] {
        assert!(matches!(
            decode_placement_certificate(problem, text, limits),
            Err(Error::Malformed { token: 0 })
        ));
    }
}

#[test]
fn malformed_tokens_and_limits_refuse_untrusted_sizes() {
    let limits = Limits::default();
    let (arena, root, anchors) = two_anchor();
    let problem = Problem {
        arena: &arena,
        root,
        anchors: &anchors,
        domain: PlacementDomain::Distinct,
    };
    let first = "components 1 1 1 1 1 2";
    for altered in [
        EXTERNAL.replace(first, "components 1 01 1 1 1 2"),
        EXTERNAL.replace(first, "components 1 -0 1 1 1 2"),
        EXTERNAL.replace(first, "components 1 1 0 1 1 2"),
        EXTERNAL.replace(first, "components 1 2 2 1 1 2"),
        EXTERNAL.replace(
            first,
            "components 1 170141183460469231731687303715884105728 1 1 1 2",
        ),
        EXTERNAL.replace(first, "components 1 é 1 1 1 2"),
        EXTERNAL[..EXTERNAL.len() - 3].to_owned(),
    ] {
        assert_ne!(altered, EXTERNAL);
        assert!(matches!(
            decode_placement_certificate(problem, &altered, limits),
            Err(Error::Malformed { .. })
        ));
    }
    let altered = EXTERNAL.replace(first, "components 1 1 1 1 1 9999999");
    assert!(matches!(
        decode_placement_certificate(problem, &altered, limits),
        Err(Error::LimitExceeded(Resource::Items))
    ));
    let altered = EXTERNAL.replace(first, "components 9999999 1 1 1 1 2");
    assert!(matches!(
        decode_placement_certificate(problem, &altered, limits),
        Err(Error::LimitExceeded(Resource::Items))
    ));

    let witness = decode_placement_certificate(problem, EXTERNAL, limits).unwrap();
    for (caps, resource) in [
        (
            Limits {
                max_bytes: EXTERNAL.len() - 1,
                ..limits
            },
            Resource::Bytes,
        ),
        (
            Limits {
                max_tokens: 4,
                ..limits
            },
            Resource::Tokens,
        ),
        (
            Limits {
                max_token_bytes: 3,
                ..limits
            },
            Resource::TokenBytes,
        ),
        (
            Limits {
                max_items: 1,
                ..limits
            },
            Resource::Items,
        ),
        (
            Limits {
                max_work: 0,
                ..limits
            },
            Resource::Work,
        ),
    ] {
        assert!(
            matches!(decode_placement_certificate(problem, EXTERNAL, caps), Err(Error::LimitExceeded(r)) if r == resource)
        );
        assert!(matches!(
            encode_placement_certificate(problem, &witness.components, &witness.free_sites, caps),
            Err(Error::LimitExceeded(r)) if r == resource
        ));
    }
}

#[test]
fn full_fixed_width_rationals_round_trip_without_claiming_replay_success() {
    let limits = Limits::default();
    let mut chain = Chain::new(false, 1, false);
    chain.free[0].point = [Q::integer(i128::MIN), Q::new(1, i128::MAX).unwrap()];
    let problem = chain.problem(PlacementDomain::Distinct);
    let text = encode_placement_certificate(problem, &chain.lower, &chain.free, limits).unwrap();
    let witness = decode_placement_certificate(problem, &text, limits).unwrap();
    assert_eq!(witness.free_sites, chain.free);
    assert!(matches!(
        replay_placement_certificate(problem, &text, limits),
        Err(Error::Replay(_))
    ));
    let narrow_token = Limits {
        max_token_bytes: 39,
        ..limits
    };
    assert!(matches!(
        decode_placement_certificate(problem, &text, narrow_token),
        Err(Error::LimitExceeded(Resource::TokenBytes))
    ));
    assert!(matches!(
        encode_placement_certificate(problem, &chain.lower, &chain.free, narrow_token),
        Err(Error::LimitExceeded(Resource::TokenBytes))
    ));
}

#[test]
fn released_placement_texts_replay_and_upgrade_without_changing_the_certificate() {
    const LEGACY: &str = include_str!("fixtures/certificate-interchange/placement-0.10.0.txt");
    const CANONICAL: &str = include_str!("fixtures/certificate-interchange/placement-0.11.0.txt");
    let mut arena = Arena::new(vec![
        Point::new(0.0, 0.0).unwrap(),
        Point::new(2.0, 0.0).unwrap(),
        Point::new(4.0, 0.0).unwrap(),
    ])
    .unwrap();
    let [a, b, c] = std::array::from_fn(|i| arena.site(i).unwrap());
    let ab = arena.placement(&[a, b]).unwrap();
    let bc = arena.placement(&[b, c]).unwrap();
    let all = arena.placement(&[a, b, c]).unwrap();
    let left = arena.push(ab, diagonal(2)).unwrap();
    let right = arena.push(bc, diagonal(2)).unwrap();
    let root = arena
        .push(
            all,
            Op::Product {
                children: vec![left, right],
            },
        )
        .unwrap();
    let anchors = [
        RationalAnchor {
            site: a,
            point: point(0, 0),
        },
        RationalAnchor {
            site: c,
            point: point(4, 0),
        },
    ];
    let problem = Problem {
        arena: &arena,
        root,
        anchors: &anchors,
        domain: PlacementDomain::Distinct,
    };
    let default = Limits::default();
    let expected = replay_placement_certificate(problem, CANONICAL, default).unwrap();
    assert_eq!(
        (expected.lower, expected.upper, expected.gap_bound),
        (Q::integer(4), Q::integer(5), Q::ONE)
    );
    assert!(!expected.proves_attainment());
    for text in [LEGACY, CANONICAL] {
        let limits = Limits {
            max_bytes: text.len(),
            ..default
        };
        let decoded = decode_placement_certificate(problem, text, limits).unwrap();
        assert_eq!(
            decoded.free_sites,
            [RationalFreeSite {
                site: b,
                point: [Q::integer(2), Q::new(3, 2).unwrap()]
            }]
        );
        assert_eq!(
            replay_placement_certificate(problem, text, limits).unwrap(),
            expected
        );
        let canonical = encode_placement_certificate(
            problem,
            &decoded.components,
            &decoded.free_sites,
            default,
        )
        .unwrap();
        assert_eq!(canonical, CANONICAL.replace("\r\n", "\n"));
        assert!(matches!(
            replay_placement_certificate(
                problem,
                text,
                Limits {
                    max_bytes: text.len() - 1,
                    ..default
                }
            ),
            Err(Error::LimitExceeded(Resource::Bytes))
        ));
        if text == LEGACY {
            // The alias remains readable under its old budget, but a longer
            // canonical header must not sneak past the same output byte cap.
            assert!(matches!(
                encode_placement_certificate(
                    problem,
                    &decoded.components,
                    &decoded.free_sites,
                    limits
                ),
                Err(Error::LimitExceeded(Resource::Bytes))
            ));
        }
    }

    assert!(matches!(
        replay_placement_certificate(
            problem,
            &CANONICAL.replacen(" 1 distinct", " 2 distinct", 1),
            default
        ),
        Err(Error::UnsupportedVersion(2))
    ));
    assert!(matches!(
        replay_placement_certificate(problem, &LEGACY.replacen("distinct", "relaxed", 1), default),
        Err(Error::ProblemMismatch)
    ));
    let false_log = CANONICAL.replacen("components 1 1 1 1 1 2", "components 1 1 1 2 1 2", 1);
    assert_ne!(false_log, CANONICAL);
    assert!(decode_placement_certificate(problem, &false_log, default).is_ok());
    assert!(matches!(
        replay_placement_certificate(problem, &false_log, default),
        Err(Error::Replay(_))
    ));
}
