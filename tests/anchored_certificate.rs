use std::num::{NonZeroU32, NonZeroU128};
use tensor_geometry::Point;
use tensor_geometry::expression::{
    AnchoredCertificateError as Error, AnchoredCertificateLimits as Limits,
    AnchoredNodeWitness as Local, AnchoredWitnessComponent as Component, Arena, BlockTerm,
    CertificateArc as Arc, CertificateGroup as Group, CertificateRational as Q, NodeId, Op,
    RationalAnchor as Anchor, SiteId, verify_anchored_lower_bound as verify,
};

fn q(n: i128, d: i128) -> Q {
    Q::new(n, d).unwrap()
}

fn axis(positive: SiteId, negative: SiteId) -> Vec<Arc> {
    vec![
        Arc {
            end: [Q::ZERO, Q::ONE],
            positive,
            negative,
        },
        Arc {
            end: [Q::integer(-1), Q::ZERO],
            positive: negative,
            negative: positive,
        },
    ]
}

fn p(x: f64, y: f64) -> Point {
    Point::new(x, y).unwrap()
}

struct Fixture {
    arena: Arena,
    sites: [SiteId; 3],
    root: NodeId,
    policy: Component,
    anchors: [Anchor; 2],
}

fn fixture(interior: bool, site_b: Point) -> Fixture {
    let mut arena = Arena::new(vec![p(0., 0.), site_b, p(8., 0.)]).unwrap();
    let sites = std::array::from_fn(|i| arena.site(i).unwrap());
    let [a, b, c] = sites;
    let left = arena.placement(&[a, b]).unwrap();
    let right = arena.placement(&[b, c]).unwrap();
    let full = arena.placement(&sites).unwrap();
    let wire = |n| Op::Diagonal {
        cardinality: NonZeroU32::new(n).unwrap(),
    };
    let copies = |n| NonZeroU128::new(n).unwrap();
    let ab = arena.push(left, wire(2)).unwrap();
    let bc = arena
        .push(right, wire(if interior { 8 } else { 2 }))
        .unwrap();
    let abl = arena.push(full, Op::Lift { child: ab }).unwrap();
    let bcl = arena.push(full, Op::Lift { child: bc }).unwrap();
    let root = arena
        .push(
            full,
            Op::BlockSum {
                terms: vec![
                    BlockTerm {
                        child: abl,
                        copies: copies(if interior { 3 } else { 1 }),
                    },
                    BlockTerm {
                        child: bcl,
                        copies: copies(if interior { 1 } else { 2 }),
                    },
                ],
            },
        )
        .unwrap();
    let groups = if interior {
        vec![
            Group {
                probability: q(3, 4),
                log2_lower: Q::integer(2),
            },
            Group {
                probability: q(1, 4),
                log2_lower: Q::integer(2),
            },
        ]
    } else {
        vec![
            Group {
                probability: q(1, 2),
                log2_lower: Q::ONE,
            },
            Group {
                probability: q(1, 2),
                log2_lower: Q::integer(2),
            },
        ]
    };
    let policy = Component {
        weight: Q::ONE,
        nodes: vec![
            Local::Diagonal {
                node: ab,
                log2_lower: Q::ONE,
                arcs: axis(b, a),
            },
            Local::Diagonal {
                node: bc,
                log2_lower: Q::integer(if interior { 3 } else { 1 }),
                arcs: axis(c, b),
            },
            Local::Deterministic(abl),
            Local::Deterministic(bcl),
            Local::BlockSum {
                node: root,
                groups,
                arcs: axis(c, a),
            },
        ],
    };
    let anchors = [
        Anchor {
            site: a,
            point: [Q::ZERO, Q::ZERO],
        },
        Anchor {
            site: c,
            point: [Q::integer(8), Q::ZERO],
        },
    ];
    Fixture {
        arena,
        sites,
        root,
        policy,
        anchors,
    }
}

#[test]
fn asymmetric_optimum_is_attained_at_22() {
    let f = fixture(true, p(6., 0.));
    assert_eq!(
        verify(&f.arena, f.root, &f.anchors, &[f.policy], Limits::default()).unwrap(),
        Q::integer(22)
    );
    // At B=(6,0), wire heights are both 6 and scale is 8.
    // The true root height is 6 + 8*log2(3+1), exactly 22.
    assert_eq!(f.arena.plan(&[f.root]).unwrap().evaluate().unwrap(), [22.]);
    let off_axis = fixture(true, p(6., 1.));
    assert!(
        off_axis
            .arena
            .plan(&[off_axis.root])
            .unwrap()
            .evaluate()
            .unwrap()[0]
            > 22.
    );
}

#[test]
fn sixteen_is_an_infimum_not_an_admissible_minimum() {
    let f = fixture(false, p(5., 1.));
    assert_eq!(
        verify(&f.arena, f.root, &f.anchors, &[f.policy], Limits::default()).unwrap(),
        Q::integer(16)
    );
    // Binary wire heights at B=C would be 8 and 0, and the scale
    // remains 8, giving 8*log2(2+2)=16. The exact equality argument
    // in the proof note excludes every other position. Cross-check
    // approaching C in the existing distinct-coordinate evaluator.
    assert!(Arena::new(vec![p(0., 0.), p(8., 0.), p(8., 0.)]).is_err());
    let mut previous = f64::INFINITY;
    for k in 1..=12 {
        let g = fixture(false, p(8. - 2_f64.powi(-k), 0.));
        let height = g.arena.plan(&[g.root]).unwrap().evaluate().unwrap()[0];
        assert!((16. ..previous).contains(&height));
        previous = height;
    }
    assert!(previous - 16. < 1e-8);
}

#[test]
fn shared_lifts_products_and_compressed_powers_accumulate_reach() {
    let mut f = fixture(true, p(6., 0.));
    let full = f.arena.placement(&f.sites).unwrap();
    let power = f
        .arena
        .push(
            full,
            Op::Power {
                child: f.root,
                copies: NonZeroU128::new(3).unwrap(),
            },
        )
        .unwrap();
    let unit = f.arena.push(full, Op::Unit).unwrap();
    let root = f
        .arena
        .push(
            full,
            Op::Product {
                children: vec![f.root, power, f.root, unit],
            },
        )
        .unwrap();
    f.policy
        .nodes
        .extend([power, unit, root].map(Local::Deterministic));
    assert_eq!(
        verify(&f.arena, root, &f.anchors, &[f.policy], Limits::default()).unwrap(),
        Q::integer(110)
    );
}

#[test]
fn mixture_balance_is_checked_after_mixing() {
    let mut arena = Arena::new(vec![p(0., 0.), p(3., 1.)]).unwrap();
    let a = arena.site(0).unwrap();
    let b = arena.site(1).unwrap();
    let edge = arena.placement(&[a, b]).unwrap();
    let node = arena
        .push(
            edge,
            Op::Diagonal {
                cardinality: NonZeroU32::new(2).unwrap(),
            },
        )
        .unwrap();
    let component = |to, from, weight| Component {
        weight,
        nodes: vec![Local::Diagonal {
            node,
            log2_lower: Q::ONE,
            arcs: axis(to, from),
        }],
    };
    let anchors = [Anchor {
        site: a,
        point: [Q::ZERO; 2],
    }];
    assert!(
        matches!(verify(&arena, node, &anchors, &[component(b, a, Q::ONE)], Limits::default()), Err(Error::Unbalanced(site)) if site == b)
    );
    let halves = [component(b, a, q(1, 2)), component(a, b, q(1, 2))];
    assert_eq!(
        verify(&arena, node, &anchors, &halves, Limits::default()).unwrap(),
        Q::ZERO
    );
}

#[test]
fn corrupted_arcs_logs_policies_and_ids_are_rejected() {
    let f = fixture(true, p(6., 0.));
    let mut wrong = f.policy.clone();
    if let Local::Diagonal { arcs, .. } = &mut wrong.nodes[0] {
        arcs[0].end = [Q::ZERO, q(99, 100)];
    } else {
        unreachable!()
    }
    assert!(matches!(
        verify(&f.arena, f.root, &f.anchors, &[wrong], Limits::default()),
        Err(Error::ArcPartition(_))
    ));
    let mut wrong = f.policy.clone();
    if let Local::Diagonal { log2_lower, .. } = &mut wrong.nodes[0] {
        *log2_lower = q(101, 100);
    }
    assert!(matches!(
        verify(&f.arena, f.root, &f.anchors, &[wrong], Limits::default()),
        Err(Error::LogBound(_))
    ));
    let mut wrong = f.policy.clone();
    if let Local::BlockSum { groups, .. } = &mut wrong.nodes[4] {
        groups[0].probability = q(1, 4);
        groups[0].log2_lower = Q::ZERO;
    }
    assert!(matches!(
        verify(&f.arena, f.root, &f.anchors, &[wrong], Limits::default()),
        Err(Error::BlockPolicy(_))
    ));
    let mut wrong = f.policy.clone();
    if let Local::Diagonal { arcs, .. } = &mut wrong.nodes[0] {
        arcs[0].positive = f.sites[2];
    }
    assert!(matches!(
        verify(&f.arena, f.root, &f.anchors, &[wrong], Limits::default()),
        Err(Error::ArcPartition(_))
    ));
    let mut wrong = f.policy.clone();
    wrong.nodes.swap(0, 1);
    assert!(matches!(
        verify(&f.arena, f.root, &f.anchors, &[wrong], Limits::default()),
        Err(Error::NodeWitness)
    ));
    let mut wrong = f.policy;
    wrong.weight = q(1, 2);
    assert!(matches!(
        verify(&f.arena, f.root, &f.anchors, &[wrong], Limits::default()),
        Err(Error::MixtureWeights)
    ));
}

#[test]
fn type_errors_distinguish_work_integer_and_rational_exhaustion() {
    let mut f = fixture(true, p(6., 0.));
    let cert = [f.policy.clone()];
    let low = Limits {
        max_sites: 2,
        ..Limits::default()
    };
    assert!(matches!(
        verify(&f.arena, f.root, &f.anchors, &cert, low),
        Err(Error::SiteLimit)
    ));
    let low = Limits {
        max_components: 0,
        ..Limits::default()
    };
    assert!(matches!(
        verify(&f.arena, f.root, &f.anchors, &cert, low),
        Err(Error::ComponentLimit)
    ));
    let low = Limits {
        max_log_exponent: 1,
        ..Limits::default()
    };
    assert!(matches!(
        verify(&f.arena, f.root, &f.anchors, &cert, low),
        Err(Error::LogExponentLimit)
    ));
    let mut low = Limits::default();
    low.exact.max_work = 5;
    assert!(matches!(
        verify(&f.arena, f.root, &f.anchors, &cert, low),
        Err(Error::Exact(_))
    ));
    let full = f.arena.placement(&f.sites).unwrap();
    let root = f
        .arena
        .push(
            full,
            Op::Power {
                child: f.root,
                copies: NonZeroU128::new(u128::MAX).unwrap(),
            },
        )
        .unwrap();
    f.policy.nodes.push(Local::Deterministic(root));
    assert!(matches!(
        verify(&f.arena, root, &f.anchors, &[f.policy], Limits::default()),
        Err(Error::RationalOverflow)
    ));
    assert!(matches!(Q::new(1, 0), Err(Error::InvalidDenominator)));
}

#[test]
fn anchors_and_geometry_are_scoped_to_the_root() {
    let f = fixture(true, p(5., 1.));
    let cert = [f.policy];
    let repeated = [f.anchors[0], f.anchors[0]];
    assert!(matches!(
        verify(&f.arena, f.root, &repeated, &cert, Limits::default()),
        Err(Error::Anchors)
    ));
    let same_point = [
        f.anchors[0],
        Anchor {
            point: f.anchors[0].point,
            ..f.anchors[1]
        },
    ];
    assert!(matches!(
        verify(&f.arena, f.root, &same_point, &cert, Limits::default()),
        Err(Error::Anchors)
    ));
    let scaled = [
        f.anchors[0],
        Anchor {
            point: [Q::integer(16), Q::ZERO],
            ..f.anchors[1]
        },
    ];
    // The topology comes from the arena; exact anchors (not its placeholder
    // coordinates) determine the certificate's query.
    assert_eq!(
        verify(&f.arena, f.root, &scaled, &cert, Limits::default()).unwrap(),
        Q::integer(44)
    );
    let foreign = Arena::new(vec![p(2., 2.)]).unwrap().site(0).unwrap();
    let bad = [Anchor {
        site: foreign,
        point: [Q::ZERO; 2],
    }];
    assert!(matches!(
        verify(&f.arena, f.root, &bad, &cert, Limits::default()),
        Err(Error::Anchors)
    ));
}

#[test]
fn rotated_force_and_fractional_log_proof() {
    let mut arena = Arena::new(vec![p(0., 0.), p(3., 4.)]).unwrap();
    let a = arena.site(0).unwrap();
    let b = arena.site(1).unwrap();
    let edge = arena.placement(&[a, b]).unwrap();
    let node = arena
        .push(
            edge,
            Op::Diagonal {
                cardinality: NonZeroU32::new(3).unwrap(),
            },
        )
        .unwrap();
    let anchors = [
        Anchor {
            site: a,
            point: [Q::ZERO; 2],
        },
        Anchor {
            site: b,
            point: [Q::integer(3), Q::integer(4)],
        },
    ];
    let witness = |log2_lower| Component {
        weight: Q::ONE,
        nodes: vec![Local::Diagonal {
            node,
            log2_lower,
            arcs: vec![
                Arc {
                    end: [q(-4, 5), q(3, 5)],
                    positive: b,
                    negative: a,
                },
                Arc {
                    end: [Q::integer(-1), Q::ZERO],
                    positive: a,
                    negative: b,
                },
            ],
        }],
    };
    assert_eq!(
        verify(
            &arena,
            node,
            &anchors,
            &[witness(q(3, 2))],
            Limits::default()
        )
        .unwrap(),
        q(15, 2)
    );
    assert!(matches!(
        verify(
            &arena,
            node,
            &anchors,
            &[witness(q(8, 5))],
            Limits::default()
        ),
        Err(Error::LogBound(_))
    ));
}

#[test]
#[ignore = "timing smoke: run with --release -- --ignored --nocapture"]
fn benchmark_small_verified_witnesses() {
    use std::{hint::black_box, time::Instant};
    let f = fixture(true, p(6., 0.));
    let g = fixture(false, p(5., 1.));
    for f in [f, g] {
        let cert = [f.policy];
        let start = Instant::now();
        for _ in 0..10_000 {
            black_box(
                verify(
                    black_box(&f.arena),
                    f.root,
                    &f.anchors,
                    &cert,
                    Limits::default(),
                )
                .unwrap(),
            );
        }
        println!(
            "small anchored witness: {:?} per verification",
            start.elapsed() / 10_000
        );
    }
}

#[test]
fn log_comparisons_keep_full_u128_multiplicities_and_typed_limb_errors() {
    use std::num::NonZeroUsize;
    use tensor_geometry::expression::InvariantError;

    let mut arena = Arena::new(vec![p(0., 0.), p(0., 1.)]).unwrap();
    let a = arena.site(0).unwrap();
    let b = arena.site(1).unwrap();
    let edge = arena.placement(&[a, b]).unwrap();
    let u = arena.push(edge, Op::Unit).unwrap();
    let root = arena
        .push(
            edge,
            Op::BlockSum {
                terms: vec![BlockTerm {
                    child: u,
                    copies: NonZeroU128::new(u128::MAX).unwrap(),
                }],
            },
        )
        .unwrap();
    let anchors = [
        Anchor {
            site: a,
            point: [Q::ZERO, Q::ZERO],
        },
        Anchor {
            site: b,
            point: [Q::ZERO, Q::ONE],
        },
    ];
    let witness = |bound| Component {
        weight: Q::ONE,
        nodes: vec![
            Local::Deterministic(u),
            Local::BlockSum {
                node: root,
                groups: vec![Group {
                    probability: Q::ONE,
                    log2_lower: Q::integer(bound),
                }],
                arcs: vec![Arc {
                    end: [Q::integer(-1), Q::ZERO],
                    positive: b,
                    negative: a,
                }],
            },
        ],
    };
    let mut cap = Limits::default();
    cap.exact.max_limbs = NonZeroUsize::new(4).unwrap();
    assert_eq!(
        verify(&arena, root, &anchors, &[witness(127)], cap).unwrap(),
        Q::integer(127)
    );
    assert!(matches!(
        verify(&arena, root, &anchors, &[witness(128)], cap),
        Err(Error::Exact(InvariantError::LimbLimit))
    ));
    assert!(
        matches!(verify(&arena, root, &anchors, &[witness(128)], Limits::default()), Err(Error::LogBound(id)) if id == root)
    );
}

#[test]
fn extreme_negative_lower_bound_is_exact_but_positive_overflow_is_rejected() {
    let mut arena = Arena::new(vec![p(0., 0.), p(0., 1.)]).unwrap();
    let a = arena.site(0).unwrap();
    let b = arena.site(1).unwrap();
    let edge = arena.placement(&[a, b]).unwrap();
    let wire = arena
        .push(
            edge,
            Op::Diagonal {
                cardinality: NonZeroU32::new(2).unwrap(),
            },
        )
        .unwrap();
    let anchors = [
        Anchor {
            site: a,
            point: [Q::ZERO; 2],
        },
        Anchor {
            site: b,
            point: [Q::ZERO, Q::integer(i128::MIN)],
        },
    ];
    let witness = |positive, negative| Component {
        weight: Q::ONE,
        nodes: vec![Local::Diagonal {
            node: wire,
            log2_lower: Q::ONE,
            arcs: vec![Arc {
                end: [Q::integer(-1), Q::ZERO],
                positive,
                negative,
            }],
        }],
    };
    assert_eq!(
        verify(&arena, wire, &anchors, &[witness(b, a)], Limits::default()).unwrap(),
        Q::integer(i128::MIN)
    );
    assert!(matches!(
        verify(&arena, wire, &anchors, &[witness(a, b)], Limits::default()),
        Err(Error::RationalOverflow)
    ));
}

fn two_wire_fixture() -> Fixture {
    let mut arena = Arena::new(vec![p(0., 0.), p(2., 1.), p(4., 0.)]).unwrap();
    let [a, b, c] = std::array::from_fn(|i| arena.site(i).unwrap());
    let left = arena.placement(&[a, b]).unwrap();
    let right = arena.placement(&[b, c]).unwrap();
    let full = arena.placement(&[a, b, c]).unwrap();
    let wire = Op::Diagonal {
        cardinality: NonZeroU32::new(2).unwrap(),
    };
    let ab = arena.push(left, wire.clone()).unwrap();
    let bc = arena.push(right, wire).unwrap();
    let abl = arena.push(full, Op::Lift { child: ab }).unwrap();
    let bcl = arena.push(full, Op::Lift { child: bc }).unwrap();
    let root = arena
        .push(
            full,
            Op::Product {
                children: vec![abl, bcl],
            },
        )
        .unwrap();
    let anchors = [
        Anchor {
            site: a,
            point: [Q::ZERO; 2],
        },
        Anchor {
            site: c,
            point: [Q::integer(4), Q::ZERO],
        },
    ];
    let policy = Component {
        weight: Q::ONE,
        nodes: vec![
            Local::Diagonal {
                node: ab,
                log2_lower: Q::ONE,
                arcs: axis(b, a),
            },
            Local::Diagonal {
                node: bc,
                log2_lower: Q::ONE,
                arcs: axis(c, b),
            },
            Local::Deterministic(abl),
            Local::Deterministic(bcl),
            Local::Deterministic(root),
        ],
    };
    Fixture {
        arena,
        sites: [a, b, c],
        root,
        policy,
        anchors,
    }
}

#[test]
fn replay_checks_attainment_gap_and_collision_policy() {
    use tensor_geometry::expression::{
        PlacementDomain, PlacementReplayError, RationalFreeSite, verify_anchored_placement_gap,
    };
    let Fixture {
        arena,
        sites: [_, b, _],
        root,
        policy,
        anchors,
    } = two_wire_fixture();
    let lower = [policy];
    let replay = |point, domain| {
        verify_anchored_placement_gap(
            &arena,
            root,
            &anchors,
            &lower,
            &[RationalFreeSite { site: b, point }],
            domain,
            Limits::default(),
        )
    };
    for domain in [PlacementDomain::Distinct, PlacementDomain::CollisionRelaxed] {
        let middle = replay([Q::integer(2), Q::ZERO], domain).unwrap();
        assert_eq!(middle.lower, Q::integer(4));
        assert_eq!(middle.upper, Q::integer(4));
        assert!(middle.proves_attainment());
        let off_axis = replay([Q::integer(2), Q::ONE], domain).unwrap();
        let n = off_axis.upper.numerator();
        let d = off_axis.upper.denominator();
        assert!(n * n >= 20 * d * d);
        assert!(n * 1000 < 4473 * d);
        assert!(!off_axis.proves_attainment());
        assert_eq!(off_axis.gap_bound, q(n - 4 * d, d));
    }
    assert!(matches!(
        replay([Q::ZERO; 2], PlacementDomain::Distinct),
        Err(PlacementReplayError::Infeasible)
    ));
    assert!(
        replay([Q::ZERO; 2], PlacementDomain::CollisionRelaxed)
            .unwrap()
            .proves_attainment()
    );

    let too_small = Limits {
        exact: tensor_geometry::expression::InvariantLimits {
            max_work: 0,
            ..Limits::default().exact
        },
        ..Limits::default()
    };
    assert!(matches!(
        verify_anchored_placement_gap(
            &arena,
            root,
            &anchors,
            &lower,
            &[RationalFreeSite {
                site: b,
                point: [Q::integer(2), Q::ZERO]
            }],
            PlacementDomain::Distinct,
            too_small,
        ),
        Err(PlacementReplayError::Lower(Error::Exact(_)))
    ));
}

#[test]
fn bounded_single_site_search_preserves_certificates_and_budgets() {
    use tensor_geometry::expression::{
        PlacementDomain, PlacementReplayError, RationalFreeSite, SingleSiteSearchError,
        SingleSiteSearchOptions, SingleSiteSearchStop, search_anchored_single_site_gap,
        verify_anchored_placement_gap,
    };
    let Fixture {
        arena,
        sites: [_, b, _],
        root,
        policy,
        anchors,
    } = two_wire_fixture();
    let lower = [policy];
    let opts = SingleSiteSearchOptions {
        initial: RationalFreeSite {
            site: b,
            point: [Q::integer(2), Q::integer(2)],
        },
        step: Q::ONE,
        max_evaluations: std::num::NonZeroUsize::new(30).unwrap(),
        domain: PlacementDomain::Distinct,
        limits: Limits::default(),
    };
    let optimize = |opts| search_anchored_single_site_gap(&arena, root, &anchors, &lower, opts);
    let done = optimize(opts).unwrap();
    assert_eq!(done.stop, SingleSiteSearchStop::ProvedAttainment);
    assert!(done.verified.proves_attainment());
    assert_eq!(done.verified.upper, Q::integer(4));
    assert_eq!(done.placement.point[1], Q::ZERO);
    assert_eq!(
        verify_anchored_placement_gap(
            &arena,
            root,
            &anchors,
            &lower,
            &[done.placement],
            opts.domain,
            opts.limits
        )
        .unwrap(),
        done.verified
    );
    let capped = optimize(SingleSiteSearchOptions {
        max_evaluations: std::num::NonZeroUsize::new(1).unwrap(),
        ..opts
    })
    .unwrap();
    assert_eq!(capped.stop, SingleSiteSearchStop::EvaluationLimit);
    assert_eq!(capped.evaluations, 1);
    assert!(!capped.verified.proves_attainment());

    // A unit step cannot improve (2,1/2), even at its mirror image.
    // Halving the step is essential; trying nine upper evaluations
    // reaches the midpoint precisely on the final allowed evaluation.
    let small_offset = SingleSiteSearchOptions {
        initial: RationalFreeSite {
            site: b,
            point: [Q::integer(2), q(1, 2)],
        },
        max_evaluations: std::num::NonZeroUsize::new(5).unwrap(),
        ..opts
    };
    let stalled = optimize(small_offset).unwrap();
    assert_eq!(stalled.stop, SingleSiteSearchStop::EvaluationLimit);
    assert_eq!(stalled.evaluations, 5);
    assert_eq!(stalled.placement, small_offset.initial);
    let refined = optimize(SingleSiteSearchOptions {
        max_evaluations: std::num::NonZeroUsize::new(9).unwrap(),
        ..small_offset
    })
    .unwrap();
    assert_eq!(refined.stop, SingleSiteSearchStop::ProvedAttainment);
    assert_eq!(refined.evaluations, 9);
    assert_eq!(refined.placement.point, [Q::integer(2), Q::ZERO]);

    // The last neighbor of (0,1) collides with A. It consumes one
    // attempted evaluation and cannot replace a feasible best.
    let edge = SingleSiteSearchOptions {
        initial: RationalFreeSite {
            site: b,
            point: [Q::ZERO, Q::ONE],
        },
        max_evaluations: std::num::NonZeroUsize::new(5).unwrap(),
        ..opts
    };
    let distinct = optimize(edge).unwrap();
    assert_eq!(distinct.stop, SingleSiteSearchStop::EvaluationLimit);
    assert_eq!(distinct.evaluations, 5);
    assert_eq!(distinct.placement.point, [Q::ONE, Q::ONE]);
    let relaxed = optimize(SingleSiteSearchOptions {
        domain: PlacementDomain::CollisionRelaxed,
        ..edge
    })
    .unwrap();
    assert_eq!(relaxed.evaluations, 5);
    assert_eq!(relaxed.stop, SingleSiteSearchStop::ProvedAttainment);
    assert_eq!(relaxed.placement.point, [Q::ZERO; 2]);

    assert!(matches!(
        optimize(SingleSiteSearchOptions {
            step: Q::integer(i128::MAX),
            ..opts
        }),
        Err(SingleSiteSearchError::Arithmetic(Error::RationalOverflow))
    ));
    assert!(matches!(
        optimize(SingleSiteSearchOptions {
            step: Q::ZERO,
            ..opts
        }),
        Err(SingleSiteSearchError::InvalidStep)
    ));
    assert!(matches!(
        optimize(SingleSiteSearchOptions {
            initial: RationalFreeSite {
                site: b,
                point: [Q::ZERO; 2]
            },
            ..opts
        }),
        Err(SingleSiteSearchError::Replay(
            PlacementReplayError::Infeasible
        ))
    ));
}

#[test]
fn replay_certifies_one_counted_block_at_exact_optimum() {
    use tensor_geometry::expression::{
        PlacementDomain, RationalFreeSite, verify_anchored_placement_gap,
    };
    let f = fixture(true, p(6., 0.));
    let result = verify_anchored_placement_gap(
        &f.arena,
        f.root,
        &f.anchors,
        &[f.policy],
        &[RationalFreeSite {
            site: f.sites[1],
            point: [Q::integer(6), Q::ZERO],
        }],
        PlacementDomain::Distinct,
        Limits::default(),
    )
    .unwrap();
    assert_eq!(result.lower, Q::integer(22));
    assert_eq!(result.upper, Q::integer(22));
    assert!(result.proves_attainment());
}

#[test]
fn replay_rejects_a_second_reachable_counted_block() {
    use tensor_geometry::expression::{
        PlacementDomain, PlacementReplayError, RationalFreeSite, verify_anchored_placement_gap,
    };
    let mut f = fixture(true, p(6., 0.));
    let full = f.arena.placement(&f.sites).unwrap();
    let outer = f
        .arena
        .push(
            full,
            Op::BlockSum {
                terms: vec![BlockTerm {
                    child: f.root,
                    copies: NonZeroU128::new(1).unwrap(),
                }],
            },
        )
        .unwrap();
    f.policy.nodes.push(Local::BlockSum {
        node: outer,
        groups: vec![Group {
            probability: Q::ONE,
            log2_lower: Q::ZERO,
        }],
        arcs: vec![],
    });
    let outcome = verify_anchored_placement_gap(
        &f.arena,
        outer,
        &f.anchors,
        &[f.policy],
        &[RationalFreeSite {
            site: f.sites[1],
            point: [Q::integer(6), Q::ZERO],
        }],
        PlacementDomain::Distinct,
        Limits::default(),
    );
    assert!(matches!(outcome, Err(PlacementReplayError::Unsupported(node)) if node == outer));
}

fn three_wire_fixture() -> (Arena, NodeId, [SiteId; 2], [Anchor; 2], [Component; 1]) {
    let mut arena = Arena::new(vec![p(0., 0.), p(2., 2.), p(4., -2.), p(6., 0.)]).unwrap();
    let sites = std::array::from_fn(|i| arena.site(i).unwrap());
    let [a, b, c, d] = sites;
    let all = arena.placement(&sites).unwrap();
    let mut nodes = Vec::new();
    let mut children = Vec::new();
    for [left, right] in [[a, b], [b, c], [c, d]] {
        let wire = arena.placement(&[left, right]).unwrap();
        let node = arena
            .push(
                wire,
                Op::Diagonal {
                    cardinality: NonZeroU32::new(2).unwrap(),
                },
            )
            .unwrap();
        let lift = arena.push(all, Op::Lift { child: node }).unwrap();
        nodes.push(Local::Diagonal {
            node,
            log2_lower: Q::ONE,
            arcs: axis(right, left),
        });
        nodes.push(Local::Deterministic(lift));
        children.push(lift);
    }
    let root = arena.push(all, Op::Product { children }).unwrap();
    nodes.push(Local::Deterministic(root));
    (
        arena,
        root,
        [b, c],
        [
            Anchor {
                site: a,
                point: [Q::ZERO; 2],
            },
            Anchor {
                site: d,
                point: [Q::integer(6), Q::ZERO],
            },
        ],
        [Component {
            weight: Q::ONE,
            nodes,
        }],
    )
}

#[test]
fn multi_site_search_moves_both_sites_and_replays_the_full_assignment() {
    use std::num::NonZeroUsize;
    use tensor_geometry::expression::{
        MultiSiteSearchOptions, MultiSiteSearchStop, PlacementDomain, RationalFreeSite,
        search_anchored_multi_site_gap, verify_anchored_placement_gap,
    };
    let (arena, root, [b, c], anchors, lower) = three_wire_fixture();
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
        limits: Limits::default(),
    };
    let search = |initial: &[RationalFreeSite], budget| {
        search_anchored_multi_site_gap(
            &arena,
            root,
            &anchors,
            &lower,
            initial,
            MultiSiteSearchOptions {
                max_evaluations: NonZeroUsize::new(budget).unwrap(),
                ..options
            },
        )
        .unwrap()
    };
    let first = search(&initial, 1);
    assert_eq!(first.stop, MultiSiteSearchStop::EvaluationLimit);
    assert_eq!(first.placement.as_slice(), &initial);
    assert_eq!(first.evaluations, 1);
    assert!(first.verified.gap_bound.numerator() > 0);
    let partial = search(&initial, 5);
    assert_eq!(partial.stop, MultiSiteSearchStop::EvaluationLimit);
    assert_eq!(partial.evaluations, 5);
    assert_ne!(partial.placement.as_slice(), &initial);
    assert!(partial.verified.gap_bound.numerator() > 0);
    let replay = |placement: &[RationalFreeSite]| {
        verify_anchored_placement_gap(
            &arena,
            root,
            &anchors,
            &lower,
            placement,
            options.domain,
            options.limits,
        )
        .unwrap()
    };
    assert_eq!(partial.verified, replay(&partial.placement));
    let attained = search(&initial, 64);
    // Any polygonal path between the anchors costs at least their distance 6;
    // a strictly ordered horizontal placement of both sites realizes it.
    assert_eq!(attained.stop, MultiSiteSearchStop::ProvedAttainment);
    assert_eq!(attained.verified.lower, Q::integer(6));
    assert_eq!(attained.verified.upper, Q::integer(6));
    assert_eq!(attained.verified.gap_bound, Q::ZERO);
    let [x, y] = attained.placement.as_slice() else {
        panic!("one checked assignment per free site");
    };
    assert_eq!([x.site, y.site], [b, c]);
    assert_eq!([x.point[1], y.point[1]], [Q::ZERO; 2]);
    assert_eq!(attained.verified, replay(&attained.placement));
    assert_eq!(search(&[initial[1], initial[0]], 64), attained);
    assert_eq!(search(&initial, attained.evaluations), attained);
}

#[test]
fn multi_site_search_preserves_collision_and_error_semantics() {
    use std::num::NonZeroUsize;
    use tensor_geometry::expression::{
        MultiSiteSearchError, MultiSiteSearchOptions, MultiSiteSearchStop, PlacementDomain,
        PlacementReplayError, RationalFreeSite, search_anchored_multi_site_gap,
    };
    let (arena, root, [b, c], anchors, lower) = three_wire_fixture();
    let initial = [
        RationalFreeSite {
            site: b,
            point: [Q::ZERO, Q::ONE],
        },
        RationalFreeSite {
            site: c,
            point: [Q::integer(4), Q::ZERO],
        },
    ];
    let options = MultiSiteSearchOptions {
        step: Q::ONE,
        max_evaluations: NonZeroUsize::new(5).unwrap(),
        domain: PlacementDomain::Distinct,
        limits: Limits::default(),
    };
    let search = |initial: &[RationalFreeSite], options| {
        search_anchored_multi_site_gap(&arena, root, &anchors, &lower, initial, options)
    };
    // Evaluation five proposes B exactly at the first anchor; an earlier
    // strict improvement is retained instead in the distinct domain.
    let distinct = search(&initial, options).unwrap();
    assert_eq!(distinct.evaluations, 5);
    assert_eq!(distinct.stop, MultiSiteSearchStop::EvaluationLimit);
    assert_eq!(distinct.placement[0].point, [Q::ONE, Q::ONE]);
    let relaxed = search(
        &initial,
        MultiSiteSearchOptions {
            domain: PlacementDomain::CollisionRelaxed,
            ..options
        },
    )
    .unwrap();
    assert_eq!(relaxed.evaluations, 5);
    assert_eq!(relaxed.stop, MultiSiteSearchStop::ProvedAttainment);
    assert_eq!(relaxed.placement[0].point, [Q::ZERO; 2]);
    assert!(matches!(
        search(&relaxed.placement, options),
        Err(MultiSiteSearchError::Replay(
            PlacementReplayError::Infeasible
        ))
    ));
    let coincident = [
        initial[0],
        RationalFreeSite {
            site: c,
            point: initial[0].point,
        },
    ];
    for bad in [&initial[..1], &coincident, &[initial[0]; 2]] {
        assert!(matches!(
            search(bad, options),
            Err(MultiSiteSearchError::Replay(
                PlacementReplayError::Infeasible
            ))
        ));
    }
    assert!(matches!(
        search(&[], options),
        Err(MultiSiteSearchError::NoFreeSites)
    ));
    assert!(matches!(
        search(
            &initial,
            MultiSiteSearchOptions {
                step: Q::ZERO,
                ..options
            }
        ),
        Err(MultiSiteSearchError::InvalidStep)
    ));
    let capped = Limits {
        exact: tensor_geometry::expression::InvariantLimits {
            max_work: 0,
            ..options.limits.exact
        },
        ..options.limits
    };
    assert!(matches!(
        search(
            &initial,
            MultiSiteSearchOptions {
                limits: capped,
                ..options
            }
        ),
        Err(MultiSiteSearchError::Replay(PlacementReplayError::Lower(
            Error::Exact(_)
        )))
    ));
}
