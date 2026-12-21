use std::num::{NonZeroU32, NonZeroU128};
use tensor_geometry::Point;
use tensor_geometry::expression::{
    AnchoredCertificateError as E, AnchoredCertificateLimits as L, AnchoredNodeWitness as W,
    AnchoredWitnessComponent as C, Arena, BlockTerm, CertificateArc as Arc, CertificateGroup as G,
    CertificateRational as Q, Op, RationalAnchor as A, verify_anchored_lower_bound as verify,
};

fn q(n: i128, d: i128) -> Q {
    Q::new(n, d).unwrap()
}
fn ints(x: i128, y: i128) -> [Q; 2] {
    [Q::integer(x), Q::integer(y)]
}

#[test]
fn explicit_arc_integrals_pair_exactly_with_all_anchor_positions() {
    let points = [(-2_i128, 3_i128), (5, 1), (1, -4)];
    let arena_points = points.map(|(x, y)| Point::new(x as f64, y as f64).unwrap());
    let mut arena = Arena::new(arena_points.to_vec()).unwrap();
    let sites = std::array::from_fn::<_, 3, _>(|i| arena.site(i).unwrap());
    let p = arena.placement(&sites).unwrap();
    let id = arena
        .push(
            p,
            Op::Diagonal {
                cardinality: NonZeroU32::new(3).unwrap(),
            },
        )
        .unwrap();
    let anchors = std::array::from_fn::<_, 3, _>(|i| A {
        site: sites[i],
        point: ints(points[i].0, points[i].1),
    });
    let samples = [(5, 0), (3, 4), (-3, 4), (-5, 0)];
    let terms = |mut mask: usize| {
        let mut arcs = vec![];
        let mut integer = 0;
        for i in 1..4 {
            let plus = mask % 3;
            mask /= 3;
            let minus = mask % 3;
            mask /= 3;
            let (x, y) = samples[i];
            let (a, b) = samples[i - 1];
            let (u, v) = points[plus];
            let (w, z) = points[minus];
            integer += (u - w) * (y - b) + (v - z) * (a - x);
            arcs.push(Arc {
                end: [q(x, 5), q(y, 5)],
                positive: sites[plus],
                negative: sites[minus],
            });
        }
        let component = C {
            weight: Q::ONE,
            nodes: vec![W::Diagonal {
                node: id,
                log2_lower: q(3, 2),
                arcs,
            }],
        };
        (component, q(3 * integer, 20))
    };
    for mask in 0..729 {
        let (part, want) = terms(mask);
        assert_eq!(
            verify(&arena, id, &anchors, &[part], L::default()).unwrap(),
            want
        );
    }
    let (mut part, _) = terms(225);
    if let W::Diagonal { arcs, .. } = &mut part.nodes[0] {
        arcs[1].end = [q(-3, 5), q(-4, 5)];
    }
    assert!(matches!(
        verify(&arena, id, &anchors, &[part], L::default()),
        Err(E::ArcPartition(_))
    ));
}

#[test]
fn grouped_exact_logs_and_mixture_balance_are_checked_independently() {
    let mut a = Arena::new(vec![
        Point::new(0., 0.).unwrap(),
        Point::new(0., 4.).unwrap(),
    ])
    .unwrap();
    let bottom = a.site(0).unwrap();
    let top = a.site(1).unwrap();
    let p = a.placement(&[bottom, top]).unwrap();
    let wire = a
        .push(
            p,
            Op::Diagonal {
                cardinality: NonZeroU32::new(3).unwrap(),
            },
        )
        .unwrap();
    let unit = a.push(p, Op::Unit).unwrap();
    let sum = a
        .push(
            p,
            Op::BlockSum {
                terms: vec![
                    BlockTerm {
                        child: wire,
                        copies: NonZeroU128::new(2).unwrap(),
                    },
                    BlockTerm {
                        child: unit,
                        copies: NonZeroU128::new(1).unwrap(),
                    },
                ],
            },
        )
        .unwrap();
    let toward = Arc {
        end: ints(-1, 0),
        positive: top,
        negative: bottom,
    };
    let away = Arc {
        positive: bottom,
        negative: top,
        ..toward
    };
    let group = G {
        probability: q(2, 3),
        log2_lower: q(3, 2),
    };
    let unit_group = G {
        probability: q(1, 3),
        log2_lower: q(3, 2),
    };
    let witness = |arc, weight| C {
        weight,
        nodes: vec![
            W::Diagonal {
                node: wire,
                log2_lower: q(3, 2),
                arcs: vec![arc],
            },
            W::Deterministic(unit),
            W::BlockSum {
                node: sum,
                groups: vec![group, unit_group],
                arcs: vec![arc],
            },
        ],
    };
    let anchors = [
        A {
            site: bottom,
            point: ints(0, 0),
        },
        A {
            site: top,
            point: ints(0, 4),
        },
    ];
    assert_eq!(
        verify(&a, sum, &anchors, &[witness(toward, Q::ONE)], L::default()).unwrap(),
        Q::integer(10)
    );
    assert_eq!(
        verify(
            &a,
            sum,
            &anchors[..1],
            &[witness(toward, q(1, 2)), witness(away, q(1, 2))],
            L::default()
        )
        .unwrap(),
        Q::ZERO
    );
    assert!(matches!(
        verify(&a,sum,&anchors[..1],&[witness(toward,q(1,3)),witness(away,q(2,3))],L::default()),
        Err(E::Unbalanced(site)) if site==top
    ));
    let mut wrong_log = witness(toward, Q::ONE);
    if let W::BlockSum { groups, .. } = &mut wrong_log.nodes[2] {
        groups[0].log2_lower = q(8, 5);
    }
    assert!(
        matches!(verify(&a,sum,&anchors,&[wrong_log],L::default()),Err(E::LogBound(node)) if node==sum)
    );
    let mut wrong_policy = witness(toward, Q::ONE);
    if let W::BlockSum { groups, .. } = &mut wrong_policy.nodes[2] {
        groups[1].probability = q(1, 4);
    }
    assert!(
        matches!(verify(&a,sum,&anchors,&[wrong_policy],L::default()),Err(E::BlockPolicy(node)) if node==sum)
    );
}

#[test]
fn bounded_anchor_work_is_never_replaced_by_a_rounded_answer() {
    let mut arena = Arena::new(vec![
        Point::new(0., 0.).unwrap(),
        Point::new(0., 1.).unwrap(),
    ])
    .unwrap();
    let bottom = arena.site(0).unwrap();
    let top = arena.site(1).unwrap();
    let p = arena.placement(&[bottom, top]).unwrap();
    let root = arena
        .push(
            p,
            Op::Diagonal {
                cardinality: NonZeroU32::new(4).unwrap(),
            },
        )
        .unwrap();
    let witness = [C {
        weight: Q::ONE,
        nodes: vec![W::Diagonal {
            node: root,
            log2_lower: Q::integer(2),
            arcs: vec![Arc {
                end: ints(-1, 0),
                positive: top,
                negative: bottom,
            }],
        }],
    }];
    let anchors = [
        A {
            site: bottom,
            point: ints(0, 0),
        },
        A {
            site: top,
            point: ints(0, 2),
        },
    ];
    assert_eq!(
        verify(&arena, root, &anchors, &witness, L::default()).unwrap(),
        Q::integer(4)
    );
    let huge = [
        anchors[0],
        A {
            site: top,
            point: ints(0, i128::MAX),
        },
    ];
    assert!(matches!(
        verify(&arena, root, &huge, &witness, L::default()),
        Err(E::RationalOverflow)
    ));
    for (limits, expected) in [
        (
            L {
                max_sites: 1,
                ..L::default()
            },
            0,
        ),
        (
            L {
                max_components: 0,
                ..L::default()
            },
            1,
        ),
        (
            L {
                max_log_exponent: 1,
                ..L::default()
            },
            2,
        ),
    ] {
        let r = verify(&arena, root, &anchors, &witness, limits);
        assert!(matches!(
            (expected, r),
            (0, Err(E::SiteLimit)) | (1, Err(E::ComponentLimit)) | (2, Err(E::LogExponentLimit))
        ));
    }
    let mut limits = L::default();
    limits.exact.max_work = 0;
    assert!(matches!(
        verify(&arena, root, &anchors, &witness, limits),
        Err(E::Exact(_))
    ));
}

#[test]
fn canonical_laminar_answer_matches_exhaustion_and_materialized_fields() {
    use tensor_geometry::explicit::{BridgeLimits, Field, Limits, materialize};
    use tensor_geometry::expression::{
        LaminarMinRankError, LaminarMinRankLimits, expression_minimum_rank_laminar,
    };

    let nonzero = |n| NonZeroU128::new(n).unwrap();
    let l = Limits::default();
    let mut seed = 0x6172_632d_0402_6c6d_u64;
    let mut rnd = || {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        seed >> 32
    };
    for trial in 0..40 {
        let points = (0..6)
            .map(|i| Point::new(f64::from(i), 0.).unwrap())
            .collect();
        let mut arena = Arena::new(points).unwrap();
        // Five root sites omit physical label zero; canonical mask anchor is
        // the first label within the root placement, not arena label zero.
        let labels = std::array::from_fn::<_, 5, _>(|i| arena.site(i + 1).unwrap());
        let mut orbit = [0, 1, 2, 3, 4];
        for i in (1..5).rev() {
            orbit.swap(i, (rnd() as usize) % (i + 1));
        }
        let [a, b, c, d, e] = orbit.map(|i| labels[i]);
        let s = arena.placement(&[a, b]).unwrap();
        let t = arena.placement(&[a, b, c]).unwrap();
        let u = arena.placement(&[d, e]).unwrap();
        let k = arena.placement(&[a, d]).unwrap();
        let root_placement = arena.placement(&labels).unwrap();
        let ds = 2 + (rnd() % 2) as u32;
        let du = 2 + (rnd() % 2) as u32;
        let times = 1 + u128::from(rnd() % 2);
        let x = arena
            .push(
                s,
                Op::Diagonal {
                    cardinality: NonZeroU32::new(ds).unwrap(),
                },
            )
            .unwrap();
        let x = arena.push(t, Op::Lift { child: x }).unwrap();
        let v = arena.push(t, Op::Unit).unwrap();
        let wing = arena
            .push(
                t,
                Op::BlockSum {
                    terms: vec![
                        BlockTerm {
                            child: x,
                            copies: nonzero(times),
                        },
                        BlockTerm {
                            child: v,
                            copies: nonzero(1),
                        },
                    ],
                },
            )
            .unwrap();
        let wire = arena
            .push(
                u,
                Op::Diagonal {
                    cardinality: NonZeroU32::new(du).unwrap(),
                },
            )
            .unwrap();
        // These syntactically crossing nodes are rank-neutral and must not
        // be treated as effective constraints by the laminar check.
        let neutral = arena
            .push(
                k,
                Op::Diagonal {
                    cardinality: NonZeroU32::new(1).unwrap(),
                },
            )
            .unwrap();
        let neutral = arena
            .push(
                k,
                Op::BlockSum {
                    terms: vec![BlockTerm {
                        child: neutral,
                        copies: nonzero(1),
                    }],
                },
            )
            .unwrap();
        let p = arena
            .push(
                root_placement,
                Op::Product {
                    children: vec![wing, wire, neutral],
                },
            )
            .unwrap();
        let v = arena.push(root_placement, Op::Unit).unwrap();
        let root = arena
            .push(
                root_placement,
                Op::BlockSum {
                    terms: vec![
                        BlockTerm {
                            child: p,
                            copies: nonzero(1),
                        },
                        BlockTerm {
                            child: v,
                            copies: nonzero(1),
                        },
                    ],
                },
            )
            .unwrap();

        let plan = arena.plan(&[root]).unwrap();
        let exact = expression_minimum_rank_laminar(&plan, LaminarMinRankLimits::default())
            .unwrap()
            .unwrap();
        assert!(exact.candidates_evaluated <= 4);
        let materialized = materialize(&arena, root, BridgeLimits::default()).unwrap();
        let mut canonical = (usize::MAX, 0);
        for mask in 1_usize..16 {
            let side = std::array::from_fn::<_, 5, _>(|i| (mask << 1) & (1 << i) != 0);
            let [a, b, c, d, e] = orbit.map(|i| side[i]);
            // Independent calculation from label-equality wires and
            // block-diagonal multiplicities, not a call to cut-rank internals.
            let r_left = if a == b && b == c {
                1
            } else {
                1 + times as usize * if a == b { 1 } else { ds as usize }
            };
            let r_right = if d == e { 1 } else { du as usize };
            let rank = 1 + r_left * r_right;
            canonical = canonical.min((rank, mask));
            let m = materialized.tensor.flatten(&side, l).unwrap();
            for f in [Field::Rational, Field::F2, Field::F3] {
                assert_eq!(
                    m.rank(f, l),
                    Ok(rank),
                    "trial {trial} mask {mask} field {f:?}"
                );
            }
            if trial < 4 {
                let m = materialized
                    .tensor
                    .to_dense(l)
                    .unwrap()
                    .flatten(&side, l)
                    .unwrap();
                for f in [Field::Rational, Field::F2, Field::F3] {
                    assert_eq!(m.rank(f, l), Ok(rank));
                }
            }
        }
        let selected = exact
            .side
            .iter()
            .skip(1)
            .enumerate()
            .fold(0, |mask, (i, &b)| mask | (usize::from(b) << i));
        assert_eq!(
            (exact.rank.checked_value(), selected),
            (Some(canonical.0 as u128), canonical.1)
        );
        if trial == 0 {
            let lim = LaminarMinRankLimits {
                max_scratch_bytes: 0,
                ..LaminarMinRankLimits::default()
            };
            assert!(matches!(
                expression_minimum_rank_laminar(&plan, lim),
                Err(LaminarMinRankError::ScratchLimit)
            ));
            let mut lim = LaminarMinRankLimits::default();
            lim.exact.max_work = 0;
            assert!(matches!(
                expression_minimum_rank_laminar(&plan, lim),
                Err(LaminarMinRankError::Exact(_))
            ));
        }
    }
}
