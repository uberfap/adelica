use adelica::Point;
use adelica::expression::{
    AnchoredCertificateError as E, AnchoredCertificateLimits as L, AnchoredNodeWitness as W,
    AnchoredWitnessComponent as C, Arena, BlockTerm, CertificateArc as Arc, CertificateGroup as G,
    CertificateRational as Q, Op, RationalAnchor as A, verify_anchored_lower_bound as verify,
};
use std::num::{NonZeroU32, NonZeroU128};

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
