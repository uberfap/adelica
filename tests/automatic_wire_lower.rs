use std::num::{NonZeroU32, NonZeroU128};
use tensor_geometry::Point;
use tensor_geometry::expression::{
    AnchoredCertificateError, Arena, CertificateRational as Q, NodeId, Op, PlacementDomain,
    RationalAnchor, RationalFreeSite, WireLowerWitnessError as Error,
    WireLowerWitnessLimits as Limits, synthesize_two_anchor_wire_lower_witness as synthesize,
    verify_anchored_lower_bound, verify_anchored_placement_gap,
};

fn q(n: i128, d: i128) -> Q {
    Q::new(n, d).unwrap()
}

fn a_with_sites(n: usize) -> Arena {
    Arena::new((0..n).map(|i| Point::new(i as f64, 0.0).unwrap()).collect()).unwrap()
}

fn wires(n: usize, edges: &[(usize, usize, u32)]) -> (Arena, NodeId) {
    let mut arena = a_with_sites(n);
    let sites: Vec<_> = (0..n).map(|i| arena.site(i).unwrap()).collect();
    let full = arena.placement(&sites).unwrap();
    let children = edges
        .iter()
        .map(|&(a, b, d)| {
            let support = arena.placement(&[sites[a], sites[b]]).unwrap();
            arena
                .push(
                    support,
                    Op::Diagonal {
                        cardinality: NonZeroU32::new(d).unwrap(),
                    },
                )
                .unwrap()
        })
        .collect();
    let root = arena.push(full, Op::Product { children }).unwrap();
    (arena, root)
}

fn anchors(arena: &Arena, end: usize, x: i128, y: i128) -> [RationalAnchor; 2] {
    [
        RationalAnchor {
            site: arena.site(0).unwrap(),
            point: [Q::ZERO; 2],
        },
        RationalAnchor {
            site: arena.site(end).unwrap(),
            point: [Q::integer(x), Q::integer(y)],
        },
    ]
}

#[test]
fn fractional_local_force_mixture_replays_both_upper_domains() {
    // Cutting the binary edge costs 5; the quaternary edge costs 10.
    let (arena, root) = wires(3, &[(0, 1, 2), (1, 2, 4)]);
    let fixed = anchors(&arena, 2, 3, 4);
    let limits = Limits::default();
    let result = synthesize(&arena, root, &fixed, limits).unwrap();
    assert_eq!(result.cut_capacity, 1);
    assert_eq!(result.lower, Q::integer(5));
    assert_eq!(result.components.len(), 2);
    assert_eq!(result.components[0].weight, q(1, 2));
    assert_eq!(result.components[1].weight, q(1, 2));
    assert_eq!(
        verify_anchored_lower_bound(&arena, root, &fixed, &result.components, limits.certificate)
            .unwrap(),
        result.lower
    );
    let gap = verify_anchored_placement_gap(
        &arena,
        root,
        &fixed,
        &result.components,
        &result.relaxed_free_sites,
        PlacementDomain::CollisionRelaxed,
        limits.certificate,
    )
    .unwrap();
    assert!(gap.proves_attainment());
    assert_eq!(gap.upper, Q::integer(5));
    assert!(
        verify_anchored_placement_gap(
            &arena,
            root,
            &fixed,
            &result.components,
            &result.relaxed_free_sites,
            PlacementDomain::Distinct,
            limits.certificate
        )
        .is_err()
    );
    let midpoint = [RationalFreeSite {
        site: arena.site(1).unwrap(),
        point: [q(3, 2), Q::integer(2)],
    }];
    let gap = verify_anchored_placement_gap(
        &arena,
        root,
        &fixed,
        &result.components,
        &midpoint,
        PlacementDomain::Distinct,
        limits.certificate,
    )
    .unwrap();
    assert_eq!(gap.upper, q(15, 2));
    assert_eq!(gap.gap_bound, q(5, 2));
    assert!(!gap.proves_attainment());
}

#[test]
fn terminal_reversal_vertical_and_negative_rational_directions() {
    let (arena, root) = wires(3, &[(0, 1, 4), (1, 2, 2)]);
    let limits = Limits::default();
    for (x, y, length) in [
        (0, 7, 7),
        (0, -7, 7),
        (-7, 0, 7),
        (-3, 4, 5),
        (3, -4, 5),
        (-3, -4, 5),
    ] {
        let fixed = anchors(&arena, 2, x, y);
        for fixed in [fixed, [fixed[1], fixed[0]]] {
            let result = synthesize(&arena, root, &fixed, limits).unwrap();
            assert_eq!(result.lower, Q::integer(length));
            let gap = verify_anchored_placement_gap(
                &arena,
                root,
                &fixed,
                &result.components,
                &result.relaxed_free_sites,
                PlacementDomain::CollisionRelaxed,
                limits.certificate,
            )
            .unwrap();
            assert!(gap.proves_attainment());
        }
    }
}

#[test]
fn generated_shared_wire_graphs_match_independent_exhaustive_terminal_cuts() {
    let mut seed = 0x8db9_21f0u64;
    let mut next = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        seed >> 32
    };
    let limits = Limits::default();
    let n = 6;
    for _ in 0..50 {
        let mut arena = a_with_sites(n);
        let sites: Vec<_> = (0..n).map(|i| arena.site(i).unwrap()).collect();
        let full = arena.placement(&sites).unwrap();
        let mut children = Vec::new();
        let mut edges = Vec::new();
        for a in 0..n {
            for b in a + 1..n {
                if next() & 3 == 0 {
                    continue;
                }
                let bits = 1 + (next() % 3) as u32;
                let repeats = 1 + (next() % 4) as u128;
                let support = arena.placement(&[sites[a], sites[b]]).unwrap();
                let wire = arena
                    .push(
                        support,
                        Op::Diagonal {
                            cardinality: NonZeroU32::new(1 << bits).unwrap(),
                        },
                    )
                    .unwrap();
                let lift = arena.push(full, Op::Lift { child: wire }).unwrap();
                let power = arena
                    .push(
                        full,
                        Op::Power {
                            child: lift,
                            copies: NonZeroU128::new(repeats).unwrap(),
                        },
                    )
                    .unwrap();
                // Realized checked reach is repeats + 2, not just one copy.
                children.extend([lift, power, lift]);
                edges.push((a, b, u128::from(bits) * (repeats + 2)));
            }
        }
        let root = arena.push(full, Op::Product { children }).unwrap();
        let fixed = anchors(&arena, n - 1, 3, 4);
        let expected = (0..(1usize << n))
            .filter(|mask| mask & 1 != 0 && mask & (1 << (n - 1)) == 0)
            .map(|mask| {
                edges
                    .iter()
                    .filter(|&&(a, b, _)| (mask >> a) & 1 != (mask >> b) & 1)
                    .map(|&(_, _, w)| w)
                    .sum::<u128>()
            })
            .min()
            .unwrap();
        let result = synthesize(&arena, root, &fixed, limits).unwrap();
        assert_eq!(result.cut_capacity, expected);
        assert_eq!(result.lower, Q::integer(5 * expected as i128));
        let gap = verify_anchored_placement_gap(
            &arena,
            root,
            &fixed,
            &result.components,
            &result.relaxed_free_sites,
            PlacementDomain::CollisionRelaxed,
            limits.certificate,
        )
        .unwrap();
        assert_eq!(gap.upper, result.lower);
        assert!(gap.proves_attainment());
    }
}

#[test]
fn translated_fractional_anchors_replay_exactly() {
    let (arena, root) = wires(3, &[(0, 1, 2), (1, 2, 4)]);
    let limits = Limits::default();
    let mut fixed = anchors(&arena, 2, 3, 4);
    fixed[0].point = [q(-1, 7), q(5, 7)];
    fixed[1].point = [q(2, 7), q(9, 7)];
    let result = synthesize(&arena, root, &fixed, limits).unwrap();
    assert_eq!(result.lower, q(5, 7));
    let gap = verify_anchored_placement_gap(
        &arena,
        root,
        &fixed,
        &result.components,
        &result.relaxed_free_sites,
        PlacementDomain::CollisionRelaxed,
        limits.certificate,
    )
    .unwrap();
    assert_eq!(gap.upper, q(5, 7));
    assert!(gap.proves_attainment());
}

#[test]
fn disconnected_components_and_unused_free_labels_have_zero_bound() {
    let (arena, root) = wires(4, &[(0, 1, 4)]);
    let fixed = anchors(&arena, 3, 0, -4);
    let limits = Limits::default();
    let result = synthesize(&arena, root, &fixed, limits).unwrap();
    assert_eq!(result.lower, Q::ZERO);
    assert_eq!(result.cut_capacity, 0);
    assert_eq!(result.relaxed_free_sites.len(), 2);
    assert_eq!(result.components.len(), 1);
    assert_eq!(result.components[0].weight, Q::ONE);
    assert!(
        verify_anchored_placement_gap(
            &arena,
            root,
            &fixed,
            &result.components,
            &result.relaxed_free_sites,
            PlacementDomain::CollisionRelaxed,
            limits.certificate
        )
        .unwrap()
        .proves_attainment()
    );
}

#[test]
fn unsupported_grammar_and_independent_limits_reject_without_witness() {
    let (arena, root) = wires(3, &[(0, 1, 2), (1, 2, 4)]);
    let limits = Limits::default();
    let fixed = anchors(&arena, 2, 3, 4);
    let irrational = anchors(&arena, 2, 1, 1);
    assert!(matches!(
        synthesize(&arena, root, &irrational, limits),
        Err(Error::IrrationalAnchorDistance)
    ));
    assert!(matches!(
        synthesize(&arena, root, &fixed[..1], limits),
        Err(Error::TwoAnchorsRequired)
    ));
    assert!(matches!(
        synthesize(
            &arena,
            root,
            &fixed,
            Limits {
                max_work: 0,
                ..limits
            }
        ),
        Err(Error::WorkLimit)
    ));
    let mut limited = limits;
    limited.certificate.max_components = 1;
    assert!(matches!(
        synthesize(&arena, root, &fixed, limited),
        Err(Error::Certificate(AnchoredCertificateError::ComponentLimit))
    ));

    let (arena, root) = wires(3, &[(0, 1, 3), (1, 2, 4)]);
    assert!(matches!(
        synthesize(&arena, root, &anchors(&arena, 2, 3, 4), limits),
        Err(Error::UnsupportedNode(_))
    ));
    let mut arena = a_with_sites(3);
    let sites: Vec<_> = (0..3).map(|i| arena.site(i).unwrap()).collect();
    let full = arena.placement(&sites).unwrap();
    let root = arena
        .push(
            full,
            Op::Diagonal {
                cardinality: NonZeroU32::new(2).unwrap(),
            },
        )
        .unwrap();
    assert!(matches!(
        synthesize(&arena, root, &anchors(&arena, 2, 3, 4), limits),
        Err(Error::UnsupportedNode(_))
    ));

    let (mut arena, root) = wires(3, &[(0, 1, 2), (1, 2, 4)]);
    let placement = arena.node(root).unwrap().placement;
    let wide = arena
        .push(
            placement,
            Op::Power {
                child: root,
                copies: NonZeroU128::new(u128::MAX).unwrap(),
            },
        )
        .unwrap();
    assert!(matches!(
        synthesize(&arena, wide, &anchors(&arena, 2, 3, 4), limits),
        Err(Error::CapacityLimit)
    ));
}
