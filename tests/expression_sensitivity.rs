use std::num::{NonZeroU32, NonZeroU128};
use tensor_geometry::Point;
use tensor_geometry::expression::{
    Arena, BlockTerm, CircuitError, NodeId, Op, PlacementId, SensitivityError,
};

fn point(x: f64, y: f64) -> Point {
    Point::new(x, y).unwrap()
}

fn copies(n: u128) -> NonZeroU128 {
    NonZeroU128::new(n).unwrap()
}

fn term(child: NodeId, count: u128) -> BlockTerm {
    BlockTerm {
        child,
        copies: copies(count),
    }
}

fn placement(arena: &mut Arena, sites: &[usize]) -> PlacementId {
    let ids: Vec<_> = sites.iter().map(|&i| arena.site(i).unwrap()).collect();
    arena.placement(&ids).unwrap()
}

fn diagonal(arena: &mut Arena, id: PlacementId, n: u32) -> NodeId {
    arena
        .push(
            id,
            Op::Diagonal {
                cardinality: NonZeroU32::new(n).unwrap(),
            },
        )
        .unwrap()
}

fn close(got: f64, want: f64, absolute: f64) {
    assert!(
        (got - want).abs() <= absolute,
        "got {got:.18e}; wanted {want:.18e}"
    );
}

struct Fixture {
    arena: Arena,
    root: NodeId,
    inner: NodeId,
    a: NodeId,
    b: NodeId,
    ab: PlacementId,
    ac: PlacementId,
    abc: PlacementId,
    unrelated: NodeId,
}

fn fixture(y: f64, reordered: bool) -> Fixture {
    let mut arena = Arena::new(vec![point(0., 0.), point(3., 0.), point(0., y)]).unwrap();
    let (ab, ac) = if reordered {
        let ac = placement(&mut arena, &[2, 0]);
        (placement(&mut arena, &[0, 1]), ac)
    } else {
        (
            placement(&mut arena, &[0, 1]),
            placement(&mut arena, &[0, 2]),
        )
    };
    let abc = placement(&mut arena, &[0, 1, 2]);
    let unrelated = arena.push(abc, Op::Unit).unwrap();
    let (a, b) = if reordered {
        arena.push(ab, Op::Unit).unwrap();
        let b = diagonal(&mut arena, ac, 2);
        (diagonal(&mut arena, ab, 2), b)
    } else {
        (diagonal(&mut arena, ab, 2), diagonal(&mut arena, ac, 2))
    };
    let al = arena.push(abc, Op::Lift { child: a }).unwrap();
    let bl = arena.push(abc, Op::Lift { child: b }).unwrap();
    let inner = arena
        .push(
            abc,
            Op::BlockSum {
                terms: vec![term(al, 2), term(bl, 3), term(al, 5)],
            },
        )
        .unwrap();
    let power = arena
        .push(
            abc,
            Op::Power {
                child: inner,
                copies: copies(4),
            },
        )
        .unwrap();
    let product = arena
        .push(
            abc,
            Op::Product {
                children: vec![power, bl, bl],
            },
        )
        .unwrap();
    let root = arena
        .push(
            abc,
            Op::BlockSum {
                terms: vec![term(inner, 3), term(product, 1), term(bl, 7)],
            },
        )
        .unwrap();
    Fixture {
        arena,
        root,
        inner,
        a,
        b,
        ab,
        ac,
        abc,
        unrelated,
    }
}

#[test]
fn nested_movement_matches_independent_decimal_bottom_up_oracle() {
    // Regenerate via python tools/expression_sensitivity_oracle.py. The
    // oracle uses unshifted exponentials and no reverse reach or local KL.
    let source = fixture(4., false);
    let target = fixture(8., true);
    assert_ne!(source.root.index(), target.root.index());
    assert_ne!(source.ab.index(), target.ab.index());
    let ap = source
        .arena
        .plan(&[source.root, source.unrelated, source.root])
        .unwrap();
    let bp = target.arena.plan(&[target.unrelated, target.root]).unwrap();
    let a = ap.sensitivity().unwrap();
    let b = bp.sensitivity().unwrap();
    let transfer = a.retarget(source.root, &b, target.root).unwrap();
    let adj = a.scalar_adjoints(source.root).unwrap();
    close(
        a.height(source.root).unwrap(),
        100.979_622_030_731_66,
        4e-13,
    );
    close(transfer.target_height, 164.631_673_584_494_7, 4e-13);
    close(
        transfer.frozen_height.estimate().unwrap(),
        164.268_883_541_405_25,
        4e-13,
    );
    close(
        transfer.regret.estimate().unwrap(),
        0.362_790_043_089_447_2,
        1e-13,
    );
    close(
        transfer
            .local_slack(source.inner)
            .unwrap()
            .estimate()
            .unwrap(),
        0.090_727_863_963_259_62,
        1e-13,
    );
    close(
        transfer
            .local_slack(source.root)
            .unwrap()
            .estimate()
            .unwrap(),
        0.000_015_969_158_599_290_375,
        5e-16,
    );
    close(
        transfer.reach(source.inner).unwrap().estimate().unwrap(),
        3.998_485_780_264_305_4,
        5e-14,
    );
    close(
        adj.height(source.a).unwrap().estimate().unwrap(),
        2.699_754_795_527_026,
        5e-14,
    );
    close(
        adj.height(source.b).unwrap().estimate().unwrap(),
        3.297_880_475_797_658,
        5e-14,
    );
    let tri = adj.placement_scale(source.abc).unwrap().estimate().unwrap();
    let ac = adj.placement_scale(source.ac).unwrap().estimate().unwrap();
    close(tri, 13.281_472_623_493_326, 7e-13);
    close(ac, 3.297_880_475_797_658, 5e-14);
    close(tri * 0.9 + ac, 15.251_205_836_941_65, 7e-13); // for this smooth path only, d(half-perimeter)/dy=(1+4/5)/2
    assert_eq!(adj.height(source.root).unwrap().estimate(), Some(1.));
    assert!(transfer.reach(source.unrelated).is_none());
    assert!(adj.height(source.unrelated).is_none());
    assert!(transfer.reach(target.root).is_none());
    assert_eq!(
        a.retarget(source.root, &a, source.root)
            .unwrap()
            .regret
            .estimate(),
        Some(0.)
    );
    assert!(
        matches!(a.retarget(target.root, &b, target.root), Err(SensitivityError::OutsidePlan(id)) if id == target.root)
    );
}

fn sharing_case(
    duplicate: bool,
    cardinality: u32,
    right_count: u128,
    wrong_label: bool,
) -> (Arena, NodeId) {
    let mut a = Arena::new(vec![point(0., 0.), point(1., 0.), point(1., 2.)]).unwrap();
    let p = placement(&mut a, if wrong_label { &[0, 2] } else { &[0, 1] });
    let x = diagonal(&mut a, p, cardinality);
    let y = if duplicate {
        diagonal(&mut a, p, cardinality)
    } else {
        x
    };
    let root = a
        .push(
            p,
            Op::BlockSum {
                terms: vec![term(x, 2), term(y, right_count)],
            },
        )
        .unwrap();
    (a, root)
}

#[test]
fn topology_requires_label_counts_and_bijective_sharing_in_both_directions() {
    let (a, root) = sharing_case(false, 2, 3, false);
    let ap = a.plan(&[root]).unwrap();
    let s = ap.sensitivity().unwrap();
    for (duplicate, cardinality, count, label) in [
        (true, 2, 3, false),
        (false, 3, 3, false),
        (false, 2, 4, false),
        (false, 2, 3, true),
    ] {
        let (b, dest) = sharing_case(duplicate, cardinality, count, label);
        let bp = b.plan(&[dest]).unwrap();
        let t = bp.sensitivity().unwrap();
        assert!(matches!(
            s.retarget(root, &t, dest),
            Err(SensitivityError::IncompatibleTopology)
        ));
        assert!(matches!(
            t.retarget(dest, &s, root),
            Err(SensitivityError::IncompatibleTopology)
        ));
    }
}

#[test]
fn zero_scale_ties_use_counts_but_do_not_claim_sensitivity() {
    let mut arena = Arena::new(vec![point(0., 0.)]).unwrap();
    let single = placement(&mut arena, &[0]);
    let x = diagonal(&mut arena, single, 2);
    let mixed = arena
        .push(
            single,
            Op::BlockSum {
                terms: vec![term(x, 1), term(x, 3)],
            },
        )
        .unwrap();
    let identity = arena
        .push(
            single,
            Op::BlockSum {
                terms: vec![term(x, 1)],
            },
        )
        .unwrap();
    let plan = arena.plan(&[mixed, identity]).unwrap();
    let s = plan.sensitivity().unwrap();
    assert_eq!(s.height(mixed), Some(0.));
    let odds = s.group_log_probabilities(mixed).unwrap();
    close(odds[0].exp2(), 0.25, 1e-15);
    close(odds[1].exp2(), 0.75, 1e-15);
    close(
        s.block_entropy(mixed).unwrap().estimate().unwrap(),
        2.,
        2e-15,
    );
    assert!(
        matches!(s.scalar_adjoints(mixed), Err(SensitivityError::ZeroScaleBlock(id)) if id == mixed)
    );
    let transfer = s.retarget(mixed, &s, mixed).unwrap();
    assert_eq!(transfer.regret.estimate(), Some(0.));
    assert_eq!(transfer.frozen_height.estimate(), Some(0.));
    assert_eq!(
        s.scalar_adjoints(identity)
            .unwrap()
            .block_scale(identity)
            .unwrap()
            .estimate(),
        Some(0.)
    );
    assert!(matches!(
        Arena::new(vec![point(0., 0.), point(-0., 0.)]),
        Err(CircuitError::CoincidentSites { .. })
    ));
}

#[test]
fn max_counts_keep_large_shared_reach_without_expansion() {
    let mut arena = Arena::new(vec![point(0., 0.), point(1., 0.)]).unwrap();
    let p = placement(&mut arena, &[0, 1]);
    let leaf = diagonal(&mut arena, p, 2);
    let mut parent = arena
        .push(
            p,
            Op::BlockSum {
                terms: vec![term(leaf, u128::MAX), term(leaf, u128::MAX)],
            },
        )
        .unwrap();
    for _ in 0..6 {
        parent = arena
            .push(
                p,
                Op::Power {
                    child: parent,
                    copies: copies(u128::MAX),
                },
            )
            .unwrap();
    }
    let plan = arena.plan(&[parent]).unwrap();
    let s = plan.sensitivity().unwrap();
    let adj = s.scalar_adjoints(parent).unwrap();
    close(adj.height(leaf).unwrap().log2(), 768., 1e-12);
    close(
        adj.placement_scale(p).unwrap().log2(),
        768. + 130_f64.log2(),
        1e-12,
    );
    assert!(s.height(parent).unwrap().is_finite());
}

#[test]
fn scalar_reach_can_exceed_value_range_without_unrolling_or_overflowing() {
    let mut arena = Arena::new(vec![point(0., 0.), point(1., 0.)]).unwrap();
    let p = placement(&mut arena, &[0, 1]);
    let zero = arena.push(p, Op::Unit).unwrap();
    let mut node = zero;
    for _ in 0..10 {
        node = arena
            .push(
                p,
                Op::Power {
                    child: node,
                    copies: copies(u128::MAX),
                },
            )
            .unwrap();
    }
    let plan = arena.plan(&[node]).unwrap();
    let s = plan.sensitivity().unwrap();
    assert_eq!(s.height(node), Some(0.));
    let adj = s.scalar_adjoints(node).unwrap();
    let derivative = adj.height(zero).unwrap();
    assert_eq!(derivative.log2(), 1280.);
    assert_eq!(derivative.estimate(), None);
}

fn collinear(x: f64, count: u128) -> (Arena, NodeId) {
    let mut arena = Arena::new(vec![point(0., 0.), point(1., 0.), point(x, 0.)]).unwrap();
    let p = placement(&mut arena, &[0, 1, 2]);
    let a = placement(&mut arena, &[0, 2]);
    let b = placement(&mut arena, &[1, 2]);
    let a = diagonal(&mut arena, a, 2);
    let b = diagonal(&mut arena, b, 2);
    let a = arena.push(p, Op::Lift { child: a }).unwrap();
    let b = arena.push(p, Op::Lift { child: b }).unwrap();
    let root = arena
        .push(
            p,
            Op::BlockSum {
                terms: vec![term(a, count), term(b, count)],
            },
        )
        .unwrap();
    (arena, root)
}

#[test]
fn near_tie_regret_survives_when_ordinary_heights_round_to_the_same_value() {
    let delta = 2_f64.powi(-31);
    let (a, ar) = collinear(0.5, 1);
    let (b, br) = collinear(0.5 + delta, 1);
    let ap = a.plan(&[ar]).unwrap();
    let bp = b.plan(&[br]).unwrap();
    let s = ap.sensitivity().unwrap();
    let t = bp.sensitivity().unwrap();
    assert_eq!(s.height(ar), t.height(br));
    let r = s.retarget(ar, &t, br).unwrap().regret.estimate().unwrap();
    // log2(cosh(delta ln 2)) = delta² ln 2/2 + O(delta⁴).
    close(r / (delta * delta), std::f64::consts::LN_2 / 2., 5e-7);
}

#[test]
fn identity_policy_does_not_evaluate_an_inactive_unrepresentable_scale() {
    let mut arena = Arena::new(vec![point(-f64::MAX, 0.), point(f64::MAX, 0.)]).unwrap();
    let p = placement(&mut arena, &[0, 1]);
    let zero = arena.push(p, Op::Unit).unwrap();
    let identity = arena
        .push(
            p,
            Op::BlockSum {
                terms: vec![term(zero, 1)],
            },
        )
        .unwrap();
    let active = arena
        .push(
            p,
            Op::BlockSum {
                terms: vec![term(zero, 2)],
            },
        )
        .unwrap();
    let plan = arena.plan(&[identity]).unwrap();
    let s = plan.sensitivity().unwrap();
    assert_eq!(s.height(identity), Some(0.));
    assert_eq!(
        s.scalar_adjoints(identity)
            .unwrap()
            .block_scale(identity)
            .unwrap()
            .estimate(),
        Some(0.)
    );
    assert!(matches!(arena.plan(&[active]).unwrap().sensitivity(),
        Err(SensitivityError::Circuit(CircuitError::Unrepresentable { node })) if node == active.index()));
}

#[test]
fn equal_u128_max_counts_do_not_hide_resolvable_near_tie_policy_loss() {
    // At this gap, adding log2(u128::MAX) first absorbs the score difference.
    // Independent 100-digit value: python tools/expression_sensitivity_oracle.py.
    let delta = 2_f64.powi(-48);
    let (a, ar) = collinear(0.5, u128::MAX);
    let (b, br) = collinear(0.5 + delta, u128::MAX);
    let ap = a.plan(&[ar]).unwrap();
    let bp = b.plan(&[br]).unwrap();
    let source = ap.sensitivity().unwrap();
    let target = bp.sensitivity().unwrap();
    assert_eq!(source.height(ar), target.height(br));
    let odds = target.group_log_probabilities(br).unwrap();
    assert!(odds[1] < odds[0]);
    let regret = source
        .retarget(ar, &target, br)
        .unwrap()
        .regret
        .estimate()
        .unwrap();
    // Log-probabilities are about -1 and differ by only tens of ulps.
    close(regret / 4.374_373_698_463_285e-30, 1., 0.06);
}
