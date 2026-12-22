use std::num::{NonZeroU32, NonZeroU128, NonZeroUsize};
use tensor_geometry::{
    Point,
    expression::{
        Arena, BlockTerm, ExactInvariant, InvariantError, InvariantLimits, LaminarMinRankError,
        LaminarMinRankLimits, NodeId, Op, expression_cut_rank, expression_minimum_rank_laminar,
    },
};

fn arena(n: usize) -> Arena {
    Arena::new(
        (0..n)
            .map(|site| Point::new(site as f64, 0.0).unwrap())
            .collect(),
    )
    .unwrap()
}

fn placement(arena: &mut Arena, sites: &[usize]) -> tensor_geometry::expression::PlacementId {
    let ids: Vec<_> = sites.iter().map(|&i| arena.site(i).unwrap()).collect();
    arena.placement(&ids).unwrap()
}

fn diagonal(arena: &mut Arena, sites: &[usize], dimension: u32) -> NodeId {
    let place = placement(arena, sites);
    arena
        .push(
            place,
            Op::Diagonal {
                cardinality: NonZeroU32::new(dimension).unwrap(),
            },
        )
        .unwrap()
}

fn term(child: NodeId, copies: u128) -> BlockTerm {
    BlockTerm {
        child,
        copies: NonZeroU128::new(copies).unwrap(),
    }
}

fn exhaustive(arena: &Arena, root: NodeId, n: usize) -> (ExactInvariant, Vec<bool>) {
    let mut best: Option<(ExactInvariant, Vec<bool>)> = None;
    for mask in 1..(1usize << (n - 1)) {
        let side: Vec<_> = std::iter::once(false)
            .chain((0..n - 1).map(|i| (mask >> i) & 1 == 1))
            .collect();
        let rank = expression_cut_rank(arena, root, &side, InvariantLimits::default()).unwrap();
        if best.as_ref().is_none_or(|(old, _)| rank < *old) {
            best = Some((rank, side));
        }
    }
    best.unwrap()
}

#[test]
fn least_mask_can_be_a_multisite_child_with_a_larger_first_site() {
    // At the minimum no one of the three support pairs splits. The single
    // extra full-root diagonal contributes rank two on every proper cut.
    let mut a = arena(6);
    let anchor = diagonal(&mut a, &[0, 4], 3);
    let higher_mask = diagonal(&mut a, &[1, 5], 3);
    let lower_mask = diagonal(&mut a, &[2, 3], 3);
    let universe = [0, 1, 2, 3, 4, 5];
    let full = diagonal(&mut a, &universe, 2);
    let place = placement(&mut a, &universe);
    let root = a
        .push(
            place,
            Op::Product {
                children: vec![anchor, higher_mask, lower_mask, full],
            },
        )
        .unwrap();
    let plan = a.plan(&[root]).unwrap();
    let result = expression_minimum_rank_laminar(&plan, LaminarMinRankLimits::default())
        .unwrap()
        .unwrap();
    assert_eq!(result.rank.checked_value(), Some(2));
    assert_eq!(result.side, [false, false, true, true, false, false]);
    assert_eq!(result.candidates_evaluated, 4);
    assert_eq!((result.rank, result.side), exhaustive(&a, root, 6));
}

#[test]
fn canonical_masks_need_not_fit_u128_and_anchor_is_root_local() {
    let mut a = arena(141);
    let universe: Vec<_> = (1..=140).collect();
    let low = [3, 130];
    let high = [2, 131];
    let anchors: Vec<_> = universe
        .iter()
        .copied()
        .filter(|s| !low.contains(s) && !high.contains(s))
        .collect();
    let leaves = [
        diagonal(&mut a, &anchors, 2),
        diagonal(&mut a, &low, 2),
        diagonal(&mut a, &high, 2),
    ];
    let place = placement(&mut a, &universe);
    let root = a
        .push(
            place,
            Op::Product {
                children: leaves.to_vec(),
            },
        )
        .unwrap();

    let result =
        expression_minimum_rank_laminar(&a.plan(&[root]).unwrap(), LaminarMinRankLimits::default())
            .unwrap()
            .unwrap();
    assert_eq!(result.rank.checked_value(), Some(1));
    let selected: Vec<_> = result
        .side
        .iter()
        .zip(&universe)
        .filter_map(|(&set, &site)| set.then_some(site))
        .collect();
    assert_eq!(selected, low);
    assert_eq!(result.candidates_evaluated, 4);
}

#[test]
fn crossing_reports_the_two_crossing_placements_not_their_larger_ancestor() {
    let mut a = arena(5);
    let bigger = diagonal(&mut a, &[0, 1, 2, 3], 2);
    let left = diagonal(&mut a, &[0, 1], 2);
    let right_place = placement(&mut a, &[1, 2]);
    let unit = a.push(right_place, Op::Unit).unwrap();
    // A block sum's *placement* is relevant even though neither term
    // contributes a diagonal support. Rank changes when the block labels split.
    let right = a
        .push(
            right_place,
            Op::BlockSum {
                terms: vec![term(unit, 2)],
            },
        )
        .unwrap();
    let universe = placement(&mut a, &[0, 1, 2, 3, 4]);
    let root = a
        .push(
            universe,
            Op::Product {
                children: vec![bigger, left, right],
            },
        )
        .unwrap();
    let error =
        expression_minimum_rank_laminar(&a.plan(&[root]).unwrap(), LaminarMinRankLimits::default())
            .unwrap_err();
    match error {
        LaminarMinRankError::CrossingSupports { first, second } => {
            assert_eq!(first, a.node(left).unwrap().placement);
            assert_eq!(second, right_place);
        }
        other => panic!("unexpected error: {other:?}"),
    }
}

#[test]
fn product_and_lift_placements_are_not_extra_supports() {
    let mut a = arena(3);
    let ab = placement(&mut a, &[0, 1]);
    let bc = placement(&mut a, &[1, 2]);
    let b = placement(&mut a, &[1]);
    let unit = a.push(b, Op::Unit).unwrap();
    let lifted = a.push(ab, Op::Lift { child: unit }).unwrap();
    let product = a
        .push(
            bc,
            Op::Product {
                children: vec![unit],
            },
        )
        .unwrap();
    let abc = placement(&mut a, &[0, 1, 2]);
    let root = a
        .push(
            abc,
            Op::Product {
                children: vec![product, lifted],
            },
        )
        .unwrap();
    let result =
        expression_minimum_rank_laminar(&a.plan(&[root]).unwrap(), LaminarMinRankLimits::default())
            .unwrap()
            .unwrap();
    assert_eq!(result.rank.checked_value(), Some(1));
    assert_eq!(result.side, [false, true, false]);
    assert_eq!(result.candidates_evaluated, 1);
}

fn draw(seed: &mut u64, modulus: usize) -> usize {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 32) as usize) % modulus
}

fn build_nested(arena: &mut Arena, sites: &[usize], seed: &mut u64) -> NodeId {
    if sites.len() == 1 {
        return diagonal(arena, sites, 1 + draw(seed, 3) as u32);
    }
    let mut children = [vec![sites[0]], vec![sites[1]]];
    for &site in &sites[2..] {
        children[draw(seed, 2)].push(site);
    }
    let a = build_nested(arena, &children[0], seed);
    let b = build_nested(arena, &children[1], seed);
    let place = placement(arena, sites);
    let own = diagonal(arena, sites, 2 + draw(seed, 2) as u32);
    match draw(seed, 5) {
        0 => arena
            .push(
                place,
                Op::Product {
                    children: vec![a, b, own],
                },
            )
            .unwrap(),
        1 | 2 => {
            let lifted_a = arena.push(place, Op::Lift { child: a }).unwrap();
            let lifted_b = arena.push(place, Op::Lift { child: b }).unwrap();
            arena
                .push(
                    place,
                    Op::BlockSum {
                        terms: vec![
                            term(lifted_a, 1 + draw(seed, 2) as u128),
                            term(lifted_b, 2),
                            term(own, 1),
                        ],
                    },
                )
                .unwrap()
        }
        3 => {
            let product = arena
                .push(
                    place,
                    Op::Product {
                        children: vec![a, a, b],
                    },
                )
                .unwrap();
            arena
                .push(
                    place,
                    Op::Power {
                        child: product,
                        copies: NonZeroU128::new(2).unwrap(),
                    },
                )
                .unwrap()
        }
        _ => arena
            .push(
                place,
                Op::Product {
                    children: vec![a, b],
                },
            )
            .unwrap(),
    }
}

#[test]
fn generated_nested_dags_match_the_first_exhaustive_mask() {
    let mut seed = 0xffc7_ab86_0e42_d801;
    for n in 2..=8 {
        for _ in 0..28 {
            let mut a = arena(n);
            let root = build_nested(&mut a, &(0..n).collect::<Vec<_>>(), &mut seed);
            let result = expression_minimum_rank_laminar(
                &a.plan(&[root]).unwrap(),
                LaminarMinRankLimits::default(),
            )
            .unwrap()
            .unwrap();
            assert!(result.candidates_evaluated < n);
            assert_eq!((result.rank, result.side), exhaustive(&a, root, n));
        }
    }
}

#[test]
fn exact_limb_and_work_budget_failures_never_return_partial_optima() {
    let mut a = arena(2);
    let wire = diagonal(&mut a, &[0, 1], 2);
    let place = a.node(wire).unwrap().placement;
    let root = a
        .push(
            place,
            Op::Power {
                child: wire,
                copies: NonZeroU128::new(160).unwrap(),
            },
        )
        .unwrap();
    let plan = a.plan(&[root]).unwrap();
    let normal = LaminarMinRankLimits::default();
    let result = expression_minimum_rank_laminar(&plan, normal)
        .unwrap()
        .unwrap();
    assert_eq!(result.rank.limbs_le(), [0, 0, 0, 0, 0, 1]);
    assert!(matches!(
        expression_minimum_rank_laminar(
            &plan,
            LaminarMinRankLimits {
                max_scratch_bytes: 0,
                ..normal
            }
        ),
        Err(LaminarMinRankError::ScratchLimit)
    ));
    assert!(matches!(
        expression_minimum_rank_laminar(
            &plan,
            LaminarMinRankLimits {
                exact: InvariantLimits {
                    max_work: 0,
                    ..normal.exact
                },
                ..normal
            }
        ),
        Err(LaminarMinRankError::Exact(InvariantError::WorkLimit))
    ));
    assert!(matches!(
        expression_minimum_rank_laminar(
            &plan,
            LaminarMinRankLimits {
                exact: InvariantLimits {
                    max_limbs: NonZeroUsize::new(4).unwrap(),
                    ..normal.exact
                },
                ..normal
            }
        ),
        Err(LaminarMinRankError::Exact(InvariantError::LimbLimit))
    ));
}

#[test]
fn one_root_request_and_nontrivial_cut_are_required() {
    let mut a = arena(1);
    let root = diagonal(&mut a, &[0], 4);
    let limits = LaminarMinRankLimits::default();
    assert!(
        expression_minimum_rank_laminar(&a.plan(&[root]).unwrap(), limits)
            .unwrap()
            .is_none()
    );
    assert!(matches!(
        expression_minimum_rank_laminar(&a.plan(&[]).unwrap(), limits),
        Err(LaminarMinRankError::RootCount { actual: 0 })
    ));
    assert!(matches!(
        expression_minimum_rank_laminar(&a.plan(&[root, root]).unwrap(), limits),
        Err(LaminarMinRankError::RootCount { actual: 2 })
    ));
}

#[test]
fn structural_checker_matches_independent_pairwise_crossing_predicate() {
    fn crosses<T: PartialEq>(first: &[T], second: &[T]) -> bool {
        first.iter().any(|site| second.contains(site))
            && first.iter().any(|site| !second.contains(site))
            && second.iter().any(|site| !first.contains(site))
    }

    let mut seed = 0x318e_7180_b849_81ad;
    for _ in 0..300 {
        let n = 6;
        let mut a = arena(n);
        let all: Vec<_> = (0..n).collect();
        let p = placement(&mut a, &all);
        let mut supports = vec![];
        let mut children = vec![];
        for _ in 0..draw(&mut seed, 10) {
            let selected: Vec<_> = all
                .iter()
                .copied()
                .filter(|_| draw(&mut seed, 2) != 0)
                .collect();
            if !selected.is_empty() {
                children.push(diagonal(&mut a, &selected, 2));
                supports.push(selected);
            }
        }
        let expected_crossing = supports
            .iter()
            .enumerate()
            .any(|(i, left)| supports[..i].iter().any(|right| crosses(left, right)));
        let root = a.push(p, Op::Product { children }).unwrap();
        let plan = a.plan(&[root]).unwrap();
        match expression_minimum_rank_laminar(&plan, LaminarMinRankLimits::default()) {
            Err(LaminarMinRankError::CrossingSupports { first, second }) => {
                assert!(expected_crossing);
                assert!(crosses(
                    a.placement_sites(first).unwrap(),
                    a.placement_sites(second).unwrap()
                ));
            }
            Ok(Some(result)) => {
                assert!(!expected_crossing);
                assert_eq!((result.rank, result.side), exhaustive(&a, root, n));
            }
            other => panic!("unexpected result: {other:?}"),
        }
    }
}

#[test]
fn rank_neutral_and_unreachable_crossings_do_not_restrict_the_solver() {
    let mut a = arena(4);
    let active = diagonal(&mut a, &[0, 1], 3);
    let neutral_crossing = diagonal(&mut a, &[1, 2], 1);
    let unreachable_crossing = diagonal(&mut a, &[1, 2, 3], 7);
    let place = placement(&mut a, &[1, 3]);
    let unit = a.push(place, Op::Unit).unwrap();
    let neutral_sum = a
        .push(
            place,
            Op::BlockSum {
                terms: vec![term(unit, 1)],
            },
        )
        .unwrap();
    let all = placement(&mut a, &[0, 1, 2, 3]);
    let root = a
        .push(
            all,
            Op::Product {
                children: vec![active, neutral_crossing, neutral_sum],
            },
        )
        .unwrap();
    let plan = a.plan(&[root]).unwrap();
    assert!(!plan.node_ids().contains(&unreachable_crossing));
    let out = expression_minimum_rank_laminar(&plan, LaminarMinRankLimits::default())
        .unwrap()
        .unwrap();
    assert_eq!(out.candidates_evaluated, 2);
    assert_eq!(out.rank.checked_value(), Some(1));
    assert_eq!(out.side, [false, false, true, false]);
    assert_eq!((out.rank, out.side), exhaustive(&a, root, 4));
}

#[test]
fn one_copy_wrapper_does_not_hide_an_active_child_support() {
    let mut a = arena(3);
    let ab = diagonal(&mut a, &[0, 1], 2);
    let bc = placement(&mut a, &[1, 2]);
    let unit = a.push(bc, Op::Unit).unwrap();
    let active_sum = a
        .push(
            bc,
            Op::BlockSum {
                terms: vec![term(unit, 2)],
            },
        )
        .unwrap();
    let wrapper = a
        .push(
            bc,
            Op::BlockSum {
                terms: vec![term(active_sum, 1)],
            },
        )
        .unwrap();
    let place = placement(&mut a, &[0, 1, 2]);
    let root = a
        .push(
            place,
            Op::Product {
                children: vec![ab, wrapper],
            },
        )
        .unwrap();
    let error =
        expression_minimum_rank_laminar(&a.plan(&[root]).unwrap(), LaminarMinRankLimits::default())
            .unwrap_err();
    assert!(matches!(
        error,
        LaminarMinRankError::CrossingSupports { first, second }
            if first == a.node(ab).unwrap().placement && second == bc
    ));
}

#[test]
fn candidate_local_inactivity_is_exact_and_overflow_is_not_skipped_globally() {
    let mut a = arena(4);
    let wire = diagonal(&mut a, &[0, 2], 2);
    let place = a.node(wire).unwrap().placement;
    let huge = a
        .push(
            place,
            Op::Power {
                child: wire,
                copies: NonZeroU128::new(200).unwrap(),
            },
        )
        .unwrap();
    let root_place = placement(&mut a, &[0, 1, 2, 3]);
    let root = a.push(root_place, Op::Lift { child: huge }).unwrap();
    let plan = a.plan(&[root]).unwrap();
    let normal = LaminarMinRankLimits::default();
    let out = expression_minimum_rank_laminar(&plan, normal)
        .unwrap()
        .unwrap();
    assert_eq!(out.rank.checked_value(), Some(1));
    assert_eq!(out.side, [false, true, false, false]);
    assert_eq!(out.candidates_evaluated, 2);
    assert_eq!((out.rank, out.side), exhaustive(&a, root, 4));

    // The rank-one candidate is encountered first. The query still must
    // honor its all-candidate contract and fail if another rank exceeds
    // the configured limb cap, rather than silently returning a partial run.
    assert!(matches!(
        expression_minimum_rank_laminar(
            &plan,
            LaminarMinRankLimits {
                exact: InvariantLimits {
                    max_limbs: NonZeroUsize::new(4).unwrap(),
                    ..normal.exact
                },
                ..normal
            }
        ),
        Err(LaminarMinRankError::Exact(InvariantError::LimbLimit))
    ));
}

#[test]
fn supplied_exceptions_match_exhaustive_canonical_masks() {
    use tensor_geometry::expression::expression_minimum_rank_almost_laminar;
    for n in 4..=8 {
        for seed in 0..24 {
            let mut a = arena(n);
            let universe: Vec<_> = (0..n).collect();
            let pair_a = [0, 1 + seed % (n - 2)];
            let pair_b = [1 + (seed / 2) % (n - 2), n - 1];
            let mut children = Vec::new();
            for start in (0..n - 1).step_by(2) {
                children.push(diagonal(&mut a, &[start, start + 1], 2));
            }
            children.push(diagonal(&mut a, &pair_a, (2 + seed % 5) as u32));
            children.push(diagonal(&mut a, &pair_b, (3 + seed % 7) as u32));
            let x = placement(&mut a, &pair_a);
            let y = placement(&mut a, &pair_b);
            let p = placement(&mut a, &universe);
            let root = a.push(p, Op::Product { children }).unwrap();
            let plan = a.plan(&[root]).unwrap();
            let result = expression_minimum_rank_almost_laminar(
                &plan,
                &[x, y],
                LaminarMinRankLimits::default(),
            )
            .unwrap()
            .unwrap();
            assert_eq!((result.rank, result.side), exhaustive(&a, root, n));
            assert!(result.candidates_evaluated <= 4 * (n - 1) + 5);
        }
    }
}

#[test]
fn supplied_exceptions_validate_supports_and_limits() {
    use tensor_geometry::expression::expression_minimum_rank_almost_laminar;
    let mut a = arena(4);
    let p = placement(&mut a, &[0, 1, 2, 3]);
    let x = placement(&mut a, &[0, 1]);
    let neutral = placement(&mut a, &[0, 2]);
    let left = diagonal(&mut a, &[0, 1], 3);
    let right = diagonal(&mut a, &[1, 2], 7);
    let unit = diagonal(&mut a, &[0, 2], 1);
    let root = a
        .push(
            p,
            Op::Product {
                children: vec![left, right, unit],
            },
        )
        .unwrap();
    let plan = a.plan(&[root]).unwrap();
    let limits = LaminarMinRankLimits::default();
    assert!(matches!(
        expression_minimum_rank_almost_laminar(&plan, &[], limits),
        Err(LaminarMinRankError::CrossingSupports { .. })
    ));
    for input in [&[neutral][..], &[p], &[x, x]] {
        assert!(matches!(
            expression_minimum_rank_almost_laminar(&plan, input, limits),
            Err(LaminarMinRankError::InvalidException { .. })
        ));
    }
    assert!(matches!(
        expression_minimum_rank_almost_laminar(
            &plan,
            &[x],
            LaminarMinRankLimits {
                max_scratch_bytes: 0,
                ..limits
            }
        ),
        Err(LaminarMinRankError::ScratchLimit)
    ));
    assert!(matches!(
        expression_minimum_rank_almost_laminar(
            &plan,
            &[x],
            LaminarMinRankLimits {
                exact: InvariantLimits {
                    max_work: 0,
                    ..limits.exact
                },
                ..limits
            }
        ),
        Err(LaminarMinRankError::Exact(InvariantError::WorkLimit))
    ));
}

#[test]
fn automatic_exceptions_match_independent_counts_and_exhaustive_cuts() {
    use tensor_geometry::expression::{
        expression_minimum_rank_almost_laminar, expression_minimum_rank_almost_laminar_auto,
    };
    let universe = [0, 1, 2, 3, 4, 5];
    let mut random = 0x94d0_49bbu32;
    for trial in 0..96 {
        let mut a = arena(6);
        let full = placement(&mut a, &universe);
        let mut supports = Vec::<u32>::new();
        let mut children = Vec::new();
        while supports.len() < 3 + trial % 5 {
            random ^= random << 13;
            random ^= random >> 17;
            random ^= random << 5;
            let bits = random & 63;
            if !(2..=5).contains(&bits.count_ones()) || supports.contains(&bits) {
                continue;
            }
            supports.push(bits);
            let sites: Vec<_> = universe
                .iter()
                .copied()
                .filter(|&j| bits & (1 << j) != 0)
                .collect();
            children.push(diagonal(&mut a, &sites, 2 + random % 4));
        }
        // Neutral placement is deliberately ignored by the oracle below.
        children.push(diagonal(&mut a, &[0, 2, 5], 1));
        let root = a.push(full, Op::Product { children }).unwrap();
        let plan = a.plan(&[root]).unwrap();
        let limits = LaminarMinRankLimits::default();

        // Enumerate all support deletions by bit masks, independently of
        // hierarchy insertion, and test crossings directly by set algebra.
        let expected = (0u32..1 << supports.len())
            .filter(|&mask| {
                supports.iter().enumerate().all(|(i, &x)| {
                    mask & (1 << i) != 0
                        || supports[..i].iter().enumerate().all(|(j, &y)| {
                            let intersection = x & y;
                            mask & (1 << j) != 0
                                || intersection == 0
                                || intersection == x
                                || intersection == y
                        })
                })
            })
            .map(|mask| mask.count_ones() as usize)
            .min()
            .unwrap();
        if let Some(maximum) = expected.checked_sub(1) {
            assert!(
                matches!(
                    expression_minimum_rank_almost_laminar_auto(&plan, maximum, limits),
                    Err(LaminarMinRankError::ExceptionLimit { maximum: found }) if found == maximum
                ),
                "trial {trial}"
            );
        }
        let result = expression_minimum_rank_almost_laminar_auto(&plan, expected, limits)
            .unwrap()
            .unwrap();
        let again = expression_minimum_rank_almost_laminar_auto(&plan, usize::MAX, limits)
            .unwrap()
            .unwrap();
        assert_eq!(result.exceptions.len(), expected, "trial {trial}");
        assert_eq!(result.exceptions, again.exceptions, "trial {trial}");
        let manual = expression_minimum_rank_almost_laminar(&plan, &result.exceptions, limits)
            .unwrap()
            .unwrap();
        assert_eq!(
            result.minimum.candidates_evaluated,
            manual.candidates_evaluated
        );
        assert_eq!(
            (result.minimum.rank, result.minimum.side),
            exhaustive(&a, root, 6),
            "trial {trial}"
        );
    }
}

#[test]
fn automatic_exception_search_shares_work_and_enforces_scratch_limits() {
    use tensor_geometry::expression::{
        expression_minimum_rank_almost_laminar, expression_minimum_rank_almost_laminar_auto,
    };
    let mut a = arena(4);
    let place = placement(&mut a, &[0, 1, 2, 3]);
    let x = diagonal(&mut a, &[0, 1], 2);
    let y = diagonal(&mut a, &[1, 2], 3);
    let root = a
        .push(
            place,
            Op::Product {
                children: vec![x, y],
            },
        )
        .unwrap();
    let plan = a.plan(&[root]).unwrap();
    let limits = LaminarMinRankLimits::default();
    let auto = expression_minimum_rank_almost_laminar_auto(&plan, 1, limits)
        .unwrap()
        .unwrap();
    let mut low = 0;
    let mut high = limits.exact.max_work;
    while low < high {
        let mid = low + (high - low) / 2;
        let mut smaller = limits;
        smaller.exact.max_work = mid;
        if expression_minimum_rank_almost_laminar(&plan, &auto.exceptions, smaller).is_ok() {
            high = mid;
        } else {
            low = mid + 1;
        }
    }
    let mut smaller = limits;
    smaller.exact.max_work = low;
    assert!(expression_minimum_rank_almost_laminar(&plan, &auto.exceptions, smaller).is_ok());
    assert!(matches!(
        expression_minimum_rank_almost_laminar_auto(&plan, 1, smaller),
        Err(LaminarMinRankError::Exact(InvariantError::WorkLimit))
    ));
    smaller.exact.max_work = 0;
    assert!(matches!(
        expression_minimum_rank_almost_laminar_auto(&plan, 0, smaller),
        Err(LaminarMinRankError::Exact(InvariantError::WorkLimit))
    ));
    smaller.max_scratch_bytes = 0;
    assert!(matches!(
        expression_minimum_rank_almost_laminar_auto(&plan, 1, smaller),
        Err(LaminarMinRankError::ScratchLimit)
    ));
}
