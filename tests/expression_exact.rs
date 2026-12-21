use tensor_geometry::{
    Point,
    expression::{
        Arena, BlockTerm, InvariantError, InvariantLimits, NodeId, Op, PlacementId,
        expression_cut_rank, expression_invariants, expression_support_count,
    },
};
use std::num::{NonZeroU32, NonZeroU128, NonZeroUsize};

fn arena_with_placement(n: usize) -> (Arena, PlacementId) {
    // Reverse the coordinate order so canonical IDs do not simply follow x.
    let points = (0..n)
        .rev()
        .map(|x| Point::new(x as f64, 0.).unwrap())
        .collect();
    let mut arena = Arena::new(points).unwrap();
    let sites: Vec<_> = (0..n).rev().map(|i| arena.site(i).unwrap()).collect();
    let placement = arena.placement(&sites).unwrap();
    (arena, placement)
}

fn diagonal(cardinality: u32) -> Op {
    Op::Diagonal {
        cardinality: NonZeroU32::new(cardinality).unwrap(),
    }
}

fn copies(n: u128) -> NonZeroU128 {
    NonZeroU128::new(n).unwrap()
}

fn limited(limbs: usize, work: usize) -> InvariantLimits {
    InvariantLimits {
        max_limbs: NonZeroUsize::new(limbs).unwrap(),
        max_work: work,
    }
}

fn singleton_ranks(arena: &Arena, root: NodeId) -> [Option<u128>; 3] {
    [0, 1, 2].map(|i| {
        let mut cut = [false; 3];
        cut[i] = true;
        expression_cut_rank(arena, root, &cut, InvariantLimits::default())
            .unwrap()
            .checked_value()
    })
}

#[test]
fn padded_triangle_blocks_keep_sites_and_add_only_proper_cut_ranks() {
    let (mut arena, abc) = arena_with_placement(3);
    let [a, b, c] = [0, 1, 2].map(|i| arena.site(i).unwrap());
    assert_eq!(arena.placement_sites(abc).unwrap(), &[a, b, c]);
    let ab = arena.placement(&[a, b]).unwrap();
    let ac = arena.placement(&[a, c]).unwrap();
    let ab_wire = arena.push(ab, diagonal(2)).unwrap();
    let ac_wire = arena.push(ac, diagonal(2)).unwrap();
    let p = arena.push(abc, Op::Lift { child: ab_wire }).unwrap();
    let q = arena.push(abc, Op::Lift { child: ac_wire }).unwrap();
    let block = arena
        .push(
            abc,
            Op::BlockSum {
                terms: vec![
                    BlockTerm {
                        child: p,
                        copies: copies(1),
                    },
                    BlockTerm {
                        child: q,
                        copies: copies(1),
                    },
                ],
            },
        )
        .unwrap();
    let product = arena
        .push(
            abc,
            Op::Product {
                children: vec![ab_wire, ac_wire],
            },
        )
        .unwrap();
    let state = expression_invariants(&arena, block, InvariantLimits::default()).unwrap();
    let dims: Vec<_> = state
        .local_dimensions()
        .iter()
        .map(|v| v.checked_value())
        .collect();
    assert_eq!(dims, [Some(4), Some(3), Some(3)]);
    assert_eq!(state.ambient_entry_count().checked_value(), Some(36));
    assert_eq!(state.nonzero_entry_count().checked_value(), Some(4));
    assert_eq!(state.squared_frobenius_norm(), state.nonzero_entry_count());
    assert_eq!(state.log2_frobenius_norm(), Some(1.));
    assert_eq!(singleton_ranks(&arena, block), [Some(4), Some(3), Some(3)]);
    assert_eq!(
        singleton_ranks(&arena, product),
        [Some(4), Some(2), Some(2)]
    );
    for side in [[false; 3], [true; 3]] {
        assert_eq!(
            expression_cut_rank(&arena, block, &side, InvariantLimits::default())
                .unwrap()
                .checked_value(),
            Some(1)
        );
    }
}

#[test]
fn exact_order_distinguishes_neighbors_past_u128_even_with_equal_float_estimates() {
    let (mut arena, placement) = arena_with_placement(2);
    let unit = arena.push(placement, Op::Unit).unwrap();
    let make = |arena: &mut Arena, extra: Option<u128>| {
        let mut terms = vec![BlockTerm {
            child: unit,
            copies: copies(u128::MAX),
        }];
        if let Some(extra) = extra {
            terms.push(BlockTerm {
                child: unit,
                copies: copies(extra),
            });
        }
        arena.push(placement, Op::BlockSum { terms }).unwrap()
    };
    let max = make(&mut arena, None);
    let successor = make(&mut arena, Some(1));
    let successor2 = make(&mut arena, Some(2));
    let limits = InvariantLimits::default();
    let rank = |id| expression_cut_rank(&arena, id, &[false, true], limits).unwrap();
    let [a, b, c] = [max, successor, successor2].map(rank);
    assert_eq!(a.checked_value(), Some(u128::MAX));
    assert!(!b.is_zero());
    assert_eq!(b.checked_value(), None);
    assert_eq!(b.limbs_le(), &[0, 0, 0, 0, 1]);
    assert_eq!(c.limbs_le(), &[1, 0, 0, 0, 1]);
    assert_eq!(b.log2(), c.log2());
    assert!(a < b && b < c);
    let mut sorted = [c.clone(), a.clone(), b.clone()];
    sorted.sort();
    assert_eq!(sorted, [a, b, c]);

    let stats = expression_invariants(&arena, max, limits).unwrap();
    // (2^128 - 1)^2 = (2^128 - 2) * 2^128 + 1.
    assert_eq!(
        stats.ambient_entry_count().limbs_le(),
        &[1, 0, 0, 0, u32::MAX - 1, u32::MAX, u32::MAX, u32::MAX],
    );
}

#[test]
fn a_proper_root_cut_can_skip_a_trivial_child_with_an_enormous_power() {
    let (mut arena, abc) = arena_with_placement(3);
    let [a, b] = [0, 1].map(|i| arena.site(i).unwrap());
    let ab = arena.placement(&[a, b]).unwrap();
    let wire = arena.push(ab, diagonal(2)).unwrap();
    let huge = arena
        .push(
            ab,
            Op::Power {
                child: wire,
                copies: copies(u128::MAX),
            },
        )
        .unwrap();
    let lift = arena.push(abc, Op::Lift { child: huge }).unwrap();
    let caps = limited(1, 1000);
    assert!(matches!(
        expression_invariants(&arena, lift, caps),
        Err(InvariantError::LimbLimit)
    ));
    assert!(matches!(
        expression_cut_rank(&arena, lift, &[true, false, false], caps),
        Err(InvariantError::LimbLimit)
    ));
    assert_eq!(
        expression_cut_rank(&arena, lift, &[false, false, true], caps)
            .unwrap()
            .checked_value(),
        Some(1)
    );
}

#[test]
fn support_query_does_not_pay_for_the_ambient_product() {
    let (mut arena, placement) = arena_with_placement(4);
    let diagonal = arena.push(placement, diagonal(u32::MAX)).unwrap();
    let caps = limited(1, 1000);
    assert!(matches!(
        expression_invariants(&arena, diagonal, caps),
        Err(InvariantError::LimbLimit)
    ));
    assert_eq!(
        expression_support_count(&arena, diagonal, caps)
            .unwrap()
            .checked_value(),
        Some(u128::from(u32::MAX))
    );
}

#[test]
fn budget_depends_on_reachable_nodes_and_memoization_keeps_repeated_factors() {
    let (mut arena, placement) = arena_with_placement(2);
    let trivial = arena.push(placement, Op::Unit).unwrap();
    let mut disconnected = arena.push(placement, diagonal(2)).unwrap();
    for _ in 0..2_000 {
        disconnected = arena
            .push(
                placement,
                Op::Power {
                    child: disconnected,
                    copies: copies(2),
                },
            )
            .unwrap();
    }
    let wire = arena.push(placement, diagonal(2)).unwrap();
    let root = arena
        .push(
            placement,
            Op::Product {
                children: vec![wire, wire, trivial],
            },
        )
        .unwrap();
    let caps = limited(1, 100);
    assert_eq!(
        expression_support_count(&arena, root, caps)
            .unwrap()
            .checked_value(),
        Some(4)
    );
    assert_eq!(
        expression_cut_rank(&arena, root, &[true, false], caps)
            .unwrap()
            .checked_value(),
        Some(4)
    );
    assert!(matches!(
        expression_support_count(&arena, disconnected, caps),
        Err(InvariantError::WorkLimit)
    ));
    assert!(matches!(
        expression_invariants(&arena, root, limited(1, 0)),
        Err(InvariantError::WorkLimit)
    ));
}

#[test]
fn wrong_arena_and_wrong_length_are_not_numeric_failures() {
    let (mut first, first_p) = arena_with_placement(2);
    let root = first.push(first_p, Op::Unit).unwrap();
    let (mut second, second_p) = arena_with_placement(2);
    second.push(second_p, Op::Unit).unwrap();
    let limits = InvariantLimits::default();
    assert!(matches!(
        expression_support_count(&second, root, limits),
        Err(InvariantError::Circuit(_))
    ));
    assert!(matches!(
        expression_cut_rank(&first, root, &[true], limits),
        Err(InvariantError::CutLength {
            expected: 2,
            actual: 1
        })
    ));
}
