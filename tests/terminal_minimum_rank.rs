use std::num::{NonZeroU32, NonZeroU128};
use tensor_geometry::{
    Point,
    expression::{
        Arena, BlockTerm, InvariantError, MinRankBoundsError, MinRankBoundsLimits, Op, SiteId,
        expression_minimum_rank_between,
    },
};

fn arena(sites: u32) -> Arena {
    Arena::new(
        (0..sites)
            .map(|i| Point::new(f64::from(i), 0.0).unwrap())
            .collect(),
    )
    .unwrap()
}

fn labels<const N: usize>(arena: &Arena) -> [SiteId; N] {
    std::array::from_fn(|i| arena.site(i).unwrap())
}

#[test]
fn bracket_improves_and_proves_oriented_canonical_witness() {
    let mut arena = arena(3);
    let [a, b, c] = labels(&arena);
    let ab = arena.placement(&[a, b]).unwrap();
    let bc = arena.placement(&[b, c]).unwrap();
    let full = arena.placement(&[a, b, c]).unwrap();
    let ab = arena
        .push(
            ab,
            Op::Diagonal {
                cardinality: NonZeroU32::new(2).unwrap(),
            },
        )
        .unwrap();
    let bc = arena
        .push(
            bc,
            Op::Diagonal {
                cardinality: NonZeroU32::new(3).unwrap(),
            },
        )
        .unwrap();
    let root = arena
        .push(
            full,
            Op::Product {
                children: vec![ab, bc],
            },
        )
        .unwrap();
    let plan = arena.plan(&[root]).unwrap();
    let limits = MinRankBoundsLimits::default();

    let init = expression_minimum_rank_between(&plan, &[a], &[c], 0, limits).unwrap();
    assert_eq!(init.lower_bound().checked_value(), Some(1));
    assert_eq!(init.upper_bound().checked_value(), Some(3));
    assert_eq!(init.upper_side(), &[false, false, true]);
    assert!(init.canonical_minimum().is_none());

    let exact = expression_minimum_rank_between(&plan, &[a], &[c], 2, limits).unwrap();
    let (rank, side) = exact.canonical_minimum().unwrap();
    assert_eq!(rank.checked_value(), Some(2));
    assert_eq!(side, &[false, true, true]);
    assert_eq!(exact.refinements(), 2);

    let reverse = expression_minimum_rank_between(&plan, &[c], &[a], 8, limits).unwrap();
    assert_eq!(
        reverse.canonical_minimum().unwrap().1,
        &[true, false, false]
    );
    let fully_pinned = expression_minimum_rank_between(&plan, &[a, b], &[c], 0, limits).unwrap();
    assert_eq!(
        fully_pinned.canonical_minimum().unwrap().0.checked_value(),
        Some(3)
    );
    assert_eq!(fully_pinned.refinements(), 0);
}

#[test]
fn generated_counted_sums_match_independent_mask_and_rank_oracle() {
    let mut seed = 0x70fb_cea1u32;
    let mut draw = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    for trial in 0..96 {
        let mut arena = arena(5);
        let sites = labels::<5>(&arena);
        let full = arena.placement(&sites).unwrap();
        let mut blocks = Vec::new();
        let mut formula = Vec::new();
        for _ in 0..2 {
            let copies = 1 + u128::from(draw() % 3);
            let mut children = Vec::new();
            let mut factors = Vec::new();
            for _ in 0..4 {
                let mut support = draw() & 31;
                if support == 0 {
                    support = 3;
                }
                let dimension = 2 + draw() % 5;
                let local: Vec<_> = sites
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| support & (1 << i) != 0)
                    .map(|(_, site)| *site)
                    .collect();
                let placement = arena.placement(&local).unwrap();
                children.push(
                    arena
                        .push(
                            placement,
                            Op::Diagonal {
                                cardinality: NonZeroU32::new(dimension).unwrap(),
                            },
                        )
                        .unwrap(),
                );
                factors.push((support, dimension));
            }
            let child = arena.push(full, Op::Product { children }).unwrap();
            blocks.push(BlockTerm {
                child,
                copies: NonZeroU128::new(copies).unwrap(),
            });
            formula.push((copies, factors));
        }
        let root = arena.push(full, Op::BlockSum { terms: blocks }).unwrap();
        let plan = arena.plan(&[root]).unwrap();

        // Independent formula for these explicit full-placement sums of
        // diagonal-wire products. No reasoning from search bounds or code.
        let rank_at = |mask: u32| -> u128 {
            formula
                .iter()
                .map(|(copies, factors)| {
                    let product: u128 = factors
                        .iter()
                        .filter(|(support, _)| {
                            let chosen = support & mask;
                            chosen != 0 && chosen != *support
                        })
                        .map(|(_, d)| u128::from(*d))
                        .product();
                    copies * product
                })
                .sum()
        };
        let mut false_mask = 1 << (trial % 5);
        let mut true_mask = 1 << ((trial + 1 + (draw() % 4) as usize) % 5);
        let extra = 1 << (draw() % 5);
        if extra & (false_mask | true_mask) == 0 {
            if trial % 2 == 0 {
                false_mask |= extra;
            } else {
                true_mask |= extra;
            }
        }
        let selected = |mask| {
            sites
                .iter()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(_, site)| *site)
                .collect::<Vec<_>>()
        };
        let left = selected(false_mask);
        let right = selected(true_mask);
        let (expected, first) = (0..32)
            .filter(|&mask| mask & false_mask == 0 && mask & true_mask == true_mask)
            .map(|mask| (rank_at(mask), mask))
            .min()
            .unwrap();
        let mut previous = (0, u128::MAX);
        for budget in [0, 1, 3, 7, 64] {
            let got = expression_minimum_rank_between(
                &plan,
                &left,
                &right,
                budget,
                MinRankBoundsLimits::default(),
            )
            .unwrap();
            let lower = got.lower_bound().checked_value().unwrap();
            let upper = got.upper_bound().checked_value().unwrap();
            assert!(
                previous.0 <= lower
                    && lower <= expected
                    && expected <= upper
                    && upper <= previous.1
            );
            previous = (lower, upper);
            let mask = got
                .upper_side()
                .iter()
                .enumerate()
                .fold(0, |acc, (i, &v)| acc | (u32::from(v) << i));
            assert_eq!(mask & false_mask, 0);
            assert_eq!(mask & true_mask, true_mask);
            assert_eq!(upper, rank_at(mask));
            assert!(got.refinements() <= budget);
            if let Some((rank, side)) = got.canonical_minimum() {
                assert_eq!(rank.checked_value(), Some(expected));
                assert_eq!(side, got.upper_side());
                assert_eq!(mask, first);
            } else {
                assert_ne!(budget, 64, "trial {trial}");
            }
        }
    }
}

#[test]
fn rejects_terminal_and_resource_errors_without_manufacturing_brackets() {
    let mut a = arena(4);
    let [x, y, z, outside] = labels(&a);
    let full = a.placement(&[x, y, z]).unwrap();
    let root = a
        .push(
            full,
            Op::Diagonal {
                cardinality: NonZeroU32::new(2).unwrap(),
            },
        )
        .unwrap();
    let plan = a.plan(&[root]).unwrap();
    let limits = MinRankBoundsLimits::default();
    let run = |left: &[SiteId], right: &[SiteId], limits| {
        expression_minimum_rank_between(&plan, left, right, 2, limits)
    };
    assert!(matches!(
        run(&[], &[z], limits),
        Err(MinRankBoundsError::MissingTerminalSide)
    ));
    assert!(
        matches!(run(&[x], &[x], limits), Err(MinRankBoundsError::RepeatedTerminal { site }) if site == x)
    );
    assert!(
        matches!(run(&[x,x], &[z], limits), Err(MinRankBoundsError::RepeatedTerminal { site }) if site == x)
    );
    assert!(
        matches!(run(&[outside], &[z], limits), Err(MinRankBoundsError::TerminalOutsideRoot { site }) if site == outside)
    );
    let foreign = arena(4).site(0).unwrap();
    assert!(
        matches!(run(&[foreign], &[z], limits), Err(MinRankBoundsError::TerminalOutsideRoot { site }) if site == foreign)
    );
    let mut tiny = limits;
    tiny.max_scratch_bytes = 0;
    assert!(matches!(
        run(&[x], &[z], tiny),
        Err(MinRankBoundsError::ScratchLimit)
    ));
    tiny = limits;
    tiny.exact.max_work = 0;
    assert!(matches!(
        run(&[x], &[z], tiny),
        Err(MinRankBoundsError::Exact(InvariantError::WorkLimit))
    ));
}
