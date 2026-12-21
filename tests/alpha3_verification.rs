//! Bounded independent alpha.3 witnesses; builds on the released alpha.2 API.

use tensor_geometry::{
    Point,
    expression::{Arena, BlockTerm, InvariantLimits, NodeId, Op, expression_cut_rank},
};
use std::num::{NonZeroU32, NonZeroU128};

#[path = "expression_verification/oracle.rs"]
mod oracle;
use oracle::{Dense, angular_masses, canonical, close, integrated_rank};

const XY: [(f64, f64); 4] = [(0., 0.), (2., 0.), (2., 2.), (0., 2.)];
const PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
type Wire = (usize, usize, u32);
const LEFT: &[Wire] = &[(0, 2, 2), (0, 3, 3), (1, 3, 3)]; // AC2 * AD3 * BD3
const RIGHT: &[Wire] = &[(1, 2, 3), (2, 3, 2)]; // BC3 * CD2
const ADVERSARY: [&[Wire]; 2] = [LEFT, RIGHT];

fn cut_flags(n: usize, mask: usize) -> Vec<bool> {
    (0..n).map(|i| (mask & (1 << i)) != 0).collect()
}

fn rank(arena: &Arena, root: NodeId, n: usize, cut: usize) -> u128 {
    expression_cut_rank(arena, root, &cut_flags(n, cut), InvariantLimits::default())
        .unwrap()
        .checked_value()
        .unwrap()
}

fn sum_of_wire_products(n: usize, blocks: &[&[Wire]]) -> (Arena, NodeId) {
    let points = XY[..n]
        .iter()
        .map(|&(x, y)| Point::new(x, y).unwrap())
        .collect();
    let mut arena = Arena::new(points).unwrap();
    let ids: Vec<_> = (0..n).map(|i| arena.site(i).unwrap()).collect();
    let placement = arena.placement(&ids).unwrap();
    let terms = blocks
        .iter()
        .map(|wires| {
            let children = wires
                .iter()
                .map(|&(i, j, d)| {
                    let at = arena.placement(&[ids[j], ids[i]]).unwrap();
                    arena
                        .push(
                            at,
                            Op::Diagonal {
                                cardinality: NonZeroU32::new(d).unwrap(),
                            },
                        )
                        .unwrap()
                })
                .collect();
            let child = arena.push(placement, Op::Product { children }).unwrap();
            BlockTerm {
                child,
                copies: NonZeroU128::MIN,
            }
        })
        .collect();
    let root = arena.push(placement, Op::BlockSum { terms }).unwrap();
    (arena, root)
}

fn dense_product(n: usize, wires: &[Wire]) -> Dense {
    wires.iter().fold(Dense::unit(n), |product, &(i, j, d)| {
        product.product(&Dense::diagonal(n, &[i, j], d as usize))
    })
}

fn bit(mask: usize, i: usize) -> bool {
    mask & (1 << i) != 0
}
fn splits(mask: usize, (i, j): (usize, usize)) -> bool {
    bit(mask, i) != bit(mask, j)
}
fn other_component(edges: usize) -> usize {
    let mut home = 1_usize;
    loop {
        let mut next = home;
        for (k, &(i, j)) in PAIRS.iter().enumerate() {
            if bit(edges, k) && splits(home, (i, j)) {
                next |= (1 << i) | (1 << j);
            }
        }
        if next == home {
            return 0b1111 ^ home;
        }
        home = next;
    }
}

fn exhaustive_tree_witnesses(
    pair_bound: [usize; 6],
    true_ranks: &[usize; 8],
) -> (usize, Vec<(usize, usize)>) {
    let trees: Vec<_> = (0_usize..64)
        .filter(|&edges| edges.count_ones() == 3 && other_component(edges) == 0)
        .map(|edges| {
            let selected: Vec<_> = (0..6).filter(|&i| bit(edges, i)).collect();
            let weight = selected.iter().map(|&i| pair_bound[i]).sum::<usize>();
            let bottleneck = selected.iter().map(|&i| pair_bound[i]).min().unwrap();
            let optimum = selected
                .iter()
                .map(|&i| true_ranks[other_component(edges ^ (1 << i)) >> 1])
                .min()
                .unwrap();
            (weight, bottleneck, (edges, optimum))
        })
        .collect();
    let largest = trees.iter().map(|t| t.0).max().unwrap();
    let winners: Vec<_> = trees.iter().filter(|t| t.0 == largest).collect();
    let lower = winners[0].1;
    assert!(winners.iter().all(|t| t.1 == lower));
    (lower, winners.iter().map(|t| t.2).collect())
}

#[test]
fn explicit_four_site_bracket_is_not_a_certificate_of_optimality() {
    let (a, root) = sum_of_wire_products(4, &ADVERSARY);
    let [left, right] = ADVERSARY.map(|w| dense_product(4, w));
    let tensor = Dense::blocks(4, &[0, 1, 2, 3], &[(&left, 1), (&right, 1)]);
    assert_eq!(tensor.support.len(), 24);
    assert_eq!(tensor.ambient(), 3696);
    let true_ranks: [usize; 8] = std::array::from_fn(|m| tensor.rank(m << 1));
    assert_eq!(true_ranks, [1, 6, 8, 8, 11, 9, 21, 7]);
    for (m, &r) in true_ranks.iter().enumerate() {
        assert_eq!(rank(&a, root, 4, m << 1), r as u128);
    }
    let optimum = *true_ranks[1..].iter().min().unwrap();

    let lower1 = [&left, &right]
        .into_iter()
        .map(|d| (1..8).map(|m| d.rank(m << 1)).min().unwrap())
        .sum::<usize>();
    let lower2 = (1..8)
        .map(|m| {
            2 + ADVERSARY
                .iter()
                .flat_map(|w| w.iter())
                .filter(|&&(i, j, _)| splits(m << 1, (i, j)))
                .map(|&(_, _, d)| d as usize - 1)
                .sum::<usize>()
        })
        .min()
        .unwrap();
    let pair_bound = PAIRS.map(|pair| {
        ADVERSARY
            .iter()
            .map(|w| {
                w.iter()
                    .find(|&&(i, j, _)| (i, j) == pair)
                    .map_or(1, |&(_, _, d)| d as usize)
            })
            .sum::<usize>()
    });
    let conditional = PAIRS.map(|pair| {
        [&left, &right]
            .into_iter()
            .map(|d| {
                (1..8)
                    .filter(|&m| splits(m << 1, pair))
                    .map(|m| d.rank(m << 1))
                    .min()
                    .unwrap()
            })
            .sum::<usize>()
    });
    assert_eq!(pair_bound, [2, 3, 4, 4, 4, 3]);
    assert_eq!(conditional, [4, 3, 4, 5, 5, 4]);
    for (k, &pair) in PAIRS.iter().enumerate() {
        for m in (1..8).filter(|&m| splits(m << 1, pair)) {
            assert!(pair_bound[k] <= conditional[k] && conditional[k] <= true_ranks[m]);
        }
    }

    let relaxation = |weights: [usize; 6]| {
        (1..8)
            .map(|m| {
                (0..6)
                    .filter(|&i| splits(m << 1, PAIRS[i]))
                    .map(|i| weights[i])
                    .max()
                    .unwrap()
            })
            .min()
            .unwrap()
    };
    let (lower3, winners) = exhaustive_tree_witnesses(pair_bound, &true_ranks);
    assert_eq!(lower3, relaxation(pair_bound));
    assert_eq!(winners, [(0b011100, 7)]); // the unique maximum tree is A-D-B-C
    let strong = lower1.max(lower2).max(lower3).max(relaxation(conditional));
    assert_eq!(
        (lower1, lower2, lower3, relaxation(conditional)),
        (3, 5, 4, 4)
    );
    assert_eq!((strong, optimum, winners[0].1), (5, 6, 7));

    // This witness does not require the minimum to have positive geometric
    // mass. Here it does, and the explicit integral exceeds the spectral cost.
    let angular = angular_masses(&XY);
    assert!(angular[&canonical(0b0010, 4)] > 0.);
    close(angular.values().sum(), 4., "square cut mass");
    assert!(integrated_rank(&tensor, &angular) > a.evaluate(root).unwrap());
}

#[test]
fn three_stars_have_arbitrarily_weak_lower_bounds_with_large_dimensions() {
    for d in [2_u32, 3, 5, u32::MAX] {
        let stars = [
            [(0, 1, d), (0, 2, d)],
            [(0, 1, d), (1, 2, d)],
            [(0, 2, d), (1, 2, d)],
        ];
        let wires: Vec<&[Wire]> = stars.iter().map(|x| x.as_slice()).collect();
        let (a, root) = sum_of_wire_products(3, &wires);
        let big = u128::from(d);
        let optimum = big * big + 2 * big;
        for mask in [0b010, 0b100, 0b110] {
            assert_eq!(rank(&a, root, 3, mask), optimum);
        }
        let expected = [3 * big, 4 * big - 1, 2 * big + 1, 3 * big];
        assert_eq!(*expected.iter().max().unwrap(), 4 * big - 1);
        assert!(expected.into_iter().all(|x| x < optimum));
        if d < 10 {
            let t: Vec<_> = stars.iter().map(|w| dense_product(3, w)).collect();
            let refs: Vec<_> = t.iter().map(|x| (x, 1)).collect();
            let full = Dense::blocks(3, &[0, 1, 2], &refs);
            let lower1 = t
                .iter()
                .map(|x| [2, 4, 6].into_iter().map(|m| x.rank(m)).min().unwrap())
                .sum::<usize>();
            let lower2 = [2, 4, 6]
                .into_iter()
                .map(|m| {
                    3 + stars
                        .iter()
                        .flatten()
                        .filter(|&&(i, j, _)| splits(m, (i, j)))
                        .map(|&(_, _, d)| d as usize - 1)
                        .sum::<usize>()
                })
                .min()
                .unwrap();
            assert_eq!([lower1 as u128, lower2 as u128], expected[..2]);
            for mask in [2, 4, 6] {
                assert_eq!(full.rank(mask) as u128, optimum);
            }
        }
    }
}

#[path = "alpha3_verification/certified.rs"]
mod certified;
#[path = "alpha3_verification/coordinates.rs"]
mod coordinates;
#[path = "alpha3_verification/rank_bounds.rs"]
mod rank_bounds;
