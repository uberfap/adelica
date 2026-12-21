use super::{Dense, flags};
use std::collections::BTreeMap;
use std::num::{NonZeroU32, NonZeroU128};
use tensor_geometry::{
    Point,
    expression::{Arena, BlockTerm, InvariantLimits, Op, expression_cut_rank},
};

#[test]
fn raw_rank_need_not_be_submodular_with_or_without_a_unit_block() {
    let mut arena = Arena::new(
        super::SQUARE
            .map(|(x, y)| Point::new(x, y).unwrap())
            .to_vec(),
    )
    .unwrap();
    let [a, b, c, d] = std::array::from_fn(|i| arena.site(i).unwrap());
    let full = arena.placement(&[a, b, c, d]).unwrap();
    let binary = Op::Diagonal {
        cardinality: NonZeroU32::new(2).unwrap(),
    };
    let mut children = Vec::new();
    for site in [b, c, d] {
        let wire = arena.placement(&[a, site]).unwrap();
        children.push(arena.push(wire, binary.clone()).unwrap());
    }
    let prod = arena.push(full, Op::Product { children }).unwrap();
    let unit = arena.push(full, Op::Unit).unwrap();
    let block = arena
        .push(
            full,
            Op::BlockSum {
                terms: vec![
                    BlockTerm {
                        child: prod,
                        copies: NonZeroU128::MIN,
                    },
                    BlockTerm {
                        child: unit,
                        copies: NonZeroU128::MIN,
                    },
                ],
            },
        )
        .unwrap();

    let dense = (1..4).fold(Dense::unit(4), |left, i| {
        left.product(&Dense::diagonal(4, &[0, i], 2))
    });
    let augmented = Dense::blocks(4, &[0, 1, 2, 3], &[(&dense, 1), (&Dense::unit(4), 1)]);
    let checks = [0b0011, 0b0101, 0b0001, 0b0111]; // AB, AC, A, ABC
    for (node, dense, expected) in [
        (prod, dense, [4, 4, 8, 2]),
        (block, augmented, [5, 5, 9, 3]),
    ] {
        let values = checks.map(|mask| {
            let from_tensor = dense.rank(mask);
            let actual =
                expression_cut_rank(&arena, node, &flags::<4>(mask), InvariantLimits::default())
                    .unwrap();
            assert_eq!(actual.checked_value(), Some(from_tensor as u128));
            from_tensor
        });
        assert_eq!(values, expected);
        assert!(values[0] + values[1] < values[2] + values[3]);
    }
}

/// A tiny positive-dimensional wire term used only to build explicit tensors
/// and direct exact scalar cut linearizations.
type Wire = (usize, usize); // support mask, cardinality

fn dense_product(n: usize, wires: &[Wire]) -> Dense {
    wires.iter().fold(Dense::unit(n), |product, &(support, d)| {
        let sites: Vec<_> = (0..n).filter(|i| support & (1 << i) != 0).collect();
        product.product(&Dense::diagonal(n, &sites, d))
    })
}

/// Direct checks of M + min Σ m(d_e−1)δ_e, optionally grouping identical
/// supports within each product. The flattening comparator never uses this
/// rank formula or an optimized production minimum solver.
fn linear_score(wires: &[Wire], side: usize, group: bool) -> usize {
    let mut grouped = BTreeMap::new();
    if group {
        for &(support, d) in wires {
            *grouped.entry(support).or_insert(1_usize) *= d;
        }
    }
    if group {
        linear_score(&grouped.into_iter().collect::<Vec<_>>(), side, false)
    } else {
        1 + wires
            .iter()
            .filter(|&&(s, _)| s & side != 0 && s & !side != 0)
            .map(|&(_, d)| d - 1)
            .sum::<usize>()
    }
}

fn verify(n: usize, terms: &[(&[Wire], usize)], exact_grouped: bool) -> [usize; 4] {
    assert!((2..=4).contains(&n));
    let masks: Vec<_> = (1..1 << (n - 1)).map(|k| k << 1).collect();
    let placement: Vec<_> = (0..n).collect();
    let dense_terms: Vec<_> = terms
        .iter()
        .map(|&(w, m)| (dense_product(n, w), m))
        .collect();
    let dense_blocks: Vec<_> = dense_terms.iter().map(|(d, m)| (d, *m)).collect();
    let entire = Dense::blocks(n, &placement, &dense_blocks);
    let minimum = masks.iter().map(|&s| entire.rank(s)).min().unwrap();
    let separate: usize = dense_terms
        .iter()
        .map(|(d, m)| m * masks.iter().map(|&s| d.rank(s)).min().unwrap())
        .sum();

    let linear: Vec<_> = masks
        .iter()
        .map(|&s| {
            terms
                .iter()
                .map(|&(w, m)| m * linear_score(w, s, false))
                .sum::<usize>()
        })
        .collect();
    let grouped: Vec<_> = masks
        .iter()
        .map(|&s| {
            terms
                .iter()
                .map(|&(w, m)| m * linear_score(w, s, true))
                .sum::<usize>()
        })
        .collect();
    for ((&s, &independent), &grouped) in masks.iter().zip(&linear).zip(&grouped) {
        let actual = entire.rank(s);
        assert!(independent <= grouped && grouped <= actual);
        if exact_grouped {
            assert_eq!(grouped, actual);
        }
    }
    let (i, &grouped_lower) = grouped.iter().enumerate().min_by_key(|(_, x)| *x).unwrap();
    let witness = entire.rank(masks[i]);
    let linear_lower = *linear.iter().min().unwrap();
    assert!(separate.max(grouped_lower) <= minimum && minimum <= witness);
    [separate, linear_lower, grouped_lower, minimum]
}

#[test]
fn independent_exact_bounds_for_small_full_block_sums() {
    let ab = 0b0011;
    let bc = 0b0110;
    assert_eq!(
        verify(3, &[(&[(ab, 2)], 1), (&[(bc, 2)], 1)], true),
        [2, 3, 3, 3],
    );
    // Two copies of the same support inside a product are one group.
    assert_eq!(verify(2, &[(&[(ab, 2), (ab, 2)], 1)], true), [4, 3, 4, 4]);

    assert_eq!(
        verify(
            3,
            &[(&[(ab, 2), (ab, 2)], 1), (&[(bc, 2), (bc, 2)], 1)],
            true
        ),
        [2, 4, 5, 5],
    );

    let supports = [0b0011, 0b0101, 0b0110, 0b0111, 0b0010];
    for (i, &a) in supports.iter().enumerate() {
        for (j, &b) in supports.iter().enumerate() {
            for m in 1..=3 {
                // All blocks are padded single indices (after grouping).
                verify(3, &[(&[(a, 2)], m), (&[(b, 3), (b, 2)], 1)], true);
                // Mixed supports can have a strict linearization.
                let c = supports[(i + 2 * j) % supports.len()];
                verify(3, &[(&[(a, 2), (b, 2)], m), (&[(c, 3)], 1)], false);
            }
        }
    }
}
