//! Alpha.3 weighted-rank oracles. Enable this module after the weighted
//! API is present, or in an exact weighted-rank PR overlay.

use super::{diagonal_blocks, exact_rank, flatten, index, partition, point, tensor};
use std::num::NonZeroU128;
use tensor_geometry::{BlockSumRank, block_sum_rank};

fn nz(n: u128) -> NonZeroU128 {
    NonZeroU128::new(n).unwrap()
}

#[test]
fn weighted_rank_matches_physically_expanded_flattenings() {
    let positions = [point(0., 0.), point(1., 0.), point(0., 1.)];
    let families = [
        vec![index(0b011, 3, 2), index(0b100, 3, 2)],
        vec![index(0b111, 3, 3)],
        vec![index(0b110, 3, 2), index(0b011, 3, 2)],
        vec![],
    ];
    let models: Vec<_> = families.iter().map(|f| tensor(&positions, f)).collect();
    for mask in 1..7 {
        let partition = partition(3, mask);
        let matrices: Vec<_> = families.iter().map(|f| flatten(&partition, f)).collect();
        let ranks: Vec<_> = models
            .iter()
            .map(|t| t.cut_rank(&partition).unwrap())
            .collect();
        for weights in [[1, 1, 1, 1], [1, 3, 2, 1], [4, 1, 2, 3]] {
            let expanded: Vec<_> = weights
                .into_iter()
                .zip(&matrices)
                .flat_map(|(copies, matrix)| std::iter::repeat_n(matrix.clone(), copies))
                .collect();
            let explicit = exact_rank(diagonal_blocks(&expanded)) as u128;
            let weighted =
                BlockSumRank::from_weighted_ranks(ranks.iter().zip(weights.map(|w| nz(w as u128))));
            assert_eq!(weighted.checked_value(), Some(explicit));
            assert!(
                (weighted.log2().unwrap() - (explicit as f64).log2()).abs() < 1e-14,
                "mask {mask:03b} weights {weights:?}",
            );
        }
    }
}

#[test]
fn full_multiplicity_carry_is_one_high_bit() {
    let positions = [point(0., 0.), point(1., 0.)];
    let factors = vec![index(0b11, 2, 2); 257];
    let t = tensor(&positions, &factors);
    let r = t.cut_rank(&[false, true]).unwrap();
    // (2^128 - 1)2^257 + 2^257 = 2^385.
    let result = BlockSumRank::from_weighted_ranks([(&r, nz(u128::MAX)), (&r, nz(1))]);
    assert_eq!(result.limbs_le(), &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2]);
    assert_eq!(result.checked_value(), None);
    assert_eq!(result.log2(), Some(385.));
    assert_eq!(BlockSumRank::from_weighted_ranks([]).log2(), None);
}

#[test]
#[ignore = "explicit release-mode timing, run with --ignored --nocapture"]
fn weighted_rank_vs_expansion_timing() {
    use std::{hint::black_box, time::Instant};

    let positions = [point(0., 0.), point(1., 0.)];
    let factors = vec![index(0b11, 2, 3); 40];
    let t = tensor(&positions, &factors);
    let rank = t.cut_rank(&[false, true]).unwrap();
    let repeats = 50_000;
    let mut expanded = vec![];
    let mut weighted = vec![];
    for _ in 0..7 {
        let start = Instant::now();
        let a = black_box(block_sum_rank(std::iter::repeat_n(&rank, repeats)));
        expanded.push(start.elapsed());
        let start = Instant::now();
        let b = black_box(BlockSumRank::from_weighted_ranks([(
            &rank,
            nz(black_box(repeats as u128)),
        )]));
        weighted.push(start.elapsed());
        assert_eq!(a, b);
    }
    expanded.sort_unstable();
    weighted.sort_unstable();
    eprintln!(
        "40 factors × 50,000 copies: expanded median {:?}; weighted {:?}",
        expanded[3], weighted[3],
    );
}
