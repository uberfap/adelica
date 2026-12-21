use std::num::NonZeroU128;
use tensor_geometry::{BlockSumRank, CutRank, Point, TensorProduct, block_sum_rank};

fn count(value: u128) -> NonZeroU128 {
    NonZeroU128::new(value).unwrap()
}

fn rank(factors: impl IntoIterator<Item = u32>) -> CutRank {
    let p = Point::new(0.0, 0.0).unwrap();
    let mut t = TensorProduct::new([p, p]);
    for factor in factors {
        t.add_index(&[0, 1], factor).unwrap();
    }
    t.cut_rank(&[false, true]).unwrap()
}

#[test]
fn empty_and_unit_weights_agree_with_unweighted_ranks() {
    let empty = BlockSumRank::from_weighted_ranks([]);
    assert_eq!(empty, BlockSumRank::default());
    assert_eq!(empty.checked_value(), Some(0));
    assert_eq!(empty.log2(), None);
    let one = rank([]);
    assert_eq!(
        BlockSumRank::from_weighted_ranks([(&one, count(1))]).log2(),
        Some(0.0)
    );
    let a = rank([2, 4]);
    let b = rank([3, 5]);
    assert_eq!(
        BlockSumRank::from_weighted_ranks([(&a, count(1)), (&b, count(1))]),
        block_sum_rank([&a, &b]),
    );
    let weighted = BlockSumRank::from_weighted_ranks([(&a, count(3)), (&b, count(2))]);
    assert_eq!(weighted, block_sum_rank([&a, &a, &a, &b, &b]));
    assert_eq!(weighted.checked_value(), Some(54));
    assert_eq!(weighted.log2(), Some(54.0f64.log2()));
}

#[test]
fn maximum_weights_carry_across_the_conversion_limit() {
    let one = rank([]);
    let max = BlockSumRank::from_weighted_ranks([(&one, count(u128::MAX))]);
    let above = BlockSumRank::from_weighted_ranks([(&one, count(u128::MAX)), (&one, count(1))]);
    assert_eq!(max.checked_value(), Some(u128::MAX));
    assert_eq!(above.checked_value(), None);
    assert_eq!(above.limbs_le(), &[0, 0, 0, 0, 1]);
    assert_eq!(above.log2(), Some(128.0));
    assert!(above > max);
}

#[test]
fn two_site_weighted_ranks_match_closed_form() {
    // At two distinct sites every wire crosses the cut. For a common
    // distance L, the counted spectral evaluator has value L log2(rank).
    let a = rank([2; 130]);
    let b = rank([2; 129]);
    let weight = count(1 << 127);
    let combined = BlockSumRank::from_weighted_ranks([(&a, weight), (&b, weight)]);
    assert_eq!(combined.limbs_le(), &[0, 0, 0, 0, 0, 0, 0, 0, 3]);
    assert_eq!(combined.checked_value(), None);
    let expected = 256.0 + 3.0f64.log2();
    assert!((combined.log2().unwrap() - expected).abs() <= f64::EPSILON * expected);
}

#[test]
fn logarithm_stays_finite_when_the_rank_overflows_binary64() {
    let power = rank([2; 1120]);
    let weighted = BlockSumRank::from_weighted_ranks([(&power, count(1 << 127))]);
    assert_eq!(weighted.checked_value(), None);
    assert_eq!(weighted.log2(), Some(1247.0));
}

// Independent test oracle: bit-by-bit addition and shift-add multiplication.
// It uses no word multiplication or carry logic from the production code.
fn add_bits(total: &mut Vec<bool>, bits: &[bool], offset: usize) {
    if bits.is_empty() {
        return;
    }
    total.resize(total.len().max(offset + bits.len()), false);
    let mut carry = false;
    for (i, dst) in total.iter_mut().enumerate().skip(offset) {
        let rhs = bits.get(i - offset).copied().unwrap_or(false);
        let pair_xor = *dst ^ rhs;
        let next = (*dst && rhs) || (carry && pair_xor);
        *dst = pair_xor ^ carry;
        carry = next;
    }
    if carry {
        total.push(true);
    }
}

fn multiply_bits(bits: &[bool], scalar: u128) -> Vec<bool> {
    let mut product = Vec::new();
    for shift in 0..u128::BITS {
        if scalar & (1u128 << shift) != 0 {
            add_bits(&mut product, bits, shift as usize);
        }
    }
    product
}

fn next_state(state: &mut u64) -> u64 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
    *state
}

#[test]
fn weighted_limbs_and_order_match_independent_big_integer_reference() {
    const FACTORS: [u32; 8] = [1, 2, 3, 15, 65_535, 65_537, 1 << 31, u32::MAX];
    let mut state = 0xd043_7a40_7d49_f13c;
    let mut previous: Option<(BlockSumRank, Vec<bool>)> = None;
    for trial in 0..48u128 {
        let mut total = Vec::new();
        let terms: Vec<_> = (0..=trial % 8)
            .map(|term| {
                let size = (next_state(&mut state) >> 59) as usize;
                let factors: Vec<_> = (0..size)
                    .map(|_| FACTORS[(next_state(&mut state) >> 61) as usize])
                    .collect();
                let weight = if term == 0 && trial % 3 == 0 {
                    u128::MAX
                } else {
                    1 | (u128::from(next_state(&mut state)) << 64)
                        | u128::from(next_state(&mut state))
                };
                let product = factors.iter().fold(vec![true], |bits, &factor| {
                    multiply_bits(&bits, u128::from(factor))
                });
                add_bits(&mut total, &multiply_bits(&product, weight), 0);
                (rank(factors), count(weight))
            })
            .collect();
        let weighted = BlockSumRank::from_weighted_ranks(terms.iter().map(|(r, w)| (r, *w)));
        let limbs = total
            .chunks(32)
            .map(|chunk| {
                chunk
                    .iter()
                    .enumerate()
                    .fold(0u32, |acc, (i, bit)| acc | (u32::from(*bit) << i))
            })
            .collect::<Vec<_>>();
        assert_eq!(weighted.limbs_le(), limbs, "trial {trial}");
        if let Some((rank, bits)) = previous.take() {
            let expected = total
                .len()
                .cmp(&bits.len())
                .then_with(|| total.iter().rev().cmp(bits.iter().rev()));
            assert_eq!(weighted.cmp(&rank), expected, "trial {trial}");
        }
        previous = Some((weighted, total));
    }
}

#[test]
#[ignore = "timing experiment; use --release -- --ignored --nocapture"]
fn compare_explicit_expansion_and_counted_rank() {
    use std::{hint::black_box, time::Instant};

    const COPIES: usize = 8_192;
    const TRIALS: usize = 5;
    let r = rank([u32::MAX; 12]);
    let mut expanded = [0; TRIALS];
    let mut counted = [0; TRIALS];
    for trial in 0..TRIALS {
        let start = Instant::now();
        let a = block_sum_rank(std::iter::repeat_n(black_box(&r), COPIES));
        expanded[trial] = start.elapsed().as_nanos();
        let start = Instant::now();
        let b = BlockSumRank::from_weighted_ranks([(black_box(&r), count(COPIES as u128))]);
        counted[trial] = start.elapsed().as_nanos();
        assert_eq!(black_box(a), black_box(b));
    }
    expanded.sort_unstable();
    counted.sort_unstable();
    eprintln!(
        "{COPIES} blocks, {TRIALS} trials, median ns: expanded {}, counted {}",
        expanded[TRIALS / 2],
        counted[TRIALS / 2]
    );
}
