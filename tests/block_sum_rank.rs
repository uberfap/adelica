use tensor_geometry::{BlockSumRank, CutRank, Point, TensorProduct, block_sum_rank};

fn rank(factors: impl IntoIterator<Item = u32>) -> CutRank {
    let point = Point::new(0.0, 0.0).unwrap();
    let mut product = TensorProduct::new([point, point]);
    for factor in factors {
        product.add_index(&[0, 1], factor).unwrap();
    }
    product.cut_rank(&[false, true]).unwrap()
}

#[test]
fn empty_and_trivial_blocks_have_distinct_ranks() {
    let empty = block_sum_rank([]);
    assert_eq!(empty, BlockSumRank::default());
    assert_eq!(empty.checked_value(), Some(0));
    assert!(empty.limbs_le().is_empty());
    let trivial = TensorProduct::new([]).cut_rank(&[]).unwrap();
    assert_eq!(trivial.checked_value(), Some(1));
    assert_eq!(
        block_sum_rank([&trivial, &rank([1])]).checked_value(),
        Some(2)
    );
}

#[test]
fn block_diagonal_rank_adds_products_not_factors() {
    let a = rank([2, 3]);
    let b = rank([4]);
    // A block with six matching labels and one with four form I_6 ⊕ I_4.
    let result = block_sum_rank([&a, &b]);
    assert_eq!(result.checked_value(), Some(10));
    assert_eq!(result.limbs_le(), &[10]);
    assert_eq!(result, block_sum_rank([&b, &a]));
    assert_eq!(result, block_sum_rank([&rank([10])]));
}

#[test]
fn carry_across_u128_boundary_is_exact() {
    let below_half = (0..127)
        .map(|exp| rank(std::iter::repeat_n(2, exp)))
        .collect::<Vec<_>>();
    let high_bit = rank([2; 127]);
    let one = rank([]);
    let max = block_sum_rank(below_half.iter().chain([&high_bit]));
    assert_eq!(max.checked_value(), Some(u128::MAX));
    let successor = block_sum_rank(below_half.iter().chain([&high_bit, &one]));
    assert_eq!(successor.checked_value(), None);
    assert_eq!(successor.limbs_le(), &[0, 0, 0, 0, 1]);
    assert!(successor > max);
    assert_eq!(successor, block_sum_rank([&rank([2; 128])]));
}

#[test]
fn wide_products_and_close_comparisons_are_exact() {
    // The digits in base B=2^32 follow by expanding (B-1)^5 and borrowing.
    let wide = rank([u32::MAX; 5]);
    assert_eq!(wide.checked_value(), None);
    let a = block_sum_rank([&wide]);
    assert_eq!(a.limbs_le(), &[u32::MAX, 4, u32::MAX - 9, 9, u32::MAX - 4]);
    let b = block_sum_rank([&wide, &rank([])]);
    assert_eq!(b.limbs_le(), &[0, 5, u32::MAX - 9, 9, u32::MAX - 4]);
    assert!(a < b);
    assert!(b < block_sum_rank([&rank([2; 160])]));
    assert_eq!(b.checked_value(), None);
    assert_eq!(
        block_sum_rank([&wide, &rank([]), &wide]),
        block_sum_rank([&wide, &wide, &rank([])])
    );
}
