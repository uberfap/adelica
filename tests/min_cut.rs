use tensor_geometry::{
    MinCutError, MinCutLimits, Point, TensorProduct,
    expression::{Arena, BlockTerm, InvariantLimits, Op, expression_cut_rank},
};
use std::num::{NonZeroU32, NonZeroU128, NonZeroUsize};

fn product(n: usize) -> TensorProduct {
    // All coordinates coincide; site identity, not geometry, matters.
    TensorProduct::new(vec![Point::new(0.0, 0.0).unwrap(); n])
}

fn limits(limbs: usize, work: usize) -> MinCutLimits {
    MinCutLimits {
        max_limbs: NonZeroUsize::new(limbs).unwrap(),
        max_work: work,
    }
}

#[test]
fn no_cuts_or_only_constant_factors() {
    for n in 0..2 {
        assert!(product(n).minimum_cut(limits(1, 0)).unwrap().is_none());
    }
    let mut tensor = product(6);
    for _ in 0..16 {
        tensor.add_index(&[0, 1, 2, 3, 4, 5], u32::MAX).unwrap();
    }
    tensor.add_index(&[1, 3], 1).unwrap();
    tensor.add_index(&[1], u32::MAX).unwrap();
    let cut = tensor.minimum_cut(limits(1, 1_000)).unwrap().unwrap();
    assert_eq!(cut.side, [false, true, false, false, false, false]);
    let mut expected = vec![u32::MAX; 16];
    expected.push(1);
    assert_eq!(cut.rank.factors(), expected);
    assert_eq!(cut.rank.checked_value(), None);
    assert_eq!(tensor.cut_extrema(30).unwrap_err().limit, 30);
}

#[test]
fn checks_exact_limb_and_work_limits() {
    let mut tensor = product(3);
    tensor.add_index(&[0, 1], u32::MAX).unwrap();
    tensor.add_index(&[1, 2], u32::MAX).unwrap();
    // Two limbs are needed to compare a phase score d², even though
    // both optimal ranks themselves fit in one limb.
    assert_eq!(
        tensor.minimum_cut(limits(1, 10_000)).unwrap_err(),
        MinCutError::LimbLimit
    );
    assert_eq!(
        tensor.minimum_cut(limits(2, 0)).unwrap_err(),
        MinCutError::WorkLimit
    );
    assert_eq!(
        tensor.minimum_cut(limits(2, 3)).unwrap_err(),
        MinCutError::WorkLimit
    );
    let cut = tensor.minimum_cut(limits(2, 10_000)).unwrap().unwrap();
    assert_eq!(cut.side, [false, false, true]);
    assert_eq!(cut.rank.checked_value(), Some(u128::from(u32::MAX)));
}

#[test]
fn huge_products_with_equal_logs_do_not_tie_and_equal_products_do() {
    let a = 1u32 << 31;
    let mut tensor = product(3);
    for _ in 0..8 {
        tensor.add_index(&[0, 1], u32::MAX).unwrap();
        tensor.add_index(&[1, 2], u32::MAX).unwrap();
    }
    tensor.add_index(&[0, 1], a - 1).unwrap();
    tensor.add_index(&[0, 1], a + 1).unwrap();
    tensor.add_index(&[1, 2], a).unwrap();
    tensor.add_index(&[1, 2], a).unwrap();
    // (a-1)(a+1) = a²-1; the later cut wins after the same scale factor.
    let later = [false, true, true];
    let earlier_rank = tensor.cut_rank(&[false, false, true]).unwrap();
    let later_rank = tensor.cut_rank(&later).unwrap();
    assert_eq!(earlier_rank.checked_value(), None);
    assert_eq!(later_rank.checked_value(), None);
    assert_eq!(earlier_rank.log2(), later_rank.log2());
    assert_eq!(
        tensor
            .minimum_cut(limits(32, 10_000))
            .unwrap()
            .unwrap()
            .side,
        later
    );

    let mut tensor = product(3);
    for _ in 0..8 {
        tensor.add_index(&[0, 1], u32::MAX).unwrap();
        tensor.add_index(&[1, 2], u32::MAX).unwrap();
    }
    for (support, d) in [([0, 1], 3), ([0, 1], 4), ([1, 2], 2), ([1, 2], 6)] {
        tensor.add_index(&support, d).unwrap();
    }
    let min = tensor.minimum_cut(limits(32, 10_000)).unwrap().unwrap();
    let exhaustive = tensor.cut_extrema(3).unwrap().unwrap().minimum;
    assert_eq!(min.side, [false, false, true]);
    assert_eq!(min.side, exhaustive.side);
    assert_eq!(min.rank.factors(), exhaustive.rank.factors());
    assert_eq!(min.rank.checked_value(), None);
}

#[test]
fn a_mask_larger_than_a_word_can_be_the_first_optimum() {
    let last = (usize::BITS + 1) as usize;
    let mut tensor = product(last + 1);
    // All sites except the last are in the same connected component.
    // The isolated final site, not an earlier wire cut, is the unique rank-one cut.
    for i in 1..last {
        tensor.add_index(&[0, i], 3).unwrap();
    }
    let cut = tensor
        .minimum_cut(MinCutLimits::default())
        .unwrap()
        .unwrap();
    assert_eq!(tensor.cut_count(), None);
    assert!(!cut.side[..last].iter().any(|&flag| flag));
    assert!(cut.side[last]);
    assert_eq!(cut.rank.checked_value(), Some(1));
}

fn next(state: &mut u64) -> usize {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 32) as usize
}

#[test]
fn exhaustive_independent_products_and_original_mask_order() {
    let mut state = 0xc3b7_e79a_73b1_483d;
    for sample in 0..1_200 {
        let n = 2 + next(&mut state) % 8;
        let mut tensor = product(n);
        let mut edges = Vec::new();
        for _ in 0..(next(&mut state) % 21) {
            let support_mask = 1 + next(&mut state) % ((1 << n) - 1);
            let d = [1, 2, 2, 3, 4, 5, 6, 9, 15][next(&mut state) % 9];
            let support: Vec<_> = (0..n).filter(|&i| support_mask & (1 << i) != 0).collect();
            tensor.add_index(&support, d).unwrap();
            edges.push((support_mask, d));
        }
        let count = (1 << (n - 1)) - 1;
        let (rank, mask) = (1..=count)
            .map(|mask| {
                let rank = edges.iter().fold(1_u128, |rank, &(support_mask, d)| {
                    let picked = (mask << 1) & support_mask;
                    if picked == 0 || picked == support_mask {
                        rank
                    } else {
                        rank * u128::from(d)
                    }
                });
                (rank, mask)
            })
            .min()
            .unwrap();
        let side: Vec<_> = (0..n).map(|site| (mask << 1) & (1 << site) != 0).collect();
        let cut = tensor
            .minimum_cut(MinCutLimits::default())
            .unwrap()
            .unwrap();
        let legacy = tensor.cut_extrema(count).unwrap().unwrap().minimum;
        assert_eq!(cut.side, side, "sample {sample}");
        assert_eq!(cut.side, legacy.side, "sample {sample}");
        assert_eq!(cut.rank.checked_value(), Some(rank), "sample {sample}");
        assert_eq!(cut.rank.factors(), legacy.rank.factors(), "sample {sample}");
    }
}

// Ordinary integer elimination, on these tiny dense matrices only.
// Multiply rows to eliminate without division or floating-point tolerances.
fn dense_rank(dimensions: [usize; 4], entries: &[[usize; 4]], flags: [bool; 4]) -> u128 {
    let (mut rows, mut columns) = (1, 1);
    for (dim, flag) in dimensions.into_iter().zip(flags) {
        if flag {
            rows *= dim;
        } else {
            columns *= dim;
        }
    }
    let mut cells = vec![vec![0_i128; columns]; rows];
    for indices in entries {
        let (mut row, mut col) = (0, 0);
        for ((&idx, dim), flag) in indices.iter().zip(dimensions).zip(flags) {
            if flag {
                row = dim * row + idx;
            } else {
                col = dim * col + idx;
            }
        }
        cells[row][col] = 1;
    }
    let mut rank = 0;
    for c in 0..columns {
        let Some(p) = (rank..rows).find(|&r| cells[r][c] != 0) else {
            continue;
        };
        cells.swap(rank, p);
        let (above, below) = cells.split_at_mut(rank + 1);
        let pivot = &above[rank];
        for row in below.iter_mut().filter(|row| row[c] != 0) {
            let scale = row[c];
            for j in c..columns {
                row[j] = row[j] * pivot[c] - pivot[j] * scale;
            }
        }
        rank += 1;
    }
    rank as u128
}

#[test]
fn padded_block_sum_does_not_have_submodular_log_ranks() {
    let mut arena = Arena::new(
        [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
            .into_iter()
            .map(|(x, y)| Point::new(x, y).unwrap())
            .collect(),
    )
    .unwrap();
    let [a, b, c, d] = [0, 1, 2, 3].map(|i| arena.site(i).unwrap());
    let full = arena.placement(&[a, b, c, d]).unwrap();
    let mut terms = Vec::new();
    for sites in [[a, b], [c, d]] {
        let pair = arena.placement(&sites).unwrap();
        let wire = arena
            .push(
                pair,
                Op::Diagonal {
                    cardinality: NonZeroU32::new(2).unwrap(),
                },
            )
            .unwrap();
        let lifted = arena.push(full, Op::Lift { child: wire }).unwrap();
        terms.push(BlockTerm {
            child: lifted,
            copies: NonZeroU128::new(1).unwrap(),
        });
    }
    let sum = arena.push(full, Op::BlockSum { terms }).unwrap();
    let cuts = [
        [true, false, true, false],  // AC
        [true, true, false, false],  // AB
        [true, false, false, false], // A = AC ∩ AB
        [true, true, true, false],   // ABC = AC ∪ AB
    ];
    // Two basis vectors per branch, on disjoint local labels.
    let entries = [[0, 0, 0, 0], [1, 1, 0, 0], [2, 2, 1, 1], [2, 2, 2, 2]];
    let dense = cuts.map(|flags| dense_rank([3; 4], &entries, flags));
    let exact = cuts.map(|side| {
        expression_cut_rank(&arena, sum, &side, InvariantLimits::default())
            .unwrap()
            .checked_value()
            .unwrap()
    });
    assert_eq!(dense, [4, 2, 3, 3]);
    assert_eq!(exact, dense);
    assert!(exact[0] * exact[1] < exact[2] * exact[3]);
}

#[test]
fn raw_rank_is_not_submodular_even_for_independent_binary_wires() {
    let mut tensor = product(4);
    let mut entries = Vec::new();
    for i in 0..8 {
        entries.push([i, (i >> 2) & 1, (i >> 1) & 1, i & 1]);
    }
    let mut arena = Arena::new(
        [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
            .into_iter()
            .map(|(x, y)| Point::new(x, y).unwrap())
            .collect(),
    )
    .unwrap();
    let [a, b, c, d] = [0, 1, 2, 3].map(|i| arena.site(i).unwrap());
    let full = arena.placement(&[a, b, c, d]).unwrap();
    let mut wires = Vec::new();
    for (j, other) in [b, c, d].into_iter().enumerate() {
        tensor.add_index(&[0, j + 1], 2).unwrap();
        let placement = arena.placement(&[a, other]).unwrap();
        wires.push(
            arena
                .push(
                    placement,
                    Op::Diagonal {
                        cardinality: NonZeroU32::new(2).unwrap(),
                    },
                )
                .unwrap(),
        );
    }
    let star = arena.push(full, Op::Product { children: wires }).unwrap();
    let unit = arena.push(full, Op::Unit).unwrap();
    let padded = arena
        .push(
            full,
            Op::BlockSum {
                terms: [star, unit]
                    .into_iter()
                    .map(|child| BlockTerm {
                        child,
                        copies: NonZeroU128::new(1).unwrap(),
                    })
                    .collect(),
            },
        )
        .unwrap();
    let cuts = [
        [true, true, false, false],  // AB
        [true, false, true, false],  // AC
        [true, false, false, false], // A = AB ∩ AC
        [true, true, true, false],   // ABC = AB ∪ AC
    ];
    let raw = cuts.map(|flags| tensor.cut_rank(&flags).unwrap().checked_value().unwrap());
    assert_eq!(raw, [4, 4, 8, 2]);
    assert_eq!(
        raw,
        cuts.map(|flags| dense_rank([8, 2, 2, 2], &entries, flags))
    );
    entries.push([8, 2, 2, 2]); // a separate basis label at every site
    let with_unit = cuts.map(|flags| {
        expression_cut_rank(&arena, padded, &flags, InvariantLimits::default())
            .unwrap()
            .checked_value()
            .unwrap()
    });
    assert_eq!(with_unit, [5, 5, 9, 3]);
    assert_eq!(
        with_unit,
        cuts.map(|flags| dense_rank([9, 3, 3, 3], &entries, flags))
    );
    for ranks in [raw, with_unit] {
        assert!(ranks[0] + ranks[1] < ranks[2] + ranks[3]);
    }
}
