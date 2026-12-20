use adelica::Point;
use adelica_placement_circuits_experiment::{
    ExpressionInvariants, InvariantError, InvariantLimits,
    arena::{Arena, BlockTerm, NodeId, Op},
    expression_cut_rank, expression_invariants,
};
use std::num::{NonZeroU32, NonZeroU128, NonZeroUsize};

#[derive(Clone)]
struct Dense {
    dims: Vec<usize>,
    entries: Vec<i128>,
}

fn coordinate(mut k: usize, dims: impl IntoIterator<Item = usize>) -> Vec<usize> {
    dims.into_iter()
        .map(|dim| {
            let at = k % dim;
            k /= dim;
            at
        })
        .collect()
}

fn offset(index: impl IntoIterator<Item = usize>, dims: impl IntoIterator<Item = usize>) -> usize {
    let (result, _) = index
        .into_iter()
        .zip(dims)
        .fold((0, 1), |(offset, stride), (i, dim)| {
            (offset + i * stride, stride * dim)
        });
    result
}

impl Dense {
    fn build(dims: Vec<usize>, entry: impl Fn(&[usize]) -> i128) -> Self {
        let entries = (0..dims.iter().product())
            .map(|i| entry(&coordinate(i, dims.iter().copied())))
            .collect();
        Self { dims, entries }
    }

    fn at(&self, indices: &[usize]) -> i128 {
        self.entries[offset(indices.iter().copied(), self.dims.iter().copied())]
    }

    fn diagonal(sites: usize, cardinality: usize) -> Self {
        Self::build(vec![cardinality; sites], |index| {
            i128::from(index.windows(2).all(|pair| pair[0] == pair[1]))
        })
    }

    fn pad(&self, sites: usize, slots: &[usize]) -> Self {
        let mut dims = vec![1; sites];
        for (&slot, &dim) in slots.iter().zip(&self.dims) {
            dims[slot] = dim;
        }
        Self::build(dims, |index| {
            self.at(&slots.iter().map(|&slot| index[slot]).collect::<Vec<_>>())
        })
    }

    fn product(&self, other: &Self) -> Self {
        let dims = self
            .dims
            .iter()
            .zip(&other.dims)
            .map(|(a, b)| a * b)
            .collect();
        Self::build(dims, |index| {
            let left: Vec<_> = index.iter().zip(&other.dims).map(|(i, d)| i / d).collect();
            let right: Vec<_> = index.iter().zip(&other.dims).map(|(i, d)| i % d).collect();
            self.at(&left) * other.at(&right)
        })
    }

    fn sum(blocks: &[Self]) -> Self {
        let sites = blocks[0].dims.len();
        let dims = (0..sites)
            .map(|site| blocks.iter().map(|b| b.dims[site]).sum())
            .collect();
        Self::build(dims, |index| {
            let locate = |site, mut local| {
                for (id, block) in blocks.iter().enumerate() {
                    let dim = block.dims[site];
                    if local < dim {
                        return (id, local);
                    }
                    local -= dim;
                }
                panic!("bounded coordinate")
            };
            let parts: Vec<_> = index
                .iter()
                .enumerate()
                .map(|(site, &local)| locate(site, local))
                .collect();
            let block = parts[0].0;
            if parts.iter().all(|&(other, _)| other == block) {
                blocks[block].at(&parts.iter().map(|part| part.1).collect::<Vec<_>>())
            } else {
                0
            }
        })
    }

    fn cut_rank(&self, side: &[bool]) -> usize {
        let dims = |flag| {
            self.dims
                .iter()
                .zip(side)
                .filter(move |&(_, &s)| s == flag)
                .map(|(&d, _)| d)
        };
        let row_dims: Vec<_> = dims(false).collect();
        let col_dims: Vec<_> = dims(true).collect();
        let mut matrix = vec![vec![0; col_dims.iter().product()]; row_dims.iter().product()];
        for (i, &entry) in self.entries.iter().enumerate() {
            let coords = coordinate(i, self.dims.iter().copied());
            let coords = |flag| {
                coords
                    .iter()
                    .zip(side)
                    .filter(move |&(_, &s)| s == flag)
                    .map(|(&x, _)| x)
            };
            let row = offset(coords(false), row_dims.iter().copied());
            let col = offset(coords(true), col_dims.iter().copied());
            matrix[row][col] = entry;
        }

        // Exact fraction-free elimination over Z, yielding rank over Q
        // (hence over R). These small fixtures keep every minor within i128.
        let mut rank = 0;
        let mut previous = 1;
        for col in 0..matrix[0].len() {
            let Some(p) = (rank..matrix.len()).find(|&r| matrix[r][col] != 0) else {
                continue;
            };
            matrix.swap(rank, p);
            let pivot = matrix[rank][col];
            for row in rank + 1..matrix.len() {
                for j in col + 1..matrix[row].len() {
                    let numerator = pivot * matrix[row][j] - matrix[row][col] * matrix[rank][j];
                    assert_eq!(numerator % previous, 0);
                    matrix[row][j] = numerator / previous;
                }
                matrix[row][col] = 0;
            }
            rank += 1;
            previous = pivot;
        }
        rank
    }
}

fn arena(points: usize) -> Arena {
    Arena::new(
        (0..points)
            .map(|i| Point::new(i as f64, 0.).unwrap())
            .collect(),
    )
    .unwrap()
}

fn diagonal(d: u32) -> Op {
    Op::Diagonal {
        cardinality: NonZeroU32::new(d).unwrap(),
    }
}

fn count(value: u128) -> NonZeroU128 {
    NonZeroU128::new(value).unwrap()
}

fn verify(arena: &Arena, root: NodeId, dense: &Dense) -> ExpressionInvariants {
    let limits = InvariantLimits::default();
    let result = expression_invariants(arena, root, limits).unwrap();
    let support = dense.entries.iter().filter(|&&entry| entry != 0).count() as u128;
    let norm_square: i128 = dense.entries.iter().map(|entry| entry * entry).sum();
    assert_eq!(
        result
            .local_dimensions
            .iter()
            .map(|value| value.checked_value().unwrap())
            .collect::<Vec<_>>(),
        dense
            .dims
            .iter()
            .map(|&dim| dim as u128)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        result.ambient_entry_count.checked_value(),
        Some(dense.entries.len() as u128)
    );
    assert_eq!(result.nonzero_entry_count.checked_value(), Some(support));
    assert_eq!(
        result.squared_frobenius_norm().checked_value(),
        Some(norm_square as u128)
    );
    assert!(
        (result.log2_frobenius_norm().unwrap() - (norm_square as f64).log2() / 2.).abs() < 1e-14
    );

    for mask in 0..(1 << dense.dims.len()) {
        let side: Vec<_> = (0..dense.dims.len())
            .map(|i| mask & (1 << i) != 0)
            .collect();
        assert_eq!(
            expression_cut_rank(arena, root, &side, limits)
                .unwrap()
                .checked_value(),
            Some(dense.cut_rank(&side) as u128),
            "mask {mask} and dims {:?}",
            dense.dims
        );
    }
    result
}

#[test]
fn overlapping_products_and_padding_match_dense_every_cut() {
    let mut arena = arena(3);
    let [a, b, c] = [0, 1, 2].map(|i| arena.site(i).unwrap());
    // Raw input order is immaterial: result flags follow canonical site IDs.
    let whole = arena.placement(&[c, a, b]).unwrap();
    let ab = arena.placement(&[a, b]).unwrap();
    let bc = arena.placement(&[b, c]).unwrap();
    let x = arena.push(ab, diagonal(2)).unwrap();
    let y = arena.push(bc, diagonal(3)).unwrap();
    let padded = arena.push(whole, Op::Lift { child: x }).unwrap();
    let product = arena
        .push(
            whole,
            Op::Product {
                children: vec![x, y],
            },
        )
        .unwrap();

    let dx = Dense::diagonal(2, 2).pad(3, &[0, 1]);
    let dy = Dense::diagonal(2, 3).pad(3, &[1, 2]);
    verify(&arena, padded, &dx);
    verify(&arena, product, &dx.product(&dy));
}

#[test]
fn counted_block_sums_add_rank_only_if_both_child_sides_read_a_label() {
    let mut arena = arena(3);
    let [a, b, c] = [0, 1, 2].map(|i| arena.site(i).unwrap());
    let ab = arena.placement(&[a, b]).unwrap();
    let whole = arena.placement(&[a, b, c]).unwrap();
    let x = arena.push(ab, diagonal(2)).unwrap();
    let unit = arena.push(ab, Op::Product { children: vec![] }).unwrap();
    let block = arena
        .push(
            ab,
            Op::BlockSum {
                terms: vec![
                    BlockTerm {
                        child: x,
                        copies: count(2),
                    },
                    BlockTerm {
                        child: unit,
                        copies: count(1),
                    },
                ],
            },
        )
        .unwrap();
    let lifted = arena.push(whole, Op::Lift { child: block }).unwrap();
    let root = arena
        .push(
            whole,
            Op::Product {
                children: vec![lifted],
            },
        )
        .unwrap();
    let dense = Dense::sum(&[
        Dense::diagonal(2, 2),
        Dense::diagonal(2, 2),
        Dense::diagonal(2, 1),
    ]);
    verify(&arena, block, &dense);
    verify(&arena, root, &dense.pad(3, &[0, 1]));
    assert_eq!(
        expression_cut_rank(
            &arena,
            root,
            &[false, false, true],
            InvariantLimits::default()
        )
        .unwrap()
        .checked_value(),
        Some(1)
    );
}

#[test]
fn powers_and_single_site_blocks_match_dense_including_trivial_cuts() {
    let mut arena = arena(2);
    let [a, b] = [0, 1].map(|i| arena.site(i).unwrap());
    let ab = arena.placement(&[a, b]).unwrap();
    let single = arena.placement(&[b]).unwrap();
    let x = arena.push(ab, diagonal(2)).unwrap();
    let square = arena
        .push(
            ab,
            Op::Power {
                child: x,
                copies: count(2),
            },
        )
        .unwrap();
    let dx = Dense::diagonal(2, 2);
    verify(&arena, square, &dx.product(&dx));

    let unit = arena.push(single, Op::Unit).unwrap();
    let block = arena
        .push(
            single,
            Op::BlockSum {
                terms: vec![BlockTerm {
                    child: unit,
                    copies: count(3),
                }],
            },
        )
        .unwrap();
    verify(&arena, block, &Dense::diagonal(1, 3));
}

#[test]
fn carries_work_caps_and_large_trivial_cuts_are_explicit() {
    let mut arena = arena(2);
    let sites = [0, 1].map(|i| arena.site(i).unwrap());
    let placement = arena.placement(&sites).unwrap();
    let unit = arena.push(placement, Op::Unit).unwrap();
    let x = arena.push(placement, diagonal(2)).unwrap();
    let huge = arena
        .push(
            placement,
            Op::Power {
                child: x,
                copies: count(u128::MAX),
            },
        )
        .unwrap();
    let block = arena
        .push(
            placement,
            Op::BlockSum {
                terms: vec![
                    BlockTerm {
                        child: unit,
                        copies: count(u128::MAX),
                    },
                    BlockTerm {
                        child: unit,
                        copies: count(1),
                    },
                ],
            },
        )
        .unwrap();
    let limits = InvariantLimits::default();
    let stats = expression_invariants(&arena, block, limits).unwrap();
    assert_eq!(
        stats.ambient_entry_count.limbs_le(),
        &[0, 0, 0, 0, 0, 0, 0, 0, 1]
    );
    let rank = expression_cut_rank(&arena, block, &[true, false], limits).unwrap();
    assert_eq!(rank.limbs_le(), &[0, 0, 0, 0, 1]);
    assert_eq!(rank.checked_value(), None);
    assert_eq!(rank.log2(), Some(128.));

    let narrow = InvariantLimits {
        max_limbs: NonZeroUsize::MIN,
        max_work: 100,
    };
    assert!(matches!(
        expression_invariants(&arena, huge, narrow),
        Err(InvariantError::LimbLimit)
    ));
    assert!(matches!(
        expression_cut_rank(&arena, huge, &[false, true], narrow),
        Err(InvariantError::LimbLimit)
    ));
    assert_eq!(
        expression_cut_rank(&arena, huge, &[true, true], narrow)
            .unwrap()
            .checked_value(),
        Some(1)
    );
    assert!(matches!(
        expression_cut_rank(&arena, huge, &[true], narrow),
        Err(InvariantError::CutLength {
            expected: 2,
            actual: 1
        })
    ));
    assert!(matches!(
        expression_invariants(
            &arena,
            unit,
            InvariantLimits {
                max_work: 0,
                ..limits
            }
        ),
        Err(InvariantError::WorkLimit)
    ));
}

#[test]
fn shared_nodes_are_reused_without_losing_product_multiplicity() {
    let mut arena = arena(2);
    let sites = [0, 1].map(|i| arena.site(i).unwrap());
    let placement = arena.placement(&sites).unwrap();
    let x = arena.push(placement, diagonal(2)).unwrap();
    // This earlier node is not reachable and would exceed a narrow cap.
    arena
        .push(
            placement,
            Op::Power {
                child: x,
                copies: count(u128::MAX),
            },
        )
        .unwrap();
    let square = arena
        .push(
            placement,
            Op::Product {
                children: vec![x, x],
            },
        )
        .unwrap();
    let dense = Dense::diagonal(2, 2);
    verify(&arena, square, &dense.product(&dense));
}

#[test]
fn limb_multiplication_matches_closed_form_square_past_u128() {
    let mut arena = arena(2);
    let sites = [0, 1].map(|i| arena.site(i).unwrap());
    let placement = arena.placement(&sites).unwrap();
    let unit = arena.push(placement, Op::Unit).unwrap();
    let repeated = arena
        .push(
            placement,
            Op::BlockSum {
                terms: vec![BlockTerm {
                    child: unit,
                    copies: count(u128::MAX),
                }],
            },
        )
        .unwrap();
    let bounds = InvariantLimits::default();
    let stats = expression_invariants(&arena, repeated, bounds).unwrap();
    // (2^128 - 1)^2 = (2^128 - 2) * 2^128 + 1.
    assert_eq!(
        stats.ambient_entry_count.limbs_le(),
        &[1, 0, 0, 0, u32::MAX - 1, u32::MAX, u32::MAX, u32::MAX],
    );
    assert_eq!(stats.nonzero_entry_count.checked_value(), Some(u128::MAX));
}
