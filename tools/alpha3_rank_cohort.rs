//! Bounded independent synthetic cohorts for adelica expression tree bounds.
//! Copy to a clean candidate consumer's src/main.rs. Run in release mode.
//! This is an empirical comparison on explicit shared-index examples,
//! NOT a replication of another sample or a general optimization workflow.

use tensor_geometry::{
    Point,
    expression::{
        Arena, BlockTerm, MinRankBoundsLimits, NodeId, Op, expression_minimum_rank_bounds,
    },
};
use std::num::{NonZeroU32, NonZeroU128};
use std::time::Instant;

type Wire = (usize, u32); // nonempty local support mask, positive cardinality
type Block = (usize, Vec<Wire>); // positive copy count, product of independent wires
const COUNT: usize = 500;

fn draw(seed: &mut u64, modulus: usize) -> usize {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*seed >> 32) as usize) % modulus
}

fn supports(seed: &mut u64, n: usize) -> usize {
    let a = draw(seed, n);
    let b = (a + 1 + draw(seed, n - 1)) % n;
    let c = if draw(seed, 4) == 1 {
        1 << draw(seed, n)
    } else {
        0
    };
    (1 << a) | (1 << b) | c
}

fn sample(kind: usize, seed: &mut u64) -> (usize, Vec<Block>) {
    match kind {
        0 | 1 => {
            let n = 3 + draw(seed, 4);
            let block_count = 2 + draw(seed, 3);
            let terms = (0..block_count)
                .map(|_| {
                    let wires = if kind == 0 {
                        1 + draw(seed, 2)
                    } else {
                        n + draw(seed, 4)
                    };
                    let copies = 1 + draw(seed, 3);
                    (
                        copies,
                        (0..wires)
                            .map(|_| (supports(seed, n), 2 + draw(seed, 7) as u32))
                            .collect(),
                    )
                })
                .collect();
            (n, terms)
        }
        2 => {
            let d = 2 + draw(seed, 30) as u32;
            let m = 1 + draw(seed, 11);
            (
                3,
                vec![
                    (m, vec![(0b011, d), (0b101, d)]),
                    (m, vec![(0b011, d), (0b110, d)]),
                    (m, vec![(0b101, d), (0b110, d)]),
                ],
            )
        }
        _ => {
            let mut permutation = [0, 1, 2, 3];
            for i in 1..4 {
                permutation.swap(i, draw(seed, i + 1));
            }
            let remap = |mask: usize| {
                (0..4)
                    .filter(|i| (mask & (1 << i)) != 0)
                    .fold(0, |bits, i| bits | (1 << permutation[i]))
            };
            let m = 1 + draw(seed, 11);
            (
                4,
                vec![
                    (
                        m,
                        vec![(remap(0b0101), 2), (remap(0b1001), 3), (remap(0b1010), 3)],
                    ),
                    (m, vec![(remap(0b0110), 3), (remap(0b1100), 2)]),
                ],
            )
        }
    }
}

fn tensor(n: usize, blocks: &[Block]) -> (Arena, NodeId) {
    let mut a = Arena::new(
        (0..n)
            .map(|i| Point::new(i as f64, ((i * i) % 7) as f64).unwrap())
            .collect(),
    )
    .unwrap();
    let ids: Vec<_> = (0..n).map(|i| a.site(i).unwrap()).collect();
    let full = a.placement(&ids).unwrap();
    let terms = blocks
        .iter()
        .map(|(m, ws)| {
            let children = ws
                .iter()
                .map(|&(s, d)| {
                    let sites: Vec<_> = (0..n)
                        .filter(|&i| s & (1 << i) != 0)
                        .map(|i| ids[i])
                        .collect();
                    let at = a.placement(&sites).unwrap();
                    a.push(
                        at,
                        Op::Diagonal {
                            cardinality: NonZeroU32::new(d).unwrap(),
                        },
                    )
                    .unwrap()
                })
                .collect();
            let child = a.push(full, Op::Product { children }).unwrap();
            BlockTerm {
                child,
                copies: NonZeroU128::new(*m as u128).unwrap(),
            }
        })
        .collect();
    let root = a.push(full, Op::BlockSum { terms }).unwrap();
    (a, root)
}

// Independent exhaustive evaluator limited to 6 sites and tiny factors.
// The crossing-rank recurrence for this simple class was checked separately
// by explicit coefficient-level elimination in the independent test suite.
fn rank(blocks: &[Block], cut: usize) -> u128 {
    blocks
        .iter()
        .map(|(m, ws)| {
            *m as u128
                * ws.iter()
                    .filter(|&&(s, _)| s & cut != 0 && s & !cut != 0)
                    .map(|&(_, d)| u128::from(d))
                    .product::<u128>()
        })
        .sum()
}

fn main() {
    println!(
        "distribution,n,lower_exact,upper_exact,closed,max_lower_abs,max_upper_abs,max_lower_rel,max_upper_rel,query_median_ns,query_p95_ns"
    );
    let mut seed = 0x5d1a_4126_5be8_9c03;
    for (kind, name) in [
        "sparse",
        "overlap",
        "symmetric-stars",
        "permuted-counterexample",
    ]
    .into_iter()
    .enumerate()
    {
        let mut time = Vec::new();
        let mut correct = [0; 3];
        let mut abs = [0_u128; 2];
        let mut rel = [0_f64; 2];
        for _ in 0..COUNT {
            let (n, blocks) = sample(kind, &mut seed);
            let truth = (1..1 << (n - 1))
                .map(|k| rank(&blocks, k << 1))
                .min()
                .unwrap();
            let (a, root) = tensor(n, &blocks);
            let plan = a.plan(&[root]).unwrap();
            let start = Instant::now();
            let bounds = expression_minimum_rank_bounds(&plan, MinRankBoundsLimits::default())
                .unwrap()
                .unwrap();
            time.push(start.elapsed().as_nanos());
            let lower = bounds.lower_bound().checked_value().unwrap();
            let upper = bounds.upper_witness().rank.checked_value().unwrap();
            let mask = bounds
                .upper_witness()
                .side
                .iter()
                .enumerate()
                .fold(0, |mask, (i, &yes)| mask | (usize::from(yes) << i));
            assert_eq!(rank(&blocks, mask), upper);
            assert!(mask != 0 && mask & 1 == 0);
            assert!(lower <= truth && truth <= upper);
            correct[0] += usize::from(lower == truth);
            correct[1] += usize::from(upper == truth);
            correct[2] += usize::from(lower == upper);
            for (i, gap) in [truth - lower, upper - truth].into_iter().enumerate() {
                abs[i] = abs[i].max(gap);
                rel[i] = rel[i].max(gap as f64 / truth as f64);
            }
        }
        time.sort_unstable();
        println!(
            "{name},{COUNT},{},{},{},{},{},{:.6},{:.6},{},{}",
            correct[0],
            correct[1],
            correct[2],
            abs[0],
            abs[1],
            rel[0],
            rel[1],
            time[COUNT / 2],
            time[COUNT * 95 / 100]
        );
    }
}
