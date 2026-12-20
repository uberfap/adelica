//! Install as experiments/placement-circuits/tests/adversarial_expression.rs
//! in a checkout with the expression engine and exact invariant API.
//! The oracles construct every nonzero basis coefficient as a coordinate;
//! they never query a child rank or use the expression rank recurrence.

use adelica::Point;
use adelica_placement_circuits_experiment::{
    Arena, BlockTerm, CircuitError, InvariantError, InvariantLimits, Op, expression_cut_rank,
    expression_invariants,
};
use std::num::{NonZeroU32, NonZeroU128, NonZeroUsize};

#[derive(Clone)]
struct Explicit {
    dim: [usize; 3],
    support: Vec<[usize; 3]>,
}

impl Explicit {
    fn unit() -> Self {
        Self {
            dim: [1; 3],
            support: vec![[0; 3]],
        }
    }

    fn diagonal(sites: &[usize], d: usize) -> Self {
        let mut dim = [1; 3];
        for &i in sites {
            dim[i] = d;
        }
        let support = (0..d)
            .map(|label| std::array::from_fn(|i| if sites.contains(&i) { label } else { 0 }))
            .collect();
        Self { dim, support }
    }

    fn product(&self, rhs: &Self) -> Self {
        let dim = std::array::from_fn(|i| self.dim[i] * rhs.dim[i]);
        let support = self
            .support
            .iter()
            .flat_map(|x| {
                rhs.support
                    .iter()
                    .map(move |y| std::array::from_fn(|i| x[i] * rhs.dim[i] + y[i]))
            })
            .collect();
        Self { dim, support }
    }

    fn disjoint(copies: &[(&Self, usize)], sites: usize) -> Self {
        let mut dim = [0; 3];
        dim[sites..].fill(1);
        let mut support = Vec::new();
        for &(child, count) in copies {
            for _ in 0..count {
                support.extend(child.support.iter().map(|x| {
                    std::array::from_fn(|i| if i < sites { x[i] + dim[i] } else { x[i] })
                }));
                for (d, &increment) in dim[..sites].iter_mut().zip(&child.dim) {
                    *d += increment;
                }
            }
        }
        Self { dim, support }
    }

    fn matrix(&self, mask: usize) -> Vec<Vec<i128>> {
        let mut dims = [1; 2];
        let side = |i| usize::from(mask & (1_usize << i) != 0);
        for (i, &d) in self.dim.iter().enumerate() {
            dims[side(i)] *= d;
        }
        let mut matrix = vec![vec![0; dims[1]]; dims[0]];
        for entry in &self.support {
            let mut k = [0; 2];
            for i in 0..3 {
                k[side(i)] = k[side(i)] * self.dim[i] + entry[i];
            }
            matrix[k[0]][k[1]] += 1;
        }
        matrix
    }
}

fn gcd(mut a: i128, mut b: i128) -> i128 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn rank(mut a: Vec<Vec<i128>>) -> usize {
    let mut r = 0;
    for c in 0..a[0].len() {
        let Some(p) = (r..a.len()).find(|&j| a[j][c] != 0) else {
            continue;
        };
        a.swap(p, r);
        let pivot = a[r].clone();
        for row in a.iter_mut().skip(r + 1) {
            let v = row[c];
            if v == 0 {
                continue;
            }
            for (j, x) in row.iter_mut().enumerate().skip(c) {
                *x = *x * pivot[c] - pivot[j] * v;
            }
            let factor = row.iter().fold(0, |g, &x| gcd(g, x));
            if factor > 1 {
                for x in row {
                    *x /= factor;
                }
            }
        }
        r += 1;
    }
    r
}

fn nz(n: u128) -> NonZeroU128 {
    NonZeroU128::new(n).unwrap()
}

fn draw(seed: &mut u64, modulus: u32) -> usize {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (((*seed >> 32) as u32) % modulus) as usize
}

fn points(count: usize) -> Vec<Point> {
    [(0., 0.), (3., 4.), (7., 2.)][..count]
        .iter()
        .map(|&(x, y)| Point::new(x, y).unwrap())
        .collect()
}

#[test]
fn seeded_mixed_subplacements_counted_sums_and_powers() {
    let mut seed = 0x0049_ad3e_11ca;
    for case in 0..64 {
        let n = 2 + case % 2;
        let mut arena = Arena::new(points(n)).unwrap();
        let all: Vec<_> = (0..n).map(|i| arena.site(i).unwrap()).collect();
        // Registration order differs from canonical site order.
        let root_sites = arena
            .placement(&all.iter().copied().rev().collect::<Vec<_>>())
            .unwrap();
        let xsites = arena.placement(&all[..2]).unwrap();
        let ysites = arena.placement(&all[(n - 2)..n]).unwrap();
        let d = 2 + draw(&mut seed, 2);
        let e = 2 + draw(&mut seed, 2);
        let c = 1 + draw(&mut seed, 2);
        let u = arena.push(root_sites, Op::Unit).unwrap();
        let x = arena
            .push(
                xsites,
                Op::Diagonal {
                    cardinality: NonZeroU32::new(d as u32).unwrap(),
                },
            )
            .unwrap();
        let y = arena
            .push(
                ysites,
                Op::Diagonal {
                    cardinality: NonZeroU32::new(e as u32).unwrap(),
                },
            )
            .unwrap();
        let x2 = arena
            .push(
                xsites,
                Op::Power {
                    child: x,
                    copies: nz(2),
                },
            )
            .unwrap();
        let lift = arena.push(root_sites, Op::Lift { child: x2 }).unwrap();
        let xy = arena
            .push(
                root_sites,
                Op::Product {
                    children: vec![x, y],
                },
            )
            .unwrap();
        let result = arena
            .push(
                root_sites,
                Op::BlockSum {
                    terms: vec![
                        BlockTerm {
                            child: u,
                            copies: nz(1),
                        },
                        BlockTerm {
                            child: lift,
                            copies: nz(c as u128),
                        },
                        BlockTerm {
                            child: xy,
                            copies: nz(1),
                        },
                    ],
                },
            )
            .unwrap();
        let ex = Explicit::diagonal(&[0, 1], d);
        let ey = Explicit::diagonal(&[n - 2, n - 1], e);
        let dense = Explicit::disjoint(
            &[
                (&Explicit::unit(), 1),
                (&ex.product(&ex), c),
                (&ex.product(&ey), 1),
            ],
            n,
        );
        let limits = InvariantLimits::default();
        let actual = expression_invariants(&arena, result, limits).unwrap();
        for (dimension, &d) in actual.local_dimensions.iter().zip(&dense.dim[..n]) {
            assert_eq!(dimension.checked_value(), Some(d as u128));
        }
        assert_eq!(
            actual.ambient_entry_count.checked_value(),
            Some(dense.dim.iter().product::<usize>() as u128)
        );
        assert_eq!(
            actual.squared_frobenius_norm().checked_value(),
            Some(dense.support.len() as u128)
        );
        for mask in 0..1 << n {
            let flags: Vec<_> = (0..n).map(|i| mask & (1_usize << i) != 0).collect();
            let matrix = dense.matrix(mask);
            assert!(matrix.iter().flatten().all(|&x| x == 0 || x == 1));
            let exact = rank(matrix);
            let actual_rank = expression_cut_rank(&arena, result, &flags, limits).unwrap();
            assert_eq!(actual_rank.checked_value(), Some(exact as u128));
            if n == 2 && mask == 1 {
                // Weighted spectral evaluation agrees with exact dense
                // matrix rank on the length-five two-point placement.
                let expected = 5.0 * (exact as f64).log2();
                assert!((arena.evaluate(result).unwrap() - expected).abs() <= 2e-14);
            }
        }
    }
}

#[test]
fn huge_counts_limits_and_cross_arena_graph_errors() {
    let mut arena = Arena::new(points(2)).unwrap();
    let a = arena.site(0).unwrap();
    let b = arena.site(1).unwrap();
    let p = arena.placement(&[a, b]).unwrap();
    let u = arena.push(p, Op::Unit).unwrap();
    let weighted = arena
        .push(
            p,
            Op::BlockSum {
                terms: vec![
                    BlockTerm {
                        child: u,
                        copies: nz(u128::MAX),
                    },
                    BlockTerm {
                        child: u,
                        copies: nz(1),
                    },
                ],
            },
        )
        .unwrap();
    let limits = InvariantLimits::default();
    let count = expression_invariants(&arena, weighted, limits).unwrap();
    assert_eq!(count.squared_frobenius_norm().limbs_le(), &[0, 0, 0, 0, 1]);
    assert_eq!(count.ambient_entry_count.log2(), Some(256.));
    assert_eq!(arena.evaluate(weighted), Ok(640.));
    let rank = expression_cut_rank(&arena, weighted, &[true, false], limits).unwrap();
    assert_eq!(rank.limbs_le(), &[0, 0, 0, 0, 1]);
    let small = InvariantLimits {
        max_limbs: NonZeroUsize::new(1).unwrap(),
        max_work: 20,
    };
    assert_eq!(
        expression_cut_rank(&arena, weighted, &[false, false], small)
            .unwrap()
            .checked_value(),
        Some(1)
    );
    assert!(matches!(
        expression_invariants(&arena, weighted, small),
        Err(InvariantError::LimbLimit | InvariantError::WorkLimit)
    ));
    assert!(matches!(
        expression_cut_rank(&arena, weighted, &[false], limits),
        Err(InvariantError::CutLength {
            expected: 2,
            actual: 1
        })
    ));

    let mut other = Arena::new(points(2)).unwrap();
    let q = other
        .placement(&[other.site(0).unwrap(), other.site(1).unwrap()])
        .unwrap();
    let foreign = other.push(q, Op::Unit).unwrap();
    assert!(matches!(
        arena.placement(&[a, a]),
        Err(CircuitError::DuplicateSite { .. })
    ));
    assert!(matches!(
        arena.placement(&[a, other.site(1).unwrap()]),
        Err(CircuitError::ForeignSite)
    ));
    assert!(matches!(
        arena.push(q, Op::Unit),
        Err(CircuitError::ForeignPlacement)
    ));
    assert!(matches!(
        arena.push(p, Op::Lift { child: foreign }),
        Err(CircuitError::ForeignNode)
    ));
    assert!(matches!(
        arena.push(p, Op::BlockSum { terms: vec![] }),
        Err(CircuitError::EmptyBlockSum)
    ));
    assert_eq!(arena.node_ids().len(), 2);
}
