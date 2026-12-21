//! Candidate-only test adapter. Enable at the end of expression_verification.rs
//! with a path module after the 0.3 expression engine and invariants land.
//! The tensors and flattenings come from the separate oracle module.

use super::{Dense, XY, angular_masses, close, integrated_rank, triangle};
use tensor_geometry::{
    Point, TensorProduct,
    expression::{
        Arena, BlockTerm, CircuitError, ExpressionLimits, InvariantError, InvariantLimits, Op,
        PlanResource, expression_cut_rank, expression_invariants, expression_support_count,
    },
};
use std::num::{NonZeroU32, NonZeroU128, NonZeroUsize};

fn d(x: usize) -> NonZeroU32 {
    NonZeroU32::new(u32::try_from(x).unwrap()).unwrap()
}

fn copies(x: u128) -> NonZeroU128 {
    NonZeroU128::new(x).unwrap()
}

fn draw(seed: &mut u64, modulus: u32) -> usize {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (((*seed >> 32) as u32) % modulus) as usize
}

#[test]
fn materialized_candidate_triangle_and_coincidence() {
    let mut arena = Arena::new(triangle().to_vec()).unwrap();
    let a = arena.site(0).unwrap();
    let b = arena.site(1).unwrap();
    let c = arena.site(2).unwrap();
    let ab = arena.placement(&[a, b]).unwrap();
    let ac = arena.placement(&[c, a]).unwrap();
    let abc = arena.placement(&[c, b, a]).unwrap();
    let x = arena.push(ab, Op::Diagonal { cardinality: d(2) }).unwrap();
    let y = arena.push(ac, Op::Diagonal { cardinality: d(2) }).unwrap();
    let x = arena.push(abc, Op::Lift { child: x }).unwrap();
    let y = arena.push(abc, Op::Lift { child: y }).unwrap();
    let mixed = arena
        .push(
            abc,
            Op::BlockSum {
                terms: vec![
                    BlockTerm {
                        child: x,
                        copies: copies(1),
                    },
                    BlockTerm {
                        child: y,
                        copies: copies(1),
                    },
                ],
            },
        )
        .unwrap();
    let equal = arena
        .push(
            abc,
            Op::BlockSum {
                terms: vec![BlockTerm {
                    child: x,
                    copies: copies(2),
                }],
            },
        )
        .unwrap();
    let bounds = [6. * (2_f64.powf(0.5) + 2_f64.powf(2. / 3.)).log2(), 9.];
    let masses = angular_masses(&XY);
    let da = Dense::diagonal(3, &[0, 1], 2);
    let db = Dense::diagonal(3, &[0, 2], 2);
    let strict_explicit = Dense::blocks(3, &[0, 1, 2], &[(&da, 1), (&db, 1)]);
    let equal_explicit = Dense::blocks(3, &[0, 1, 2], &[(&da, 2)]);
    let plan = arena.plan(&[mixed, equal, mixed]).unwrap();
    assert_eq!(plan.roots(), &[mixed, equal, mixed]);
    let results = plan.evaluate().unwrap();
    close(results[0], bounds[0], "candidate mixed spectral");
    close(results[1], bounds[1], "candidate equal spectral");
    assert_eq!(results[0], results[2]);

    for ((root, expected), upper) in [(mixed, strict_explicit), (equal, equal_explicit)]
        .iter()
        .zip([2. + 5. * 3_f64.log2(), 9.])
    {
        let limits = InvariantLimits::default();
        for mask in 0..8 {
            let flags: Vec<_> = (0..3).map(|i| (mask & (1_usize << i)) != 0).collect();
            let rank = expression_cut_rank(&arena, *root, &flags, limits).unwrap();
            assert_eq!(rank.checked_value(), Some(expected.rank(mask) as u128));
        }
        close(
            integrated_rank(expected, &masses),
            upper,
            "explicit profile",
        );
    }

    // The alpha rejects coincidence explicitly; it must not collapse labels.
    let p = Point::new(0., 0.).unwrap();
    let q = Point::new(1., 0.).unwrap();
    let r = Point::new(3., 0.).unwrap();
    let alias = Point::new(-0., 0.).unwrap();
    assert!(matches!(
        Arena::new(vec![p, alias]),
        Err(CircuitError::CoincidentSites { .. })
    ));
    let coincident = TensorProduct::new([p, alias, r]);
    assert!(matches!(
        Arena::from_tensor_product(&coincident),
        Err(CircuitError::CoincidentSites { .. })
    ));
    let mut product = TensorProduct::new([p, q, r]);
    product.add_index(&[0, 1], 2).unwrap();
    product.add_index(&[1, 2], 3).unwrap();
    let (a, root) = Arena::from_tensor_product(&product).unwrap();
    let inv = expression_invariants(&a, root, InvariantLimits::default()).unwrap();
    assert_eq!(
        inv.local_dimensions()
            .iter()
            .map(|d| d.checked_value())
            .collect::<Vec<_>>(),
        [Some(2), Some(6), Some(3)],
    );
    let rank =
        expression_cut_rank(&a, root, &[true, false, false], InvariantLimits::default()).unwrap();
    assert_eq!(rank.checked_value(), Some(2));
    close(
        a.evaluate(root).unwrap(),
        1. + 2. * 3_f64.log2(),
        "legacy adapter value",
    );
}

#[test]
fn seeded_mixed_subplacements_counted_sums_and_powers() {
    let mut seed = 0x0049_ad3e_11ca;
    for case in 0..64 {
        let n = 2 + case % 2;
        let mut arena = Arena::new(triangle()[..n].to_vec()).unwrap();
        let all: Vec<_> = (0..n).map(|i| arena.site(i).unwrap()).collect();
        let root_sites = arena
            .placement(&all.iter().copied().rev().collect::<Vec<_>>())
            .unwrap();
        let xsites = arena.placement(&all[..2]).unwrap();
        let ysites = arena.placement(&all[(n - 2)..n]).unwrap();
        let cardinality = 2 + draw(&mut seed, 2);
        let other = 2 + draw(&mut seed, 2);
        let multiplicity = 1 + draw(&mut seed, 2);
        let u = arena.push(root_sites, Op::Unit).unwrap();
        let x = arena
            .push(
                xsites,
                Op::Diagonal {
                    cardinality: d(cardinality),
                },
            )
            .unwrap();
        let y = arena
            .push(
                ysites,
                Op::Diagonal {
                    cardinality: d(other),
                },
            )
            .unwrap();
        let x2 = arena
            .push(
                xsites,
                Op::Power {
                    child: x,
                    copies: copies(2),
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
                            copies: copies(1),
                        },
                        BlockTerm {
                            child: lift,
                            copies: copies(multiplicity as u128),
                        },
                        BlockTerm {
                            child: xy,
                            copies: copies(1),
                        },
                    ],
                },
            )
            .unwrap();
        let ex = Dense::diagonal(n, &[0, 1], cardinality);
        let ey = Dense::diagonal(n, &[n - 2, n - 1], other);
        let placement: Vec<_> = (0..n).collect();
        let dense = Dense::blocks(
            n,
            &placement,
            &[
                (&Dense::unit(n), 1),
                (&ex.product(&ex), multiplicity),
                (&ex.product(&ey), 1),
            ],
        );
        let limits = InvariantLimits::default();
        let actual = expression_invariants(&arena, result, limits).unwrap();
        assert_eq!(actual.local_dimensions().len(), n);
        for (dimension, &d) in actual.local_dimensions().iter().zip(&dense.dimensions) {
            assert_eq!(dimension.checked_value(), Some(d as u128));
        }
        assert_eq!(
            actual.ambient_entry_count().checked_value(),
            Some(dense.ambient() as u128)
        );
        assert_eq!(
            actual.squared_frobenius_norm().checked_value(),
            Some(dense.support.len() as u128)
        );
        assert_eq!(
            expression_support_count(&arena, result, limits)
                .unwrap()
                .checked_value(),
            Some(dense.support.len() as u128),
        );
        for mask in 0..1 << n {
            let flags: Vec<_> = (0..n).map(|i| mask & (1_usize << i) != 0).collect();
            let rank = expression_cut_rank(&arena, result, &flags, limits).unwrap();
            let explicit = dense.rank(mask);
            assert_eq!(rank.checked_value(), Some(explicit as u128));
            if n == 2 && mask == 1 {
                close(
                    arena.evaluate(result).unwrap(),
                    3. * (explicit as f64).log2(),
                    "two-site rank spectral",
                );
            }
        }
    }
}

#[test]
fn huge_counts_query_limits_and_cross_arena_graph_errors() {
    let mut arena = Arena::new(triangle()[..2].to_vec()).unwrap();
    let a = arena.site(0).unwrap();
    let b = arena.site(1).unwrap();
    let p = arena.placement(&[a, b]).unwrap();
    let unit = arena.push(p, Op::Unit).unwrap();
    let compressed = arena
        .push(
            p,
            Op::BlockSum {
                terms: vec![
                    BlockTerm {
                        child: unit,
                        copies: copies(u128::MAX),
                    },
                    BlockTerm {
                        child: unit,
                        copies: copies(1),
                    },
                ],
            },
        )
        .unwrap();
    let limits = InvariantLimits::default();
    let count = expression_invariants(&arena, compressed, limits).unwrap();
    assert_eq!(count.squared_frobenius_norm().limbs_le(), &[0, 0, 0, 0, 1]);
    assert_eq!(count.ambient_entry_count().log2(), Some(256.));
    close(
        arena.evaluate(compressed).unwrap(),
        384.,
        "compressed spectral cost",
    );
    let r = expression_cut_rank(&arena, compressed, &[true, false], limits).unwrap();
    assert_eq!(r.limbs_le(), &[0, 0, 0, 0, 1]);

    let small = InvariantLimits {
        max_limbs: NonZeroUsize::new(1).unwrap(),
        max_work: 20,
    };
    assert_eq!(
        expression_cut_rank(&arena, compressed, &[false, false], small)
            .unwrap()
            .checked_value(),
        Some(1),
    );
    assert!(matches!(
        expression_invariants(&arena, compressed, small),
        Err(InvariantError::LimbLimit | InvariantError::WorkLimit)
    ));
    let exact = ExpressionLimits {
        max_roots: 1,
        max_nodes: 2,
        max_edges: 2,
    };
    assert!(arena.plan_with_limits(&[compressed], exact).is_ok());
    assert!(matches!(
        arena.plan_with_limits(&[compressed, compressed], exact),
        Err(CircuitError::PlanLimitExceeded {
            resource: PlanResource::Roots,
            limit: 1
        })
    ));
    assert!(matches!(
        arena.plan_with_limits(
            &[compressed],
            ExpressionLimits {
                max_nodes: 1,
                ..exact
            }
        ),
        Err(CircuitError::PlanLimitExceeded {
            resource: PlanResource::Nodes,
            limit: 1
        })
    ));
    assert!(matches!(
        arena.plan_with_limits(
            &[compressed],
            ExpressionLimits {
                max_edges: 1,
                ..exact
            }
        ),
        Err(CircuitError::PlanLimitExceeded {
            resource: PlanResource::Edges,
            limit: 1
        })
    ));

    let mut other = Arena::new(triangle()[..2].to_vec()).unwrap();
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
