use std::num::{NonZeroU32, NonZeroU128};
use tensor_geometry::Point;
use tensor_geometry::explicit::{
    BridgeError, BridgeLimits, Error, Limits, Resource, SparseTensor, materialize,
};
use tensor_geometry::expression::{
    Arena, BlockTerm, CircuitError, InvariantLimits, Op, PlanResource, expression_invariants,
};

fn count(n: u128) -> NonZeroU128 {
    NonZeroU128::new(n).unwrap()
}

fn diagonal(d: u32) -> Op {
    Op::Diagonal {
        cardinality: NonZeroU32::new(d).unwrap(),
    }
}

fn arena(points: usize) -> Arena {
    Arena::new(
        (0..points)
            .map(|x| Point::new(x as f64, 0.).unwrap())
            .collect(),
    )
    .unwrap()
}

#[test]
fn materializes_explicit_coordinate_order_for_lifts_overlap_powers_and_counted_blocks() {
    // The global site table contains unused site 2. Axis order is 0,1,3
    // irrespective of the order in which the full placement was declared.
    let mut a = arena(4);
    let [a0, a1, _, a3] = [0, 1, 2, 3].map(|i| a.site(i).unwrap());
    let p13 = a.placement(&[a3, a1]).unwrap();
    let p03 = a.placement(&[a3, a0]).unwrap();
    let p013 = a.placement(&[a3, a1, a0]).unwrap();
    let two = a.push(p13, diagonal(2)).unwrap();
    let three = a.push(p03, diagonal(3)).unwrap();
    let l2 = a.push(p013, Op::Lift { child: two }).unwrap();
    let l3 = a.push(p013, Op::Lift { child: three }).unwrap();
    let p = a
        .push(
            p013,
            Op::Product {
                children: vec![two, three],
            },
        )
        .unwrap();
    let reversed = a
        .push(
            p013,
            Op::Product {
                children: vec![three, two],
            },
        )
        .unwrap();
    let p3 = a
        .push(
            p013,
            Op::Power {
                child: p,
                copies: count(3),
            },
        )
        .unwrap();
    let b = a
        .push(
            p013,
            Op::BlockSum {
                terms: vec![
                    BlockTerm {
                        child: l2,
                        copies: count(2),
                    },
                    BlockTerm {
                        child: l3,
                        copies: count(1),
                    },
                ],
            },
        )
        .unwrap();
    let nested = a
        .push(
            p013,
            Op::Product {
                children: vec![p3, b],
            },
        )
        .unwrap();
    let l = Limits::default();
    let m = |id| {
        let v = materialize(&a, id, BridgeLimits::default()).unwrap();
        assert_eq!(v.sites, [0, 1, 3]);
        assert!(v.tensor.entries().windows(2).all(|p| p[0].0 < p[1].0));
        assert!(v.tensor.entries().iter().all(|&(_, value)| value == 1));
        v.tensor
    };
    assert_eq!(
        m(l3),
        SparseTensor::new(
            &[3, 1, 3],
            &[([0, 0, 0], 1), ([1, 0, 1], 1), ([2, 0, 2], 1)],
            l
        )
        .unwrap()
    );
    let mut expected = Vec::new();
    let mut swapped = Vec::new();
    for x in 0..2 {
        for y in 0..3 {
            expected.push(([y, x, 3 * x + y], 1));
            swapped.push(([y, x, 2 * y + x], 1));
        }
    }
    assert_eq!(m(p), SparseTensor::new(&[3, 2, 6], &expected, l).unwrap());
    assert_eq!(
        m(reversed),
        SparseTensor::new(&[3, 2, 6], &swapped, l).unwrap()
    );
    assert_ne!(m(p), m(reversed));
    // Enumerate all tuples of the two shared digits, with independent
    // integer formulae for the second and third copies of each local basis.
    let mut pow = Vec::new();
    for x in 0..8 {
        for y in 0..27 {
            let z = 36 * (3 * (x / 4) + y / 9)
                + 6 * (3 * (x / 2 % 2) + y / 3 % 3)
                + (3 * (x % 2) + y % 3);
            pow.push(([y, x, z], 1));
        }
    }
    assert_eq!(m(p3), SparseTensor::new(&[27, 8, 216], &pow, l).unwrap());
    let sum = [
        ([0, 0, 0], 1),
        ([0, 1, 1], 1),
        ([1, 2, 2], 1),
        ([1, 3, 3], 1),
        ([2, 4, 4], 1),
        ([3, 4, 5], 1),
        ([4, 4, 6], 1),
    ];
    assert_eq!(m(b), SparseTensor::new(&[5, 5, 7], &sum, l).unwrap());
    let nested = m(nested);
    assert_eq!(nested.shape().extents(), &[135, 40, 1512]);
    assert_eq!(nested.entries().len(), pow.len() * sum.len());
    for ([y, x, z], _) in pow {
        for ([ay, ax, az], _) in sum {
            assert_eq!(
                nested.get(&[5 * y + ay, 5 * x + ax, 7 * z + az]).unwrap(),
                1
            );
        }
    }
    for id in [p, p3, b] {
        let x = m(id);
        let expected = expression_invariants(&a, id, InvariantLimits::default()).unwrap();
        assert_eq!(
            expected.nonzero_entry_count().checked_value(),
            Some(x.entries().len() as u128)
        );
        for (&extent, count) in x.shape().extents().iter().zip(expected.local_dimensions()) {
            assert_eq!(Some(extent as u128), count.checked_value());
        }
    }
}

#[test]
fn counts_each_shared_node_once_and_each_listed_edge_even_if_repeated() {
    let mut a = arena(3);
    let ids = [0, 1, 2].map(|i| a.site(i).unwrap());
    let small = a.placement(&ids[..2]).unwrap();
    let all = a.placement(&ids).unwrap();
    let wire = a.push(small, diagonal(2)).unwrap();
    // An unmaterializable and unrelated graph cannot consume the root budget.
    for _ in 0..64 {
        a.push(
            small,
            Op::Power {
                child: wire,
                copies: count(u128::MAX),
            },
        )
        .unwrap();
    }
    let lift = a.push(all, Op::Lift { child: wire }).unwrap();
    let root = a
        .push(
            all,
            Op::Product {
                children: vec![lift, wire, lift],
            },
        )
        .unwrap();
    let exact = BridgeLimits {
        max_nodes: 3,
        max_edges: 4,
        ..BridgeLimits::default()
    };
    let v = materialize(&a, root, exact).unwrap();
    assert_eq!(v.tensor.shape().extents(), &[8, 8, 1]);
    assert_eq!(v.tensor.entries().len(), 8);
    assert!(matches!(
        materialize(
            &a,
            root,
            BridgeLimits {
                max_nodes: 2,
                ..exact
            }
        ),
        Err(BridgeError::Circuit(CircuitError::PlanLimitExceeded {
            resource: PlanResource::Nodes,
            limit: 2,
        }))
    ));
    assert!(matches!(
        materialize(
            &a,
            root,
            BridgeLimits {
                max_edges: 3,
                ..exact
            }
        ),
        Err(BridgeError::Circuit(CircuitError::PlanLimitExceeded {
            resource: PlanResource::Edges,
            limit: 3,
        }))
    ));
    let other = arena(3);
    assert!(matches!(
        materialize(&other, root, exact),
        Err(BridgeError::Circuit(CircuitError::ForeignNode))
    ));
}

#[test]
fn shared_budget_counts_planning_and_intermediate_buffers_without_dense_allocation() {
    let mut a = arena(2);
    let sites = [a.site(0).unwrap(), a.site(1).unwrap()];
    let p = a.placement(&sites).unwrap();
    let unit = a.push(p, Op::Unit).unwrap();
    let id = a.push(p, Op::Product { children: vec![] }).unwrap();
    let power = a
        .push(
            p,
            Op::Power {
                child: unit,
                copies: count(u128::MAX),
            },
        )
        .unwrap();
    for root in [id, power] {
        let res = materialize(&a, root, BridgeLimits::default()).unwrap();
        assert_eq!(res.tensor.shape().extents(), &[1, 1]);
        assert_eq!(res.tensor.entries(), &[(0, 1)]);
    }
    let wire = a.push(p, diagonal(20_000)).unwrap();
    let bounded = BridgeLimits {
        materialization: Limits {
            max_entries: 20_000,
            max_bytes: 500_000,
            ..Limits::default()
        },
        ..BridgeLimits::default()
    };
    let res = materialize(&a, wire, bounded).unwrap();
    assert_eq!(res.tensor.shape().volume(), 400_000_000);
    assert_eq!(res.tensor.entries().len(), 20_000);
    assert_eq!(res.tensor.get(&[19_999, 19_999]).unwrap(), 1);
    assert_eq!(res.tensor.get(&[19_999, 0]).unwrap(), 0);
    for (limits, why) in [
        (
            Limits {
                max_entries: 19_999,
                ..bounded.materialization
            },
            Resource::Entries,
        ),
        (
            Limits {
                max_work: 0,
                ..bounded.materialization
            },
            Resource::Work,
        ),
        (
            Limits {
                max_bytes: 0,
                ..bounded.materialization
            },
            Resource::Bytes,
        ),
        (
            Limits {
                max_order: 1,
                ..bounded.materialization
            },
            Resource::Order,
        ),
    ] {
        assert!(matches!(
            materialize(&a, wire, BridgeLimits { materialization: limits, ..bounded }),
            Err(BridgeError::Explicit(Error::LimitExceeded(r))) if r == why
        ));
    }
    // Even a unit-sized result can have a nontrivial cumulative graph/scratch
    // bill. The claimed byte budget is not merely the output COO entries.
    let result_only = Limits {
        max_bytes: std::mem::size_of::<(usize, i64)>(),
        ..Limits::default()
    };
    assert!(matches!(
        materialize(
            &a,
            power,
            BridgeLimits {
                materialization: result_only,
                ..bounded
            }
        ),
        Err(BridgeError::Explicit(Error::LimitExceeded(Resource::Bytes)))
    ));
    let enormous = a
        .push(
            p,
            Op::BlockSum {
                terms: vec![BlockTerm {
                    child: unit,
                    copies: count(u128::MAX),
                }],
            },
        )
        .unwrap();
    assert!(matches!(
        materialize(&a, enormous, BridgeLimits::default()),
        Err(BridgeError::Explicit(Error::ShapeOverflow))
    ));
}
