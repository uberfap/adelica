use tensor_geometry::expression::{
    Arena, BlockTerm, CircuitError, ExpressionLimits, NodeId, Op, PlacementId, PlanResource,
};
use tensor_geometry::{Point, TensorProduct};
use std::num::{NonZeroU32, NonZeroU128};

fn p(x: f64, y: f64) -> Point {
    Point::new(x, y).unwrap()
}

fn count(n: u128) -> NonZeroU128 {
    NonZeroU128::new(n).unwrap()
}

fn term(child: NodeId, copies: u128) -> BlockTerm {
    BlockTerm {
        child,
        copies: count(copies),
    }
}

fn diagonal(cardinality: u32) -> Op {
    Op::Diagonal {
        cardinality: NonZeroU32::new(cardinality).unwrap(),
    }
}

fn close(got: f64, expected: f64) {
    assert!(
        (got - expected).abs() <= 8.0 * f64::EPSILON * expected.abs().max(1.0),
        "got {got}, expected {expected}",
    );
}

fn placement(arena: &mut Arena, indexes: &[usize]) -> PlacementId {
    let sites: Vec<_> = indexes.iter().map(|&i| arena.site(i).unwrap()).collect();
    arena.placement(&sites).unwrap()
}

fn unit(arena: &mut Arena, at: PlacementId) -> NodeId {
    arena.push(at, Op::Unit).unwrap()
}

fn blocks(arena: &mut Arena, at: PlacementId, entries: &[(NodeId, u128)]) -> NodeId {
    arena
        .push(
            at,
            Op::BlockSum {
                terms: entries.iter().map(|&(id, q)| term(id, q)).collect(),
            },
        )
        .unwrap()
}

fn product(arena: &mut Arena, at: PlacementId, children: &[NodeId]) -> NodeId {
    arena
        .push(
            at,
            Op::Product {
                children: children.to_vec(),
            },
        )
        .unwrap()
}

fn lift(arena: &mut Arena, at: PlacementId, child: NodeId) -> NodeId {
    arena.push(at, Op::Lift { child }).unwrap()
}

#[test]
fn canonical_placement_and_earlier_only_views() {
    let mut arena = Arena::new(vec![p(0., 0.), p(1., 0.), p(3., 0.)]).unwrap();
    let a = arena.site(0).unwrap();
    let b = arena.site(1).unwrap();
    let c = arena.site(2).unwrap();
    let canonical = arena.placement(&[c, b, a]).unwrap();
    assert_eq!(Ok(canonical), arena.placement(&[a, c, b]));
    assert_eq!(arena.placement_sites(canonical).unwrap(), &[a, b, c]);
    assert_eq!(arena.points()[c.index()], p(3., 0.));
    let local = arena.placement(&[b, a]).unwrap();
    let x = unit(&mut arena, local);
    let y = lift(&mut arena, canonical, x);
    let z = blocks(&mut arena, canonical, &[(y, 3), (y, 5)]);
    let w = product(&mut arena, canonical, &[z, y, z]);
    assert_eq!(arena.node_ids().collect::<Vec<_>>(), vec![x, y, z, w]);
    for id in arena.node_ids() {
        let v = arena.node(id).unwrap();
        assert!(v.op.children().all(|child| child.index() < id.index()));
    }
    let v = arena.node(z).unwrap();
    assert_eq!(v.placement, canonical);
    assert!(matches!(v.op, Op::BlockSum { terms } if terms == &[term(y, 3), term(y, 5)]));
}

#[test]
fn rejects_cross_arena_identifiers_even_at_identical_coordinates() {
    let points = vec![p(0., 0.), p(3., 0.)];
    let mut a = Arena::new(points.clone()).unwrap();
    let mut b = Arena::new(points).unwrap();
    let pa = placement(&mut a, &[0, 1]);
    let pb = placement(&mut b, &[0, 1]);
    let na = unit(&mut a, pa);
    let nb = unit(&mut b, pb);
    assert_eq!(na.index(), nb.index());
    assert_ne!(na, nb);
    assert!(matches!(a.node(nb), Err(CircuitError::ForeignNode)));
    assert_eq!(a.evaluate(nb), Err(CircuitError::ForeignNode));
    assert_eq!(a.placement_sites(pb), Err(CircuitError::ForeignPlacement));
    assert_eq!(
        a.placement(&[b.site(0).unwrap()]),
        Err(CircuitError::ForeignSite)
    );
    assert_eq!(
        a.push(pa, Op::Lift { child: nb }),
        Err(CircuitError::ForeignNode)
    );
    assert_eq!(a.push(pb, Op::Unit), Err(CircuitError::ForeignPlacement));
    assert_eq!(a.node_ids().len(), 1);
}

#[test]
fn malformed_placements_and_operators_do_not_mutate_graph() {
    use CircuitError::*;
    assert!(matches!(Arena::new(vec![]), Err(EmptySites)));
    assert!(matches!(
        Arena::new(vec![p(0., -0.), p(-0., 0.)]),
        Err(CoincidentSites {
            first: 0,
            second: 1
        })
    ));
    let mut arena = Arena::new(vec![p(0., 0.), p(1., 0.)]).unwrap();
    let a = arena.site(0).unwrap();
    assert_eq!(arena.site(2), Err(UnknownSite { index: 2 }));
    assert_eq!(arena.placement(&[]), Err(EmptyPlacement));
    assert_eq!(arena.placement(&[a, a]), Err(DuplicateSite { index: 0 }));
    let local = placement(&mut arena, &[0]);
    let global = placement(&mut arena, &[0, 1]);
    let x = unit(&mut arena, local);
    let y = unit(&mut arena, global);
    assert_eq!(
        arena.push(global, Op::BlockSum { terms: vec![] }),
        Err(EmptyBlockSum)
    );
    for (at, op, child) in [
        (
            global,
            Op::BlockSum {
                terms: vec![term(x, 1)],
            },
            x,
        ),
        (
            global,
            Op::Power {
                child: x,
                copies: count(1),
            },
            x,
        ),
        (local, Op::Lift { child: y }, y),
        (local, Op::Product { children: vec![y] }, y),
    ] {
        assert_eq!(
            arena.push(at, op),
            Err(IncompatiblePlacement {
                child: child.index()
            }),
        );
    }
    assert_eq!(arena.node_ids().len(), 2);
    let empty_product = product(&mut arena, global, &[]);
    assert_eq!(empty_product.index(), 2);
    assert_eq!(arena.evaluate(empty_product), Ok(0.));
}

#[test]
fn padding_and_counted_block_sums_do_not_commute() {
    let mut arena = Arena::new(vec![p(0., 0.), p(1., 0.), p(3., 0.)]).unwrap();
    let near = placement(&mut arena, &[0, 1]);
    let far = placement(&mut arena, &[0, 1, 2]);
    let x = unit(&mut arena, near);
    let small_sum = blocks(&mut arena, near, &[(x, 2)]);
    let sum_then_pad = lift(&mut arena, far, small_sum);
    let padded = lift(&mut arena, far, x);
    let pad_then_sum = blocks(&mut arena, far, &[(padded, 2)]);
    close(arena.evaluate(sum_then_pad).unwrap(), 1.);
    close(arena.evaluate(pad_then_sum).unwrap(), 3.);
}

#[test]
fn overlapping_products_and_nested_counted_block_sums() {
    let mut arena = Arena::new(vec![p(0., 0.), p(1., 0.), p(3., 0.)]).unwrap();
    let left = placement(&mut arena, &[0, 1]);
    let right = placement(&mut arena, &[1, 2]);
    let full = placement(&mut arena, &[0, 1, 2]);
    let x = unit(&mut arena, left);
    let l = blocks(&mut arena, left, &[(x, 2)]);
    let y = unit(&mut arena, right);
    let r = blocks(&mut arena, right, &[(y, 2)]);
    let both = product(&mut arena, full, &[l, r]);
    let z = unit(&mut arena, full);
    let outer = blocks(&mut arena, full, &[(both, 2), (z, 1)]);
    close(arena.evaluate(both).unwrap(), 3.);
    close(arena.evaluate(outer).unwrap(), 3. * 5_f64.log2());
}

#[test]
fn overlap_does_not_contract_labels() {
    let mut arena = Arena::new(vec![p(0., 0.), p(1., 0.), p(0.5, 3_f64.sqrt() / 2.)]).unwrap();
    let left = placement(&mut arena, &[0, 1]);
    let right = placement(&mut arena, &[1, 2]);
    let all = placement(&mut arena, &[0, 1, 2]);
    let x = arena.push(left, diagonal(2)).unwrap();
    let y = arena.push(right, diagonal(2)).unwrap();
    let both = product(&mut arena, all, &[x, y]);
    let one = arena.push(all, diagonal(2)).unwrap();
    close(arena.evaluate(both).unwrap(), 2.);
    close(arena.evaluate(one).unwrap(), 1.5);
}

#[test]
fn multiplicities_beyond_u128_total_stay_compressed() {
    let mut arena = Arena::new(vec![p(0., 0.), p(3., 4.)]).unwrap();
    let at = placement(&mut arena, &[0, 1]);
    let bit = arena.push(at, diagonal(2)).unwrap();
    let repeated = blocks(&mut arena, at, &[(bit, u128::MAX), (bit, u128::MAX)]);
    // The total block count exceeds u128, but log2 is close to 129.
    close(arena.evaluate(repeated).unwrap(), 5. * 130.);
    let powered = arena
        .push(
            at,
            Op::Power {
                child: bit,
                copies: count(u128::MAX),
            },
        )
        .unwrap();
    close(arena.evaluate(powered).unwrap(), 5. * (u128::MAX as f64));
    let with_small_prefix = blocks(&mut arena, at, &[(bit, 2), (powered, u128::MAX)]);
    close(
        arena.evaluate(with_small_prefix).unwrap(),
        5. * (u128::MAX as f64),
    );
    let counted = blocks(&mut arena, at, &[(bit, 3)]);
    let explicit = blocks(&mut arena, at, &[(bit, 1), (bit, 1), (bit, 1)]);
    close(
        arena.evaluate(counted).unwrap(),
        arena.evaluate(explicit).unwrap(),
    );
}

#[test]
fn singleton_support_and_unreachable_overflow() {
    let mut arena = Arena::new(vec![p(-f64::MAX, 0.), p(f64::MAX, 0.)]).unwrap();
    let local = placement(&mut arena, &[0]);
    let full = placement(&mut arena, &[0, 1]);
    let overflow = arena.push(full, diagonal(2)).unwrap();
    let local_diagonal = arena.push(local, diagonal(u32::MAX)).unwrap();
    let repeated = blocks(&mut arena, local, &[(local_diagonal, u128::MAX)]);
    let leaf = lift(&mut arena, full, repeated);
    let global_unit = arena.push(full, diagonal(1)).unwrap();
    let one_copy = blocks(&mut arena, full, &[(global_unit, 1)]);
    let genuine_sum = blocks(&mut arena, full, &[(global_unit, 2)]);
    assert_eq!(arena.evaluate(leaf), Ok(0.));
    assert_eq!(arena.evaluate(one_copy), Ok(0.));
    for id in [overflow, genuine_sum] {
        assert_eq!(
            arena.evaluate(id),
            Err(CircuitError::Unrepresentable { node: id.index() })
        );
    }
    let mut finite = Arena::new(vec![p(0., 0.), p(f64::MAX / 2., 0.)]).unwrap();
    let at = placement(&mut finite, &[0, 1]);
    let binary = finite.push(at, diagonal(2)).unwrap();
    let large = finite
        .push(
            at,
            Op::Power {
                child: binary,
                copies: count(4),
            },
        )
        .unwrap();
    assert_eq!(
        finite.evaluate(large),
        Err(CircuitError::Unrepresentable {
            node: large.index()
        })
    );
}

#[test]
fn unequal_and_equal_cost_padding_responds_to_scale() {
    let mut arena = Arena::new(vec![p(0., 0.), p(1., 0.), p(3., 0.)]).unwrap();
    let near = placement(&mut arena, &[0, 1]);
    let far_edge = placement(&mut arena, &[0, 2]);
    let all = placement(&mut arena, &[0, 1, 2]);
    let local_unit = unit(&mut arena, near);
    let local_bit = arena.push(near, diagonal(2)).unwrap();
    let small_sum = blocks(&mut arena, near, &[(local_unit, 1), (local_bit, 1)]);
    let a = lift(&mut arena, all, local_unit);
    let b = lift(&mut arena, all, local_bit);
    let large_sum = blocks(&mut arena, all, &[(a, 1), (b, 1)]);
    let before = arena.evaluate(small_sum).unwrap();
    let after = arena.evaluate(large_sum).unwrap();
    close(before, 3_f64.log2());
    close(after, 3. * (1. + 2_f64.powf(1.0 / 3.0)).log2());
    assert!(0. < after - before && after - before < 2.);
    let unit_twice_small = blocks(&mut arena, near, &[(local_unit, 2)]);
    let unit_twice_large = blocks(&mut arena, all, &[(a, 2)]);
    close(
        arena.evaluate(unit_twice_large).unwrap() - arena.evaluate(unit_twice_small).unwrap(),
        2.,
    );
    // The intermediate site does not increase the scale of the long edge.
    let edge_unit = unit(&mut arena, far_edge);
    let edge_sum = blocks(&mut arena, far_edge, &[(edge_unit, 2)]);
    close(
        arena.evaluate(edge_sum).unwrap(),
        arena.evaluate(unit_twice_large).unwrap(),
    );
}

#[test]
fn deep_circuit_evaluates_iteratively_without_expanding_paths() {
    let mut arena = Arena::new(vec![p(0., 0.), p(1., 0.)]).unwrap();
    let at = placement(&mut arena, &[0, 1]);
    let zero = unit(&mut arena, at);
    let mut root = arena.push(at, diagonal(2)).unwrap();
    for _ in 0..50_000 {
        root = product(&mut arena, at, &[root, zero, zero]);
    }
    assert_eq!(arena.evaluate(root), Ok(1.));
}

#[test]
fn shift_before_normalization_when_absolute_log_value_overflows() {
    let tiny = f64::MIN_POSITIVE;
    let mut arena = Arena::new(vec![p(0., 0.), p(tiny, 0.)]).unwrap();
    let at = placement(&mut arena, &[0, 1]);
    let small = arena.push(at, diagonal(2)).unwrap();
    let mut high = small;
    for _ in 0..20 {
        high = arena
            .push(
                at,
                Op::Power {
                    child: high,
                    copies: count(1_u128 << 64),
                },
            )
            .unwrap();
    }
    let h = arena.evaluate(high).unwrap();
    assert_eq!(h, 2_f64.powi(258));
    assert!((h / tiny).is_infinite());
    let sum = blocks(&mut arena, at, &[(high, u128::MAX), (small, u128::MAX)]);
    assert_eq!(arena.evaluate(sum), Ok(h));
}

#[test]
fn plans_share_reachable_nodes_and_keep_requested_root_order() {
    let mut arena = Arena::new(vec![p(0., 0.), p(3., 4.)]).unwrap();
    let at = placement(&mut arena, &[0, 1]);
    let first = arena.push(at, diagonal(2)).unwrap();
    let unrelated = unit(&mut arena, at);
    let second = product(&mut arena, at, &[first, first]);
    let third = blocks(&mut arena, at, &[(first, 2), (second, 3)]);
    let roots = [third, first, third, second];

    let limit = ExpressionLimits {
        max_roots: 4,
        max_nodes: 3,
        max_edges: 4,
    };
    let plan = arena.plan_with_limits(&roots, limit).unwrap();
    assert!(std::ptr::eq(plan.arena(), &arena));
    assert_eq!(plan.roots(), &roots);
    assert_eq!(plan.node_ids(), &[first, second, third]);
    assert!(!plan.node_ids().contains(&unrelated));
    let expected = 5.0 * 16_f64.log2();
    assert_eq!(plan.evaluate().unwrap(), vec![expected, 5., expected, 10.]);
    assert_eq!(plan.evaluate(), arena.evaluate_roots(&roots));

    for (limits, resource, amount) in [
        (
            ExpressionLimits {
                max_roots: 3,
                ..limit
            },
            PlanResource::Roots,
            3,
        ),
        (
            ExpressionLimits {
                max_nodes: 2,
                ..limit
            },
            PlanResource::Nodes,
            2,
        ),
        (
            ExpressionLimits {
                max_edges: 3,
                ..limit
            },
            PlanResource::Edges,
            3,
        ),
    ] {
        assert_eq!(
            arena.plan_with_limits(&roots, limits).unwrap_err(),
            CircuitError::PlanLimitExceeded {
                resource,
                limit: amount
            }
        );
    }

    let empty = arena
        .plan_with_limits(
            &[],
            ExpressionLimits {
                max_roots: 0,
                max_nodes: 0,
                max_edges: 0,
            },
        )
        .unwrap();
    assert!(empty.node_ids().is_empty());
    assert_eq!(empty.evaluate(), Ok(Vec::new()));
}

#[test]
fn a_multi_root_numeric_error_does_not_prevent_later_valid_queries() {
    let mut arena = Arena::new(vec![p(-f64::MAX, 0.), p(f64::MAX, 0.)]).unwrap();
    let at = placement(&mut arena, &[0, 1]);
    let first_bad = arena.push(at, diagonal(2)).unwrap();
    let second_bad = blocks(&mut arena, at, &[(first_bad, 3)]);
    let zero = unit(&mut arena, at);
    let roots = [zero, second_bad, first_bad];
    assert_eq!(
        arena.evaluate_roots(&roots),
        Err(CircuitError::Unrepresentable {
            node: first_bad.index()
        })
    );
    assert_eq!(arena.evaluate_roots(&[zero, zero]), Ok(vec![0., 0.]));
}

#[test]
fn converting_shared_indices_preserves_labels_geometry_and_isolated_sites() {
    let points = [p(0., 0.), p(3., 0.), p(0., 4.), p(100., 100.)];
    let mut old = TensorProduct::new(points);
    old.add_index(&[2, 1, 0], 2).unwrap();
    old.add_index(&[1, 0], 4).unwrap();
    old.add_index(&[0, 1], 2).unwrap();
    old.add_index(&[3], 8).unwrap();
    let (arena, root) = Arena::from_tensor_product(&old).unwrap();
    assert_eq!(arena.points(), &points);
    let root_view = arena.node(root).unwrap();
    let root_sites = arena.placement_sites(root_view.placement).unwrap();
    assert_eq!(
        root_sites.iter().map(|s| s.index()).collect::<Vec<_>>(),
        [0, 1, 2, 3]
    );
    let Op::Product { children } = root_view.op else {
        panic!("converted root should be the grouped product");
    };
    assert_eq!(children.len(), 4);
    assert_ne!(children[1], children[2]); // independent labels on the same support
    assert_eq!(
        arena.node(children[1]).unwrap().placement,
        arena.node(children[2]).unwrap().placement
    );
    assert_eq!(arena.evaluate(root).ok(), old.geometric_cost());
    assert_eq!(arena.evaluate(root), Ok(15.));

    let isolated = TensorProduct::new(points);
    let (isolated_arena, root) = Arena::from_tensor_product(&isolated).unwrap();
    assert!(matches!(isolated_arena.node(root).unwrap().op, Op::Unit));
    assert_eq!(isolated_arena.evaluate(root), Ok(0.));
}

#[test]
fn conversion_rejects_unsupported_geometry_without_affecting_the_product() {
    let empty = TensorProduct::new([]);
    assert!(matches!(
        Arena::from_tensor_product(&empty),
        Err(CircuitError::EmptySites)
    ));
    assert_eq!(empty.geometric_cost(), Some(0.));

    let mut coincident = TensorProduct::new([p(-0.0, 0.0), p(0.0, -0.0)]);
    coincident.add_index(&[0, 1], 4).unwrap();
    assert!(matches!(
        Arena::from_tensor_product(&coincident),
        Err(CircuitError::CoincidentSites {
            first: 0,
            second: 1
        })
    ));
    assert_eq!(coincident.site_count(), 2);
    assert_eq!(
        coincident.cut_rank(&[true, false]).unwrap().checked_value(),
        Some(4)
    );
    assert_eq!(coincident.geometric_cost(), Some(0.));
}
