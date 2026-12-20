use adelica::Point;
use adelica_placement_circuits_experiment::{CircuitError, Node, Op, evaluate_circuit};
use std::num::NonZeroU64;

fn node(placement: usize, op: Op<'_>) -> Node<'_> {
    Node { placement, op }
}

fn point(x: f64, y: f64) -> Point {
    Point::new(x, y).unwrap()
}

fn copies(n: u64) -> NonZeroU64 {
    NonZeroU64::new(n).unwrap()
}

fn close(got: f64, expected: f64) {
    assert!(
        (got - expected).abs() <= 8.0 * f64::EPSILON * expected.abs().max(1.0),
        "got {got}, expected {expected}",
    );
}

#[test]
fn padding_and_direct_sum_do_not_commute() {
    let points = [point(0., 0.), point(1., 0.), point(3., 0.)];
    let sets: [&[usize]; 2] = [&[0, 1], &[0, 1, 2]];
    let mut nodes = [
        node(0, Op::Unit),
        node(0, Op::BlockSum { children: &[0, 0] }),
        node(1, Op::Lift { child: 1 }),
    ];
    close(evaluate_circuit(&points, &sets, &nodes).unwrap(), 1.);
    nodes[1] = node(1, Op::Lift { child: 0 });
    nodes[2] = node(1, Op::BlockSum { children: &[1, 1] });
    close(evaluate_circuit(&points, &sets, &nodes).unwrap(), 3.);
}

#[test]
fn overlapping_products_and_nested_block_sums() {
    let points = [point(0., 0.), point(1., 0.), point(3., 0.)];
    let sets: [&[usize]; 4] = [&[0, 1], &[1, 2], &[0, 1, 2], &[0, 1, 2]];
    let nodes = [
        node(0, Op::Unit),
        node(0, Op::BlockSum { children: &[0, 0] }),
        node(1, Op::Unit),
        node(1, Op::BlockSum { children: &[2, 2] }),
        node(2, Op::Product { children: &[1, 3] }),
        node(3, Op::Unit),
        node(2, Op::BlockSum { children: &[4, 5] }),
    ];
    close(evaluate_circuit(&points, &sets, &nodes[..5]).unwrap(), 3.);
    close(
        evaluate_circuit(&points, &sets, &nodes).unwrap(),
        3. * 3_f64.log2(),
    );
}

#[test]
fn steep_overlap_is_not_a_label_contraction() {
    let points = [point(0., 0.), point(1., 0.), point(0.5, 3_f64.sqrt() / 2.)];
    let sets: [&[usize]; 3] = [&[0, 1], &[1, 2], &[0, 1, 2]];
    let nodes = [
        node(0, Op::Diagonal { cardinality: 2 }),
        node(1, Op::Diagonal { cardinality: 2 }),
        node(2, Op::Product { children: &[0, 1] }),
    ];
    close(evaluate_circuit(&points, &sets, &nodes).unwrap(), 2.);
    close(
        evaluate_circuit(&points, &sets, &[node(2, Op::Diagonal { cardinality: 2 })]).unwrap(),
        1.5,
    );
}

#[test]
fn compressed_power_and_large_unlogged_values_stay_finite() {
    let points = [point(0., 0.), point(3., 4.)];
    let sets: [&[usize]; 1] = [&[0, 1]];
    let count = 1_u64 << 40;
    let nodes = [
        node(0, Op::Diagonal { cardinality: 2 }),
        node(
            0,
            Op::Power {
                child: 0,
                copies: copies(count),
            },
        ),
        node(0, Op::BlockSum { children: &[1, 1] }),
    ];
    let actual = evaluate_circuit(&points, &sets, &nodes).unwrap();
    // The rank would be 2^(2^40 + 1), but the logged value is finite.
    assert_eq!(actual, 5. * ((count + 1) as f64));
}

#[test]
fn singleton_units_and_unreachable_numeric_failures() {
    let points = [point(-f64::MAX, 0.), point(f64::MAX, 0.)];
    let sets: [&[usize]; 2] = [&[0], &[0, 1]];
    let nodes = [
        node(1, Op::Diagonal { cardinality: 2 }), // Overflow if reached.
        node(
            0,
            Op::Diagonal {
                cardinality: u32::MAX,
            },
        ),
        node(0, Op::BlockSum { children: &[1, 1] }),
        node(1, Op::Lift { child: 2 }),
        node(1, Op::Product { children: &[3] }),
    ];
    assert_eq!(evaluate_circuit(&points, &sets, &nodes), Ok(0.));
    assert_eq!(
        evaluate_circuit(&points, &sets, &nodes[..1]),
        Err(CircuitError::Unrepresentable { node: 0 })
    );
    let unit_like = [
        node(1, Op::Diagonal { cardinality: 1 }),
        node(1, Op::BlockSum { children: &[0] }),
    ];
    assert_eq!(evaluate_circuit(&points, &sets, &unit_like), Ok(0.));
    let huge_power = [
        node(1, Op::Diagonal { cardinality: 2 }),
        node(
            1,
            Op::Power {
                child: 0,
                copies: copies(4),
            },
        ),
    ];
    let finite_points = [point(0., 0.), point(f64::MAX / 2., 0.)];
    assert_eq!(
        evaluate_circuit(&finite_points, &sets, &huge_power),
        Err(CircuitError::Unrepresentable { node: 1 })
    );
}

#[test]
fn rejects_bad_placement_shapes_and_edges() {
    use CircuitError::*;
    let points = [point(0., 0.), point(1., 0.)];
    let sets: [&[usize]; 2] = [&[0], &[0, 1]];
    assert_eq!(evaluate_circuit(&points, &sets, &[]), Err(NoNodes));
    for malformed in [&[][..], &[1, 0], &[0, 0], &[0, 2]] {
        assert_eq!(
            evaluate_circuit(&points, &[malformed], &[node(0, Op::Unit)]),
            Err(InvalidPlacement { placement: 0 })
        );
    }
    assert_eq!(
        evaluate_circuit(
            &[point(0., 0.), point(-0., 0.)],
            &sets,
            &[node(1, Op::Unit)]
        ),
        Err(CoincidentSites)
    );
    assert_eq!(
        evaluate_circuit(&points, &sets, &[node(2, Op::Unit)]),
        Err(UnknownPlacement {
            node: 0,
            placement: 2
        })
    );
    assert_eq!(
        evaluate_circuit(&points, &sets, &[node(0, Op::Lift { child: 0 })]),
        Err(NotEarlierChild { node: 0, child: 0 })
    );
    assert_eq!(
        evaluate_circuit(&points, &sets, &[node(0, Op::Diagonal { cardinality: 0 })]),
        Err(ZeroCardinality { node: 0 })
    );
    assert_eq!(
        evaluate_circuit(&points, &sets, &[node(0, Op::BlockSum { children: &[] })]),
        Err(EmptyBlockSum { node: 0 })
    );
    assert_eq!(
        evaluate_circuit(&points, &sets, &[node(0, Op::Product { children: &[] })]),
        Ok(0.)
    );
    let invalid = [
        [node(0, Op::Unit), node(1, Op::BlockSum { children: &[0] })],
        [node(1, Op::Unit), node(0, Op::Lift { child: 0 })],
        [node(1, Op::Unit), node(0, Op::Product { children: &[0] })],
        [
            node(0, Op::Unit),
            node(
                1,
                Op::Power {
                    child: 0,
                    copies: copies(1),
                },
            ),
        ],
    ];
    for case in invalid {
        assert_eq!(
            evaluate_circuit(&points, &sets, &case),
            Err(IncompatiblePlacement { node: 1, child: 0 })
        );
    }
}

#[test]
fn entropy_padding_bound_distinguishes_unequal_and_equal_costs() {
    let points = [point(0., 0.), point(1., 0.), point(3., 0.)];
    let sets: [&[usize]; 3] = [&[0, 1], &[0, 1, 2], &[0, 2]];
    let mut nodes = [
        node(0, Op::Unit),
        node(0, Op::Diagonal { cardinality: 2 }),
        node(0, Op::BlockSum { children: &[0, 1] }),
        node(1, Op::Lift { child: 2 }),
        node(1, Op::Lift { child: 0 }),
        node(1, Op::Lift { child: 1 }),
        node(1, Op::BlockSum { children: &[4, 5] }),
    ];
    let before = evaluate_circuit(&points, &sets, &nodes[..4]).unwrap();
    let after = evaluate_circuit(&points, &sets, &nodes).unwrap();
    close(before, 3_f64.log2());
    close(after, 3. * (1. + 2_f64.powf(1.0 / 3.0)).log2());
    assert!(0. < after - before && after - before < 2.);

    nodes[1] = node(0, Op::Unit);
    close(
        evaluate_circuit(&points, &sets, &nodes).unwrap()
            - evaluate_circuit(&points, &sets, &nodes[..4]).unwrap(),
        2.,
    );

    // Inserting an interior site does not increase half-perimeter.
    nodes[0].placement = 2;
    nodes[1].placement = 2;
    nodes[2].placement = 2;
    close(
        evaluate_circuit(&points, &sets, &nodes).unwrap(),
        evaluate_circuit(&points, &sets, &nodes[..4]).unwrap(),
    );
}
