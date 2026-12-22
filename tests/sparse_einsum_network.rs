use std::{collections::BTreeMap, mem::size_of};
use tensor_geometry::{
    einsum::{EinsumError as Error, EinsumNetwork, EinsumParseLimits},
    explicit::{
        ContractionError, DenseTensor, Error as TensorError, Limits, Resource, SparseTensor,
    },
    network_execute::{
        DenseNetworkLimits, DenseNetworkOrder, LabeledSparseTensor, SparseNetworkError,
        SparseNetworkLimits, SparseNetworkOrder, execute_sparse_network,
    },
    network_plan::{NetworkPair, NetworkPlanError},
};

fn parse(notation: &str, shapes: &[&[usize]]) -> EinsumNetwork {
    EinsumNetwork::parse(notation, shapes, EinsumParseLimits::default()).unwrap()
}

fn sparse(shape: &[usize], entries: &[(Vec<usize>, i64)]) -> SparseTensor {
    SparseTensor::new(shape, entries, Limits::default()).unwrap()
}

#[test]
fn huge_ambient_product_preserves_requested_axes_and_replays() {
    let side = 1usize << (usize::BITS / 2 - 2);
    let budget = Limits {
        max_order: 2,
        max_entries: 3,
        max_bytes: 4096,
        max_work: 1000,
    };
    let left = SparseTensor::new(&[side, side], &[([7, 5], 3), ([11, 19], -2)], budget).unwrap();
    let right = SparseTensor::new(
        &[side, side],
        &[([5, 2], 4), ([19, 4], 5), ([6, 3], 9)],
        budget,
    )
    .unwrap();
    let network = parse("ij,jk->ki", &[&[side, side], &[side, side]]);
    let limits = SparseNetworkLimits {
        execution: budget,
        ..Default::default()
    };
    let plan = network.plan(limits.planning).unwrap();
    let greedy = network
        .execute_sparse(&[&left, &right], SparseNetworkOrder::Greedy, limits)
        .unwrap();
    let replay = network
        .execute_sparse(&[&left, &right], SparseNetworkOrder::Plan(&plan), limits)
        .unwrap();
    let reverse = [NetworkPair { left: 1, right: 0 }];
    let scheduled = network
        .execute_sparse(
            &[&left, &right],
            SparseNetworkOrder::Schedule(&reverse),
            limits,
        )
        .unwrap();
    assert_eq!(greedy.tensor, replay.tensor);
    assert_eq!(scheduled.tensor, replay.tensor);
    assert_eq!(network.output_labels().collect::<String>(), "ki");
    assert_eq!(replay.tensor.shape().extents(), &[side, side]);
    assert_eq!(
        replay.tensor.entries(),
        &[(2 * side + 7, 12), (4 * side + 11, -10)]
    );
    assert_eq!(replay.tensor.get(&[7, 2]), Ok(0));
    assert_eq!(replay.joined_products, 2);
    assert_eq!(replay.plan.cost.multiplications, (side as u128).pow(3));
    assert!(replay.tensor.shape().volume() > limits.execution.max_entries);
}

#[test]
fn scalar_and_disconnected_operands_cancel_and_reorder_canonically() {
    let scalar = sparse(&[], &[(vec![], -2)]);
    let row = sparse(&[2], &[(vec![1], 3)]);
    let column = sparse(&[3], &[(vec![0], 4), (vec![2], 5)]);
    let network = parse(",i,j->ji", &[&[], &[2], &[3]]);
    let limits = SparseNetworkLimits::default();
    let result = network
        .execute_sparse(
            &[&scalar, &row, &column],
            SparseNetworkOrder::Greedy,
            limits,
        )
        .unwrap();
    assert_eq!(result.tensor.shape().extents(), &[3, 2]);
    assert_eq!(result.tensor.entries(), &[(1, -24), (5, -30)]);

    let left = sparse(&[2], &[(vec![0], 1), (vec![1], 1)]);
    let right = sparse(&[2], &[(vec![0], 1), (vec![1], -1)]);
    let dot = parse("i,i->", &[&[2], &[2]])
        .execute_sparse(&[&left, &right], SparseNetworkOrder::Greedy, limits)
        .unwrap();
    assert!(dot.tensor.shape().extents().is_empty());
    assert!(dot.tensor.entries().is_empty());
    assert_eq!(dot.tensor.get(&[]), Ok(0));
    assert_eq!(dot.joined_products, 2);

    let returned = parse("->", &[&[]])
        .execute_sparse(&[&scalar], SparseNetworkOrder::Greedy, limits)
        .unwrap();
    assert_eq!(returned.tensor, scalar);
    assert_eq!(returned.joined_products, 0);
}

fn coordinates(mut offset: usize, shape: &[usize]) -> Vec<usize> {
    let mut result = vec![0; shape.len()];
    for (coordinate, extent) in result.iter_mut().zip(shape).rev() {
        *coordinate = offset % extent;
        offset /= extent;
    }
    result
}

// Independent dense oracle: enumerate complete assignments in the ambient
// Cartesian product, then sum products into the written output order.
fn dense_cartesian_sum(
    dimensions: &[usize],
    logical_axes: &[&[usize]],
    output: &[usize],
    inputs: &[Vec<i64>],
) -> Vec<i64> {
    let mut result = vec![0; output.iter().map(|&axis| dimensions[axis]).product()];
    let flat = |axes: &[usize], point: &[usize]| {
        axes.iter()
            .fold(0, |offset, &axis| offset * dimensions[axis] + point[axis])
    };
    for offset in 0..dimensions.iter().product::<usize>() {
        let point = coordinates(offset, dimensions);
        let value = inputs
            .iter()
            .zip(logical_axes)
            .map(|(input, axes)| input[flat(axes, &point)])
            .product::<i64>();
        result[flat(output, &point)] += value;
    }
    result
}

type Support = Vec<(Vec<usize>, i64)>;

// Independent sparse oracle: enumerate tuples of stored coordinates, keep
// only tuples that agree on all shared axes, then accumulate by output
// coordinate. It does not derive a pairwise join order or use tensor APIs.
fn sparse_cartesian_sum(
    dimension_count: usize,
    logical_axes: &[&[usize]],
    output: &[usize],
    inputs: &[Support],
) -> BTreeMap<Vec<usize>, i64> {
    let mut partials = vec![(vec![None; dimension_count], 1)];
    for (operand, axes) in inputs.iter().zip(logical_axes) {
        let mut next = Vec::new();
        for (assigned, product) in partials {
            for (coordinates, value) in operand {
                let mut candidate = assigned.clone();
                let agrees = axes.iter().zip(coordinates).all(|(&label, &coordinate)| {
                    if candidate[label].is_some_and(|prior| prior != coordinate) {
                        return false;
                    }
                    candidate[label] = Some(coordinate);
                    true
                });
                if agrees {
                    next.push((candidate, product * value));
                }
            }
        }
        partials = next;
    }
    let mut result = BTreeMap::new();
    for (coordinates, product) in partials {
        let key = output
            .iter()
            .map(|&label| coordinates[label].unwrap())
            .collect();
        *result.entry(key).or_default() += product;
    }
    result.retain(|_, value| *value != 0);
    result
}

#[test]
fn sparse_and_dense_execution_agree_with_two_independent_cartesian_oracles() {
    type Case<'a> = (&'a str, &'a [usize], &'a [&'a [usize]], &'a [usize]);
    let cases: [Case<'_>; 6] = [
        ("ij,jk->ki", &[3, 2, 4], &[&[0, 1], &[1, 2]], &[2, 0]),
        (
            "ab,bc,cd->da",
            &[2, 3, 2, 4],
            &[&[0, 1], &[1, 2], &[2, 3]],
            &[3, 0],
        ),
        ("ab,bc,ca->", &[2, 3, 2], &[&[0, 1], &[1, 2], &[2, 0]], &[]),
        ("ab,c,->cba", &[2, 3, 2], &[&[0, 1], &[2], &[]], &[2, 1, 0]),
        (
            "abc,cbd->da",
            &[2, 2, 3, 4],
            &[&[0, 1, 2], &[2, 1, 3]],
            &[3, 0],
        ),
        ("i,i,->", &[3], &[&[0], &[0], &[]], &[]),
    ];
    let limits = SparseNetworkLimits::default();
    let mut state = 0x452a_196c_u32;
    for (notation, dimensions, logical_axes, output) in cases {
        let operand_shapes = logical_axes
            .iter()
            .map(|axes| {
                axes.iter()
                    .map(|&axis| dimensions[axis])
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let output_shape = output
            .iter()
            .map(|&axis| dimensions[axis])
            .collect::<Vec<_>>();
        let shape_refs = operand_shapes.iter().map(Vec::as_slice).collect::<Vec<_>>();
        let network = parse(notation, &shape_refs);
        let checked_plan = network.plan(limits.planning).unwrap();
        for _ in 0..20 {
            let coefficients = operand_shapes
                .iter()
                .map(|shape| {
                    (0..shape.iter().product::<usize>())
                        .map(|_| {
                            state ^= state << 13;
                            state ^= state >> 17;
                            state ^= state << 5;
                            if state & 3 == 0 {
                                i64::from(state % 7) - 3
                            } else {
                                0
                            }
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let supports = coefficients
                .iter()
                .zip(&operand_shapes)
                .map(|(values, shape)| {
                    values
                        .iter()
                        .copied()
                        .enumerate()
                        .filter(|&(_, value)| value != 0)
                        .map(|(offset, value)| (coordinates(offset, shape), value))
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let expected_dense =
                dense_cartesian_sum(dimensions, logical_axes, output, &coefficients);
            let expected_sparse =
                sparse_cartesian_sum(dimensions.len(), logical_axes, output, &supports);
            let expected_entries = expected_dense
                .iter()
                .copied()
                .enumerate()
                .filter(|&(_, value)| value != 0)
                .collect::<Vec<_>>();
            let expected_coordinates = expected_entries
                .iter()
                .map(|&(offset, value)| (coordinates(offset, &output_shape), value))
                .collect::<BTreeMap<_, _>>();
            assert_eq!(expected_coordinates, expected_sparse, "{notation}");

            let sparse_inputs = operand_shapes
                .iter()
                .zip(supports)
                .map(|(shape, support)| sparse(shape, &support))
                .collect::<Vec<_>>();
            let dense_inputs = operand_shapes
                .iter()
                .zip(coefficients)
                .map(|(shape, values)| DenseTensor::new(shape, &values, Limits::default()).unwrap())
                .collect::<Vec<_>>();
            let sparse_result = network
                .execute_sparse(
                    &sparse_inputs.iter().collect::<Vec<_>>(),
                    SparseNetworkOrder::Plan(&checked_plan),
                    limits,
                )
                .unwrap();
            let dense_result = network
                .execute(
                    &dense_inputs.iter().collect::<Vec<_>>(),
                    DenseNetworkOrder::Plan(&checked_plan),
                    DenseNetworkLimits::default(),
                )
                .unwrap();
            assert_eq!(
                sparse_result.tensor.shape().extents(),
                output_shape,
                "{notation}"
            );
            assert_eq!(
                dense_result.tensor.shape().extents(),
                output_shape,
                "{notation}"
            );
            assert_eq!(
                sparse_result.tensor.entries(),
                expected_entries,
                "{notation}"
            );
            assert_eq!(dense_result.tensor.entries(), expected_dense, "{notation}");
        }
    }
}

fn resource_error(error: Error, expected: Resource) -> bool {
    matches!(
        error,
        Error::Storage(TensorError::LimitExceeded(found))
            | Error::SparseExecution(SparseNetworkError::Storage(TensorError::LimitExceeded(found)))
            | Error::SparseExecution(SparseNetworkError::Contraction {
                error: ContractionError::Storage(TensorError::LimitExceeded(found)), ..
            }) if found == expected
    )
}

#[test]
fn adapter_bindings_consume_exactly_the_shared_byte_and_work_caps() {
    let a = sparse(&[2], &[(vec![0], 2), (vec![1], 3)]);
    let b = sparse(&[2], &[(vec![0], -2), (vec![1], 4)]);
    let network = parse("i,i->", &[&[2], &[2]]);
    let limits = SparseNetworkLimits::default();
    let tensors = [&a, &b];
    let direct_bindings = network
        .operand_ids()
        .zip(tensors)
        .map(|(labels, tensor)| LabeledSparseTensor { labels, tensor })
        .collect::<Vec<_>>();
    let direct = execute_sparse_network(
        network.indices(),
        &direct_bindings,
        SparseNetworkOrder::Greedy,
        limits,
    )
    .unwrap();
    let execute = |limits| network.execute_sparse(&tensors, SparseNetworkOrder::Greedy, limits);
    let result = execute(limits).unwrap();
    assert_eq!(result.tensor, direct.tensor);
    assert_eq!(result.joined_products, direct.joined_products);
    assert_eq!(result.execution_work, direct.execution_work + tensors.len());
    assert_eq!(
        result.requested_bytes,
        direct.requested_bytes + tensors.len() * size_of::<LabeledSparseTensor<'_>>()
    );

    let exact = SparseNetworkLimits {
        execution: Limits {
            max_bytes: result.requested_bytes,
            max_work: result.execution_work,
            ..limits.execution
        },
        ..limits
    };
    assert_eq!(execute(exact).unwrap(), result);
    assert!(resource_error(
        execute(SparseNetworkLimits {
            execution: Limits {
                max_bytes: result.requested_bytes - 1,
                ..exact.execution
            },
            ..exact
        })
        .unwrap_err(),
        Resource::Bytes
    ));
    assert!(resource_error(
        execute(SparseNetworkLimits {
            execution: Limits {
                max_work: result.execution_work - 1,
                ..exact.execution
            },
            ..exact
        })
        .unwrap_err(),
        Resource::Work
    ));
    assert_eq!(
        execute(SparseNetworkLimits {
            execution: Limits {
                max_work: 1,
                ..limits.execution
            },
            ..limits
        }),
        Err(Error::Storage(TensorError::LimitExceeded(Resource::Work)))
    );
}

#[test]
fn wrong_bindings_forged_plan_and_bad_pair_are_typed_errors() {
    let a = sparse(&[2], &[(vec![1], 2)]);
    let other_extent = sparse(&[3], &[]);
    let other_rank = sparse(&[], &[]);
    let network = parse("i,i->", &[&[2], &[2]]);
    let limits = SparseNetworkLimits::default();
    assert_eq!(
        network.execute_sparse(&[&a], SparseNetworkOrder::Greedy, limits),
        Err(Error::ArityMismatch {
            expected: 2,
            actual: 1
        }),
    );
    assert!(matches!(
        network.execute_sparse(&[&a, &other_extent], SparseNetworkOrder::Greedy, limits),
        Err(Error::SparseExecution(
            SparseNetworkError::AxisExtentMismatch {
                tensor: 1,
                axis: 0,
                expected: 2,
                actual: 3,
                ..
            }
        )),
    ));
    assert_eq!(
        network.execute_sparse(&[&a, &other_rank], SparseNetworkOrder::Greedy, limits),
        Err(Error::SparseExecution(
            SparseNetworkError::AxisCountMismatch {
                tensor: 1,
                labels: 1,
                axes: 0,
            }
        )),
    );
    let mut forged = network.plan(limits.planning).unwrap();
    forged.cost.multiplications = 0;
    assert_eq!(
        network.execute_sparse(&[&a, &a], SparseNetworkOrder::Plan(&forged), limits),
        Err(Error::SparseExecution(SparseNetworkError::PlanMismatch)),
    );
    let pair = NetworkPair { left: 0, right: 0 };
    assert_eq!(
        network.execute_sparse(&[&a, &a], SparseNetworkOrder::Schedule(&[pair]), limits),
        Err(Error::SparseExecution(SparseNetworkError::Planning(
            NetworkPlanError::InvalidPair { step: 0, pair }
        ))),
    );
}

#[test]
fn actual_join_cap_integer_overflow_and_ambient_shape_overflow_stay_distinct() {
    let a = sparse(&[2], &[(vec![0], 1), (vec![1], 1)]);
    let limits = SparseNetworkLimits::default();
    let outer = parse("i,j->ji", &[&[2], &[2]]);
    let limited = SparseNetworkLimits {
        execution: Limits {
            max_entries: 3,
            ..limits.execution
        },
        ..limits
    };
    assert!(resource_error(
        outer
            .execute_sparse(&[&a, &a], SparseNetworkOrder::Greedy, limited)
            .unwrap_err(),
        Resource::Entries,
    ));

    let maximum = sparse(&[1], &[(vec![0], i64::MAX)]);
    let two = sparse(&[1], &[(vec![0], 2)]);
    assert_eq!(
        parse("i,i->", &[&[1], &[1]]).execute_sparse(
            &[&maximum, &two],
            SparseNetworkOrder::Greedy,
            limits
        ),
        Err(Error::SparseExecution(SparseNetworkError::Contraction {
            step: 0,
            error: ContractionError::Storage(TensorError::ArithmeticOverflow),
        })),
    );

    let width = 1usize << (usize::BITS / 2);
    let huge = sparse(&[width], &[(vec![0], 1)]);
    assert_eq!(
        parse("i,j->ji", &[&[width], &[width]]).execute_sparse(
            &[&huge, &huge],
            SparseNetworkOrder::Greedy,
            limits
        ),
        Err(Error::SparseExecution(SparseNetworkError::ShapeOverflow {
            step: 0,
            ambient_entries: (width as u128).pow(2),
        })),
    );
}
