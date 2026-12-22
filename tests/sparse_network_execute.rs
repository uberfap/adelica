use std::collections::BTreeMap;

use tensor_geometry::explicit::{
    ContractionError, DenseTensor, Error as TensorError, Limits, Resource, SparseTensor,
};
use tensor_geometry::network_execute::{
    DenseNetworkLimits, LabeledDenseTensor, LabeledSparseTensor, SparseNetworkError,
    SparseNetworkLimits, SparseNetworkOrder, execute_dense_network, execute_sparse_network,
};
use tensor_geometry::network_plan::{
    NetworkIndex, NetworkPair, NetworkPlanError, NetworkPlanLimits, plan_tensor_network,
};

fn index(label: usize, cardinality: usize) -> NetworkIndex {
    NetworkIndex {
        label,
        cardinality: cardinality as u64,
    }
}

fn pair(left: usize, right: usize) -> NetworkPair {
    NetworkPair { left, right }
}

fn dense(shape: &[usize], values: &[i64]) -> DenseTensor {
    DenseTensor::new(shape, values, Limits::default()).unwrap()
}

fn sparse(shape: &[usize], values: &[i64]) -> SparseTensor {
    dense(shape, values).to_sparse(Limits::default()).unwrap()
}

#[test]
fn huge_ambient_shape_uses_only_joined_entries_and_reorders() {
    // At least 2^28 ambient entries even on a 32-bit target. The output
    // and both inputs cannot be densified under these deliberately tiny limits.
    let n = 1usize << (usize::BITS / 2 - 2);
    let per_call = Limits {
        max_order: 2,
        max_entries: 3,
        max_bytes: 4096,
        max_work: 1000,
    };
    let a = SparseTensor::new(&[n, n], &[([7, 5], 3), ([11, 19], -2)], per_call).unwrap();
    let b =
        SparseTensor::new(&[n, n], &[([5, 2], 4), ([19, 4], 5), ([6, 3], 9)], per_call).unwrap();
    let dims = [index(3, n), index(1, n), index(99, n)];
    let operands = [
        LabeledSparseTensor {
            labels: &[99, 3],
            tensor: &a,
        },
        LabeledSparseTensor {
            labels: &[3, 1],
            tensor: &b,
        },
    ];
    let limits = SparseNetworkLimits {
        execution: per_call,
        ..SparseNetworkLimits::default()
    };
    let result =
        execute_sparse_network(&dims, &operands, SparseNetworkOrder::Greedy, limits).unwrap();
    assert_eq!(result.tensor.shape().extents(), &[n, n]);
    assert_eq!(result.plan.output_labels, [1, 99]);
    assert_eq!(
        result.tensor.entries(),
        &[(2 * n + 7, 12), (4 * n + 11, -10)]
    );
    assert_eq!(result.joined_products, 2);
    assert_eq!(result.plan.cost.multiplications, (n as u128).pow(3));
    assert!(result.requested_bytes <= per_call.max_bytes);
    assert!(result.execution_work <= per_call.max_work);
    assert!(result.tensor.shape().volume() > per_call.max_entries);
    let checked = execute_sparse_network(
        &dims,
        &operands,
        SparseNetworkOrder::Plan(&result.plan),
        limits,
    )
    .unwrap();
    assert_eq!(checked.tensor, result.tensor);
    assert_eq!(checked.joined_products, result.joined_products);
}

#[test]
fn sparse_outer_products_scalars_and_single_operand_permutation() {
    let a = sparse(&[2], &[0, -2]);
    let b = sparse(&[3], &[0, 0, 4]);
    let scale = sparse(&[], &[3]);
    let reference = execute_sparse_network(
        &[index(9, 2), index(1, 3)],
        &[
            LabeledSparseTensor {
                labels: &[9],
                tensor: &a,
            },
            LabeledSparseTensor {
                labels: &[1],
                tensor: &b,
            },
            LabeledSparseTensor {
                labels: &[],
                tensor: &scale,
            },
        ],
        SparseNetworkOrder::Schedule(&[pair(0, 1), pair(3, 2)]),
        SparseNetworkLimits::default(),
    )
    .unwrap();
    assert_eq!(reference.plan.output_labels, [1, 9]);
    assert_eq!(reference.tensor.shape().extents(), &[3, 2]);
    assert_eq!(reference.tensor.entries(), &[(5, -24)]);
    assert_eq!(reference.joined_products, 2);

    let input = sparse(&[2, 3], &[0, 1, 0, 0, 0, -2]);
    let transposed = execute_sparse_network(
        &[index(9, 2), index(1, 3)],
        &[LabeledSparseTensor {
            labels: &[9, 1],
            tensor: &input,
        }],
        SparseNetworkOrder::Schedule(&[]),
        SparseNetworkLimits::default(),
    )
    .unwrap();
    assert_eq!(transposed.tensor.shape().extents(), &[3, 2]);
    assert_eq!(transposed.tensor.entries(), &[(2, 1), (5, -2)]);
    assert_eq!(transposed.joined_products, 0);

    let zero = sparse(&[], &[0]);
    let zero_chain = execute_sparse_network(
        &[],
        &[
            LabeledSparseTensor {
                labels: &[],
                tensor: &scale,
            },
            LabeledSparseTensor {
                labels: &[],
                tensor: &zero,
            },
        ],
        SparseNetworkOrder::Greedy,
        SparseNetworkLimits::default(),
    )
    .unwrap();
    assert_eq!(zero_chain.tensor.shape().extents(), &[]);
    assert_eq!(zero_chain.tensor.get(&[]).unwrap(), 0);
    assert!(zero_chain.tensor.entries().is_empty());
    assert_eq!(zero_chain.joined_products, 0);
}

#[test]
fn wide_cancellation_and_late_narrowing_are_exact() {
    let m = i64::MAX;
    let left = sparse(&[6], &[m; 6]);
    let right = sparse(&[6], &[m, m, m, -m, -m, -m]);
    let out = execute_sparse_network(
        &[index(6, 6)],
        &[
            LabeledSparseTensor {
                labels: &[6],
                tensor: &left,
            },
            LabeledSparseTensor {
                labels: &[6],
                tensor: &right,
            },
        ],
        SparseNetworkOrder::Greedy,
        SparseNetworkLimits::default(),
    )
    .unwrap();
    assert_eq!(out.joined_products, 6);
    assert_eq!(out.tensor.get(&[]).unwrap(), 0);
    assert!(out.tensor.entries().is_empty());

    let max = sparse(&[], &[m]);
    let one = sparse(&[], &[1]);
    let two = sparse(&[], &[2]);
    let operands = [&max, &one, &two].map(|tensor| LabeledSparseTensor {
        labels: &[],
        tensor,
    });
    assert_eq!(
        execute_sparse_network(
            &[],
            &operands,
            SparseNetworkOrder::Schedule(&[pair(0, 1), pair(3, 2)]),
            SparseNetworkLimits::default()
        ),
        Err(SparseNetworkError::Contraction {
            step: 1,
            error: ContractionError::Storage(TensorError::ArithmeticOverflow)
        })
    );
}

#[test]
fn real_join_cap_applies_even_when_all_outputs_cancel() {
    let a = sparse(&[2, 2], &[1, 1, 1, 1]);
    let b = sparse(&[2, 2], &[1, 1, -1, -1]);
    let dims = [index(1, 2), index(2, 2), index(3, 2)];
    let operands = [
        LabeledSparseTensor {
            labels: &[1, 2],
            tensor: &a,
        },
        LabeledSparseTensor {
            labels: &[2, 3],
            tensor: &b,
        },
    ];
    let run = |entries| {
        execute_sparse_network(
            &dims,
            &operands,
            SparseNetworkOrder::Greedy,
            SparseNetworkLimits {
                execution: Limits {
                    max_entries: entries,
                    ..Limits::default()
                },
                ..SparseNetworkLimits::default()
            },
        )
    };
    assert_eq!(
        run(4),
        Err(SparseNetworkError::Contraction {
            step: 0,
            error: ContractionError::Storage(TensorError::LimitExceeded(Resource::Entries))
        })
    );
    let result = run(8).unwrap();
    assert_eq!(result.joined_products, 8);
    assert_eq!(result.tensor.shape().extents(), &[2, 2]);
    assert!(result.tensor.entries().is_empty());
}

#[test]
fn work_and_requested_bytes_are_cumulative_including_final_permutation() {
    let a = sparse(&[2, 2], &[1, 0, -1, 3]);
    let b = sparse(&[2, 2], &[2, 5, 1, 4]);
    let scale = sparse(&[], &[3]);
    let dims = [index(9, 2), index(1, 2), index(3, 2)];
    let operands = [
        LabeledSparseTensor {
            labels: &[9, 3],
            tensor: &a,
        },
        LabeledSparseTensor {
            labels: &[3, 1],
            tensor: &b,
        },
        LabeledSparseTensor {
            labels: &[],
            tensor: &scale,
        },
    ];
    let order = [pair(0, 1), pair(3, 2)];
    let run = |execution| {
        execute_sparse_network(
            &dims,
            &operands,
            SparseNetworkOrder::Schedule(&order),
            SparseNetworkLimits {
                execution,
                ..SparseNetworkLimits::default()
            },
        )
    };
    let result = run(Limits::default()).unwrap();
    assert_eq!(result.tensor.entries(), &[(0, 6), (1, 3), (2, 15), (3, 21)]);
    assert_eq!(result.joined_products, 10);
    let exact = Limits {
        max_bytes: result.requested_bytes,
        max_work: result.execution_work,
        ..Limits::default()
    };
    assert_eq!(run(exact).unwrap(), result);
    for (limits, resource) in [
        (
            Limits {
                max_work: exact.max_work - 1,
                ..exact
            },
            Resource::Work,
        ),
        (
            Limits {
                max_bytes: exact.max_bytes - 1,
                ..exact
            },
            Resource::Bytes,
        ),
    ] {
        match run(limits).unwrap_err() {
            SparseNetworkError::Storage(TensorError::LimitExceeded(r))
            | SparseNetworkError::Contraction {
                error: ContractionError::Storage(TensorError::LimitExceeded(r)),
                ..
            } => assert_eq!(r, resource),
            error => panic!("unexpected resource error: {error:?}"),
        }
    }
}

#[test]
fn malformed_plans_bindings_and_unrepresentable_offsets_are_rejected() {
    let t = sparse(&[2], &[1, 0]);
    let i = LabeledSparseTensor {
        labels: &[0],
        tensor: &t,
    };
    let limits = SparseNetworkLimits::default();
    assert_eq!(
        execute_sparse_network(&[], &[], SparseNetworkOrder::Greedy, limits),
        Err(SparseNetworkError::Planning(NetworkPlanError::EmptyNetwork))
    );
    assert_eq!(
        execute_sparse_network(&[index(0, 3)], &[i], SparseNetworkOrder::Greedy, limits),
        Err(SparseNetworkError::AxisExtentMismatch {
            tensor: 0,
            axis: 0,
            label: 0,
            expected: 3,
            actual: 2
        })
    );
    assert_eq!(
        execute_sparse_network(
            &[],
            &[LabeledSparseTensor {
                labels: &[],
                tensor: &t
            }],
            SparseNetworkOrder::Greedy,
            limits
        ),
        Err(SparseNetworkError::AxisCountMismatch {
            tensor: 0,
            labels: 0,
            axes: 1
        })
    );
    assert_eq!(
        execute_sparse_network(&[index(0, 2)], &[i; 3], SparseNetworkOrder::Greedy, limits),
        Err(SparseNetworkError::Planning(NetworkPlanError::Hyperedge {
            label: 0
        }))
    );
    assert_eq!(
        execute_sparse_network(
            &[index(0, 2)],
            &[i; 2],
            SparseNetworkOrder::Schedule(&[pair(0, 0)]),
            limits
        ),
        Err(SparseNetworkError::Planning(
            NetworkPlanError::InvalidPair {
                step: 0,
                pair: pair(0, 0)
            }
        ))
    );
    let dims = [index(0, 2)];
    let mut supplied =
        plan_tensor_network(&dims, &[&[0], &[0]], NetworkPlanLimits::default()).unwrap();
    supplied.steps[0].multiplications += 1;
    assert_eq!(
        execute_sparse_network(&dims, &[i; 2], SparseNetworkOrder::Plan(&supplied), limits),
        Err(SparseNetworkError::PlanMismatch)
    );

    let n = 1usize << (usize::BITS / 2);
    let enormous = SparseTensor::new(&[n], &[([0], 1)], Limits::default()).unwrap();
    assert_eq!(
        execute_sparse_network(
            &[index(4, n), index(7, n)],
            &[
                LabeledSparseTensor {
                    labels: &[4],
                    tensor: &enormous
                },
                LabeledSparseTensor {
                    labels: &[7],
                    tensor: &enormous
                },
            ],
            SparseNetworkOrder::Greedy,
            limits,
        ),
        Err(SparseNetworkError::ShapeOverflow {
            step: 0,
            ambient_entries: (n as u128).pow(2)
        })
    );
}

// Independent oracle: sum over full assignments once, without any pairwise
// joins, intermediate tensors, planner predictions, or library offset maps.
fn direct_sum(
    dims: &BTreeMap<usize, usize>,
    inputs: &[LabeledDenseTensor<'_>],
) -> (Vec<usize>, Vec<i64>) {
    let mut degrees = BTreeMap::<usize, usize>::new();
    for input in inputs {
        for &label in input.labels {
            *degrees.entry(label).or_default() += 1;
        }
    }
    let open: Vec<_> = degrees
        .into_iter()
        .filter_map(|(k, degree)| (degree == 1).then_some(k))
        .collect();
    let mut result = vec![0i128; open.iter().map(|k| dims[k]).product()];
    let mut assignment = BTreeMap::new();
    for mut flat in 0..dims.values().product::<usize>() {
        for (&label, &d) in dims.iter().rev() {
            assignment.insert(label, flat % d);
            flat /= d;
        }
        let product: i128 = inputs
            .iter()
            .map(|input| {
                let at = input
                    .labels
                    .iter()
                    .fold(0, |offset, label| offset * dims[label] + assignment[label]);
                i128::from(input.tensor.entries()[at])
            })
            .product();
        let offset = open
            .iter()
            .fold(0, |offset, label| offset * dims[label] + assignment[label]);
        result[offset] += product;
    }
    (
        open,
        result
            .into_iter()
            .map(|v| i64::try_from(v).unwrap())
            .collect(),
    )
}

fn next(state: &mut u64) -> usize {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 32) as usize
}

#[test]
fn seeded_sparse_networks_match_full_sums_and_dense_execution() {
    let mut random = 0x55de_d19f_3e51_8940;
    for sample in 0..100 {
        let n = 1 + sample % 5;
        let mut labels = vec![Vec::new(); n];
        let mut decl = Vec::new();
        let mut add = |from: usize, to: Option<usize>, dim: usize| {
            let label = decl.len() * 5 + 13;
            decl.push(index(label, dim));
            labels[from].push(label);
            if let Some(to) = to {
                labels[to].push(label);
            }
        };
        for a in 0..n {
            if next(&mut random) % 4 < 3 {
                add(a, None, 1 + next(&mut random) % 3);
            }
            for b in a + 1..n {
                if next(&mut random) % 4 < 2 {
                    add(a, Some(b), 1 + next(&mut random) % 2);
                }
            }
        }
        let dims: BTreeMap<_, _> = decl
            .iter()
            .map(|i| (i.label, i.cardinality as usize))
            .collect();
        let tensors: Vec<_> = labels
            .iter_mut()
            .map(|axes| {
                if next(&mut random) % 4 < 2 {
                    axes.reverse();
                }
                let extents: Vec<_> = axes.iter().map(|k| dims[k]).collect();
                let values: Vec<_> = (0..extents.iter().product::<usize>())
                    .map(|_| {
                        if next(&mut random) % 4 < 2 {
                            0
                        } else {
                            (next(&mut random) % 7) as i64 - 3
                        }
                    })
                    .collect();
                dense(&extents, &values)
            })
            .collect();
        let sparse: Vec<_> = tensors
            .iter()
            .map(|t| t.to_sparse(Limits::default()).unwrap())
            .collect();
        let dense_inputs: Vec<_> = labels
            .iter()
            .zip(&tensors)
            .map(|(labels, tensor)| LabeledDenseTensor { labels, tensor })
            .collect();
        let sparse_inputs: Vec<_> = labels
            .iter()
            .zip(&sparse)
            .map(|(labels, tensor)| LabeledSparseTensor { labels, tensor })
            .collect();
        let (expected_labels, expected) = direct_sum(&dims, &dense_inputs);
        let mut live: Vec<_> = (0..n).collect();
        let mut alternate = Vec::new();
        for step in 0..n - 1 {
            let i = next(&mut random) % live.len();
            let left = live.swap_remove(i);
            let j = next(&mut random) % live.len();
            let right = live.swap_remove(j);
            alternate.push(pair(left, right));
            live.push(n + step);
        }
        for order in [
            SparseNetworkOrder::Greedy,
            SparseNetworkOrder::Schedule(&alternate),
        ] {
            let out = execute_sparse_network(
                &decl,
                &sparse_inputs,
                order,
                SparseNetworkLimits::default(),
            )
            .unwrap();
            let parity =
                execute_dense_network(&decl, &dense_inputs, order, DenseNetworkLimits::default())
                    .unwrap();
            let actual = out.tensor.to_dense(Limits::default()).unwrap();
            assert_eq!(actual.entries(), expected, "sample {sample}");
            assert_eq!(out.plan.output_labels, expected_labels, "sample {sample}");
            assert_eq!(out.plan.steps, parity.plan.steps, "sample {sample}");
            assert_eq!(actual, parity.tensor, "sample {sample}");
            assert!((out.joined_products as u128) <= out.plan.cost.multiplications);
        }
    }
}
