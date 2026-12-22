use std::collections::BTreeMap;

use tensor_geometry::explicit::{
    ContractionError, DenseTensor, Error as TensorError, Limits, Resource,
};
use tensor_geometry::network_execute::{
    DenseNetworkError, DenseNetworkLimits, DenseNetworkOrder, LabeledDenseTensor,
    execute_dense_network,
};
use tensor_geometry::network_plan::{
    NetworkIndex, NetworkPair, NetworkPlanError, NetworkPlanLimits, plan_tensor_network,
};

fn dense(extents: &[usize], entries: &[i64]) -> DenseTensor {
    DenseTensor::new(extents, entries, Limits::default()).unwrap()
}

fn axis(label: usize, cardinality: u64) -> NetworkIndex {
    NetworkIndex { label, cardinality }
}

fn pair(left: usize, right: usize) -> NetworkPair {
    NetworkPair { left, right }
}

#[test]
fn matrix_chain_runs_greedy_saved_plan_and_explicit_replay() {
    let a = dense(&[2, 3], &[1, 2, 0, 0, -1, 3]);
    let b = dense(&[3, 2], &[4, 0, 1, 5, 2, -1]);
    let c = dense(&[2], &[2, -1]);
    let inputs = [
        LabeledDenseTensor {
            labels: &[9, 3],
            tensor: &a,
        },
        LabeledDenseTensor {
            labels: &[3, 7],
            tensor: &b,
        },
        LabeledDenseTensor {
            labels: &[7],
            tensor: &c,
        },
    ];
    let declarations = [axis(7, 2), axis(9, 2), axis(3, 3)];
    let limits = DenseNetworkLimits::default();
    let greedy =
        execute_dense_network(&declarations, &inputs, DenseNetworkOrder::Greedy, limits).unwrap();
    assert_eq!(greedy.plan.steps[0].pair, pair(1, 2));
    assert_eq!(greedy.plan.output_labels, [9]);
    assert_eq!(greedy.tensor.shape().extents(), &[2]);
    assert_eq!(greedy.tensor.entries(), &[2, 18]);
    assert_eq!(
        (greedy.plan.cost.multiplications, greedy.plan.cost.additions),
        (12, 7)
    );

    let explicit = execute_dense_network(
        &declarations,
        &inputs,
        DenseNetworkOrder::Schedule(&[pair(0, 1), pair(3, 2)]),
        limits,
    )
    .unwrap();
    assert_eq!(explicit.tensor, greedy.tensor);
    assert_eq!(
        (
            explicit.plan.cost.multiplications,
            explicit.plan.cost.additions
        ),
        (16, 10)
    );

    let mut supplied = plan_tensor_network(
        &declarations,
        &[&[9, 3], &[3, 7], &[7]],
        NetworkPlanLimits::default(),
    )
    .unwrap();
    supplied.work_used = usize::MAX; // Historical diagnostics are not trusted.
    let replayed = execute_dense_network(
        &declarations,
        &inputs,
        DenseNetworkOrder::Plan(&supplied),
        limits,
    )
    .unwrap();
    assert_eq!(replayed.tensor, greedy.tensor);
    assert_eq!(replayed.plan.steps, supplied.steps);
    assert!(replayed.plan.work_used < usize::MAX);

    supplied.steps[0].multiplications += 1;
    assert_eq!(
        execute_dense_network(
            &declarations,
            &inputs,
            DenseNetworkOrder::Plan(&supplied),
            limits
        ),
        Err(DenseNetworkError::PlanMismatch)
    );
}

#[test]
fn branched_network_matches_direct_sum_in_canonical_open_order() {
    let center = dense(&[2, 2, 2], &[1, 2, -1, 0, 3, -2, 1, -1]);
    let leaf1 = dense(&[2, 2], &[1, 0, -1, 2]);
    let leaf2 = dense(&[2, 3], &[1, -1, 2, 0, 1, -2]);
    let leaf3 = dense(&[2], &[2, -1]);
    let scalar = dense(&[], &[-2]);
    let inputs = [
        LabeledDenseTensor {
            labels: &[5, 2, 7],
            tensor: &center,
        },
        LabeledDenseTensor {
            labels: &[99, 2],
            tensor: &leaf1,
        },
        LabeledDenseTensor {
            labels: &[7, 1],
            tensor: &leaf2,
        },
        LabeledDenseTensor {
            labels: &[5],
            tensor: &leaf3,
        },
        LabeledDenseTensor {
            labels: &[],
            tensor: &scalar,
        },
    ];
    let decl = [axis(5, 2), axis(99, 2), axis(1, 3), axis(7, 2), axis(2, 2)];
    let greedy = execute_dense_network(
        &decl,
        &inputs,
        DenseNetworkOrder::Greedy,
        DenseNetworkLimits::default(),
    )
    .unwrap();
    let replay = execute_dense_network(
        &decl,
        &inputs,
        DenseNetworkOrder::Schedule(&[pair(3, 0), pair(2, 5), pair(1, 6), pair(4, 7)]),
        DenseNetworkLimits::default(),
    )
    .unwrap();
    let (labels, shape, reference) = direct_sum(&decl, &inputs);
    assert_eq!(reference, [2, 10, -14, -2, 28, 4]);
    for result in [greedy, replay] {
        assert_eq!(result.tensor.entries(), reference);
        assert_eq!(result.plan.output_labels, labels);
        assert_eq!(result.tensor.shape().extents(), shape);
    }
}

#[test]
fn single_tensor_transposition_disconnected_outer_products_and_scalars() {
    let single = dense(&[2, 3], &[0, 1, 2, 3, 4, 5]);
    let scalar = dense(&[], &[-2]);
    let a = dense(&[2], &[3, 4]);
    let b = dense(&[3], &[0, -1, 2]);
    let limits = DenseNetworkLimits::default();
    let out = execute_dense_network(
        &[axis(9, 2), axis(1, 3)],
        &[LabeledDenseTensor {
            labels: &[9, 1],
            tensor: &single,
        }],
        DenseNetworkOrder::Greedy,
        limits,
    )
    .unwrap();
    assert_eq!(out.plan.output_labels, [1, 9]);
    assert_eq!(out.tensor.shape().extents(), &[3, 2]);
    assert_eq!(out.tensor.entries(), &[0, 3, 1, 4, 2, 5]);
    assert_eq!(out.plan.cost.multiplications, 0);

    let out = execute_dense_network(
        &[axis(9, 2), axis(1, 3)],
        &[
            LabeledDenseTensor {
                labels: &[9],
                tensor: &a,
            },
            LabeledDenseTensor {
                labels: &[1],
                tensor: &b,
            },
            LabeledDenseTensor {
                labels: &[],
                tensor: &scalar,
            },
        ],
        DenseNetworkOrder::Schedule(&[pair(0, 1), pair(3, 2)]),
        limits,
    )
    .unwrap();
    assert_eq!(out.plan.output_labels, [1, 9]);
    assert_eq!(out.tensor.entries(), &[0, 0, 6, 8, -12, -16]);

    let out = execute_dense_network(
        &[],
        &[LabeledDenseTensor {
            labels: &[],
            tensor: &scalar,
        }],
        DenseNetworkOrder::Schedule(&[]),
        limits,
    )
    .unwrap();
    assert_eq!(out.tensor.entries(), &[-2]);
    assert!(out.plan.output_labels.is_empty());
    assert!(out.tensor.shape().extents().is_empty());
}

#[test]
fn malformed_bindings_networks_and_schedule_fail_before_execution() {
    let a = dense(&[2], &[1, 2]);
    let s = dense(&[], &[1]);
    let limits = DenseNetworkLimits::default();
    let source = LabeledDenseTensor {
        labels: &[0],
        tensor: &a,
    };
    assert_eq!(
        execute_dense_network(&[], &[], DenseNetworkOrder::Greedy, limits),
        Err(DenseNetworkError::Planning(NetworkPlanError::EmptyNetwork))
    );
    assert_eq!(
        execute_dense_network(
            &[axis(0, 2)],
            &[LabeledDenseTensor {
                labels: &[0],
                tensor: &s
            }],
            DenseNetworkOrder::Greedy,
            limits
        ),
        Err(DenseNetworkError::AxisCountMismatch {
            tensor: 0,
            labels: 1,
            axes: 0
        })
    );
    assert_eq!(
        execute_dense_network(&[axis(0, 3)], &[source], DenseNetworkOrder::Greedy, limits),
        Err(DenseNetworkError::AxisExtentMismatch {
            tensor: 0,
            axis: 0,
            label: 0,
            expected: 3,
            actual: 2
        })
    );
    assert_eq!(
        execute_dense_network(&[], &[source], DenseNetworkOrder::Greedy, limits),
        Err(DenseNetworkError::Planning(
            NetworkPlanError::UnknownIndex {
                tensor: 0,
                label: 0
            }
        ))
    );
    assert_eq!(
        execute_dense_network(
            &[axis(0, 2)],
            &[source; 3],
            DenseNetworkOrder::Greedy,
            limits
        ),
        Err(DenseNetworkError::Planning(NetworkPlanError::Hyperedge {
            label: 0
        }))
    );
    assert_eq!(
        execute_dense_network(
            &[axis(0, 2)],
            &[source; 2],
            DenseNetworkOrder::Schedule(&[]),
            limits
        ),
        Err(DenseNetworkError::Planning(
            NetworkPlanError::IncorrectStepCount {
                count: 0,
                expected: 1
            }
        ))
    );
    assert_eq!(
        execute_dense_network(
            &[axis(0, 2)],
            &[source; 2],
            DenseNetworkOrder::Schedule(&[pair(0, 0)]),
            limits
        ),
        Err(DenseNetworkError::Planning(NetworkPlanError::InvalidPair {
            step: 0,
            pair: pair(0, 0)
        }))
    );
}

#[test]
fn aggregate_work_and_byte_limits_hold_across_multiple_steps_and_reordering() {
    let a = dense(&[2, 2], &[1, 0, -1, 3]);
    let b = dense(&[2, 2], &[2, 5, 1, 4]);
    let s = dense(&[], &[3]);
    let decl = [axis(9, 2), axis(1, 2), axis(3, 2)];
    let bindings = [
        LabeledDenseTensor {
            labels: &[9, 3],
            tensor: &a,
        },
        LabeledDenseTensor {
            labels: &[3, 1],
            tensor: &b,
        },
        LabeledDenseTensor {
            labels: &[],
            tensor: &s,
        },
    ];
    let pairs = [pair(0, 1), pair(3, 2)];
    let run = |limits| {
        execute_dense_network(
            &decl,
            &bindings,
            DenseNetworkOrder::Schedule(&pairs),
            limits,
        )
    };
    let default = DenseNetworkLimits::default();
    let good = run(default).unwrap();
    let operations = good.plan.cost.multiplications + good.plan.cost.additions;
    let exact = DenseNetworkLimits {
        execution: Limits {
            max_bytes: good.requested_bytes,
            max_work: good.execution_work,
            ..default.execution
        },
        max_scalar_operations: operations,
        ..default
    };
    assert_eq!(run(exact).unwrap(), good);
    assert_eq!(
        run(DenseNetworkLimits {
            max_scalar_operations: operations - 1,
            ..exact
        }),
        Err(DenseNetworkError::ScalarOperationLimit {
            limit: operations - 1,
            required: Some(operations)
        })
    );
    for (limits, resource) in [
        (
            Limits {
                max_work: good.execution_work - 1,
                ..exact.execution
            },
            Resource::Work,
        ),
        (
            Limits {
                max_bytes: good.requested_bytes - 1,
                ..exact.execution
            },
            Resource::Bytes,
        ),
    ] {
        let err = run(DenseNetworkLimits {
            execution: limits,
            ..exact
        })
        .unwrap_err();
        match err {
            DenseNetworkError::Storage(TensorError::LimitExceeded(r))
            | DenseNetworkError::Contraction {
                error: ContractionError::Storage(TensorError::LimitExceeded(r)),
                ..
            } => {
                assert_eq!(r, resource)
            }
            other => panic!("unexpected budget error: {other:?}"),
        }
    }
    assert_eq!(
        run(DenseNetworkLimits {
            execution: Limits {
                max_entries: 3,
                ..default.execution
            },
            ..default
        }),
        Err(DenseNetworkError::Storage(TensorError::LimitExceeded(
            Resource::Entries
        )))
    );
}

#[test]
fn wide_cancellation_succeeds_but_an_unrepresentable_intermediate_fails() {
    let m = i64::MAX;
    let left = dense(&[6], &[m; 6]);
    let right = dense(&[6], &[m, m, m, -m, -m, -m]);
    let result = execute_dense_network(
        &[axis(0, 6)],
        &[
            LabeledDenseTensor {
                labels: &[0],
                tensor: &left,
            },
            LabeledDenseTensor {
                labels: &[0],
                tensor: &right,
            },
        ],
        DenseNetworkOrder::Greedy,
        DenseNetworkLimits::default(),
    )
    .unwrap();
    assert_eq!(result.tensor.entries(), &[0]);
    assert!(result.tensor.shape().extents().is_empty());

    let max = dense(&[], &[m]);
    let two = dense(&[], &[2]);
    let zero = dense(&[], &[0]);
    let bindings = [&max, &two, &zero].map(|tensor| LabeledDenseTensor {
        labels: &[],
        tensor,
    });
    assert_eq!(
        execute_dense_network(
            &[],
            &bindings,
            DenseNetworkOrder::Schedule(&[pair(0, 1), pair(3, 2)]),
            DenseNetworkLimits::default()
        ),
        Err(DenseNetworkError::Contraction {
            step: 0,
            error: ContractionError::Storage(TensorError::ArithmeticOverflow)
        })
    );
    let valid = execute_dense_network(
        &[],
        &bindings,
        DenseNetworkOrder::Schedule(&[pair(1, 2), pair(3, 0)]),
        DenseNetworkLimits::default(),
    )
    .unwrap();
    assert_eq!(valid.tensor.entries(), &[0]);

    let one = dense(&[], &[1]);
    let later = [&max, &one, &two].map(|tensor| LabeledDenseTensor {
        labels: &[],
        tensor,
    });
    assert_eq!(
        execute_dense_network(
            &[],
            &later,
            DenseNetworkOrder::Schedule(&[pair(0, 1), pair(3, 2)]),
            DenseNetworkLimits::default(),
        ),
        Err(DenseNetworkError::Contraction {
            step: 1,
            error: ContractionError::Storage(TensorError::ArithmeticOverflow)
        })
    );

    let bad = execute_dense_network(
        &[],
        &bindings,
        DenseNetworkOrder::Schedule(&[pair(0, 1), pair(3, 2)]),
        DenseNetworkLimits {
            max_scalar_operations: 0,
            ..DenseNetworkLimits::default()
        },
    );
    assert_eq!(
        bad,
        Err(DenseNetworkError::ScalarOperationLimit {
            limit: 0,
            required: Some(2)
        })
    );
}

// Independent oracle: enumerate one common coordinate for every label,
// multiply all original entries, and sum into open coordinates directly.
// It does not construct intermediates, pair axes or use the planner.
fn direct_sum(
    declarations: &[NetworkIndex],
    inputs: &[LabeledDenseTensor<'_>],
) -> (Vec<usize>, Vec<usize>, Vec<i64>) {
    let dims: BTreeMap<_, _> = declarations
        .iter()
        .map(|d| (d.label, d.cardinality as usize))
        .collect();
    let mut counts = BTreeMap::<usize, usize>::new();
    for input in inputs {
        for &label in input.labels {
            *counts.entry(label).or_default() += 1;
        }
    }
    let open: Vec<_> = counts
        .iter()
        .filter_map(|(&k, &count)| (count == 1).then_some(k))
        .collect();
    let open_dims: Vec<_> = open.iter().map(|k| dims[k]).collect();
    let mut values = vec![0i128; open_dims.iter().product()];
    let mut assignment = BTreeMap::new();
    for mut flat in 0..dims.values().product() {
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
        let out = open
            .iter()
            .fold(0, |offset, label| offset * dims[label] + assignment[label]);
        values[out] += product;
    }
    (
        open,
        open_dims,
        values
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
fn seeded_networks_match_full_coordinate_sums_under_different_orders() {
    let mut rng = 0x7aff_f005_1ca7_3207;
    let limits = DenseNetworkLimits::default();
    for sample in 0..120 {
        let n = 1 + sample % 5;
        let mut labels = vec![Vec::new(); n];
        let mut declarations = Vec::new();
        let mut add = |from: usize, to: Option<usize>, extent: usize| {
            let k = declarations.len() * 3 + 41;
            declarations.push(axis(k, extent as u64));
            labels[from].push(k);
            if let Some(to) = to {
                labels[to].push(k);
            }
        };
        for a in 0..n {
            if next(&mut rng) % 4 < 3 {
                add(a, None, 1 + next(&mut rng) % 3);
            }
            for b in a + 1..n {
                if next(&mut rng) % 4 < 2 {
                    add(a, Some(b), 1 + next(&mut rng) % 2);
                    if n < 4 && next(&mut rng) % 4 < 2 {
                        add(a, Some(b), 1 + next(&mut rng) % 2);
                    }
                }
            }
        }
        let dims: BTreeMap<_, _> = declarations
            .iter()
            .map(|i| (i.label, i.cardinality as usize))
            .collect();
        let tensors: Vec<_> = labels
            .iter_mut()
            .map(|axes| {
                if !axes.is_empty() {
                    let rotate = next(&mut rng) % axes.len();
                    axes.rotate_left(rotate);
                    if next(&mut rng) % 4 < 2 {
                        axes.reverse();
                    }
                }
                let extents: Vec<_> = axes.iter().map(|k| dims[k]).collect();
                let values: Vec<_> = (0..extents.iter().product())
                    .map(|_| (next(&mut rng) % 7) as i64 - 3)
                    .collect();
                dense(&extents, &values)
            })
            .collect();
        declarations.reverse();
        let inputs: Vec<_> = labels
            .iter()
            .zip(&tensors)
            .map(|(labels, tensor)| LabeledDenseTensor { labels, tensor })
            .collect();
        let (expected_labels, expected_extents, expected_values) =
            direct_sum(&declarations, &inputs);
        let mut live: Vec<_> = (0..n).collect();
        let mut alternate = Vec::new();
        for step in 0..n - 1 {
            let i = next(&mut rng) % live.len();
            let l = live.swap_remove(i);
            let j = next(&mut rng) % live.len();
            let r = live.swap_remove(j);
            alternate.push(pair(l, r));
            live.push(n + step);
        }
        for order in [
            DenseNetworkOrder::Greedy,
            DenseNetworkOrder::Schedule(&alternate),
        ] {
            let actual = execute_dense_network(&declarations, &inputs, order, limits).unwrap();
            assert_eq!(
                actual.plan.output_labels, expected_labels,
                "sample {sample}"
            );
            assert_eq!(
                actual.tensor.shape().extents(),
                expected_extents,
                "sample {sample}"
            );
            assert_eq!(actual.tensor.entries(), expected_values, "sample {sample}");
        }
    }
}
