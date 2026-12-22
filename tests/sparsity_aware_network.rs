use tensor_geometry::{
    explicit::{Error as TensorError, Limits, Resource, SparseTensor},
    network_execute::{
        LabeledSparseTensor, SparseNetworkLimits, SparseNetworkOrder, execute_sparse_network,
    },
    network_plan::{
        NetworkIndex, NetworkPair, NetworkPlanError, SparseJoinProductEstimate,
        SparsityAwarePlanningError as PlanningError, SparsityAwarePlanningLimits,
        plan_sparsity_aware_network, plan_tensor_network, replay_tensor_network,
    },
};

fn index(label: usize, cardinality: u64) -> NetworkIndex {
    NetworkIndex { label, cardinality }
}

fn binding<'a>(labels: &'a [usize], tensor: &'a SparseTensor) -> LabeledSparseTensor<'a> {
    LabeledSparseTensor { labels, tensor }
}

fn make<Coordinates: AsRef<[usize]>>(
    shape: &[usize],
    entries: &[(Coordinates, i64)],
) -> SparseTensor {
    SparseTensor::new(shape, entries, Limits::default()).unwrap()
}

fn run_chain(
    dimensions: [u64; 4],
    left: &SparseTensor,
    middle: &SparseTensor,
    right: &SparseTensor,
) -> (
    usize,
    usize,
    SparseJoinProductEstimate,
    SparseJoinProductEstimate,
) {
    let labels: &[&[usize]] = &[&[0, 1], &[1, 2], &[2, 3]];
    let inputs = [
        binding(labels[0], left),
        binding(labels[1], middle),
        binding(labels[2], right),
    ];
    let indices = dimensions
        .into_iter()
        .enumerate()
        .map(|(label, cardinality)| index(label, cardinality))
        .collect::<Vec<_>>();
    let limits = SparsityAwarePlanningLimits::default();
    let dense = plan_tensor_network(&indices, labels, limits.topology).unwrap();
    let sparse = plan_sparsity_aware_network(&indices, &inputs, limits).unwrap();
    let schedule = sparse
        .plan
        .steps
        .iter()
        .map(|step| step.pair)
        .collect::<Vec<_>>();
    let replayed = replay_tensor_network(&indices, labels, &schedule, limits.topology).unwrap();
    assert_eq!(sparse.plan.steps, replayed.steps);
    assert_eq!(sparse.plan.cost, replayed.cost);
    assert_eq!(sparse.plan.output_labels, replayed.output_labels);
    assert_ne!(dense.steps[0].pair, sparse.plan.steps[0].pair);
    let execute = |plan| {
        execute_sparse_network(
            &indices,
            &inputs,
            SparseNetworkOrder::Plan(plan),
            SparseNetworkLimits::default(),
        )
        .unwrap()
    };
    let dimension_result = execute(&dense);
    let support_result = execute(&sparse.plan);
    assert_eq!(dimension_result.tensor, support_result.tensor);
    let actual_second = support_result.joined_products as u128
        - sparse.support_estimates[0].joined_products.upper_bound();
    assert!(actual_second <= sparse.support_estimates[1].joined_products.upper_bound());
    assert!(
        sparse
            .support_estimates
            .last()
            .unwrap()
            .output_support_upper_bound
            >= support_result.tensor.entries().len() as u128
    );
    (
        dimension_result.joined_products,
        support_result.joined_products,
        sparse.support_estimates[0].joined_products,
        sparse.support_estimates[1].joined_products,
    )
}

#[test]
fn support_selection_can_avoid_a_known_empty_join() {
    let mut left_entries = Vec::new();
    for row in 0..4 {
        for column in 0..4 {
            left_entries.push(([row, column], 1));
        }
    }
    let left = make(&[4, 4], &left_entries);
    let middle = make(
        &[4, 4],
        &[([0, 0], 1), ([1, 0], 1), ([2, 0], 1), ([3, 0], 1)],
    );
    let right = make(&[4, 4], &[([1, 0], 1)]);
    assert_eq!(
        run_chain([4, 4, 4, 4], &left, &middle, &right),
        (
            16,
            0,
            SparseJoinProductEstimate::ExactInputCount(0),
            SparseJoinProductEstimate::UpperBound(0),
        )
    );
}

#[test]
fn support_selection_can_be_worse_when_the_other_order_cancels() {
    let left = make(&[16, 1], &[([0, 0], 1), ([1, 0], 1)]);
    let middle = make(&[1, 2], &[([0, 0], 1), ([0, 1], 1)]);
    let right = make(
        &[2, 4],
        &[
            ([0, 0], 1),
            ([0, 1], 1),
            ([0, 2], 1),
            ([0, 3], 1),
            ([1, 0], -1),
            ([1, 1], -1),
            ([1, 2], -1),
            ([1, 3], -1),
        ],
    );
    assert_eq!(
        run_chain([16, 1, 2, 4], &left, &middle, &right),
        (
            8,
            20,
            SparseJoinProductEstimate::ExactInputCount(4),
            SparseJoinProductEstimate::UpperBound(32),
        )
    );
}

#[test]
fn projected_group_counts_agree_with_independent_cartesian_pairs() {
    // Shared labels 3 and 7 are noncontiguous and change physical order.
    let indices = [index(3, 2), index(7, 3), index(10, 2), index(22, 2)];
    let mut state = 0xff89_c3de_u32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state & 3 != 0
    };
    for _ in 0..64 {
        let mut left_entries = Vec::new();
        let mut right_entries = Vec::new();
        for first in 0..2 {
            for second in 0..3 {
                for third in 0..2 {
                    if next() {
                        left_entries.push(([first, second, third], 1));
                    }
                    if next() {
                        right_entries.push(([first, third, second], -1));
                    }
                }
            }
        }
        let count = left_entries
            .iter()
            .map(|(left, _)| {
                right_entries
                    .iter()
                    .filter(|(right, _)| left[1] == right[2] && left[2] == right[0])
                    .count()
            })
            .sum::<usize>();
        let left = make(&[2, 3, 2], &left_entries);
        let right = make(&[2, 2, 3], &right_entries);
        let inputs = [binding(&[10, 7, 3], &left), binding(&[3, 22, 7], &right)];
        let sparse =
            plan_sparsity_aware_network(&indices, &inputs, SparsityAwarePlanningLimits::default())
                .unwrap();
        assert_eq!(
            sparse.support_estimates[0].joined_products,
            SparseJoinProductEstimate::ExactInputCount(count as u128)
        );
        let result = execute_sparse_network(
            &indices,
            &inputs,
            SparseNetworkOrder::Plan(&sparse.plan),
            SparseNetworkLimits::default(),
        )
        .unwrap();
        assert_eq!(result.joined_products, count);
        assert!(
            result.tensor.entries().len() as u128
                <= sparse.support_estimates[0].output_support_upper_bound
        );
    }
}

#[test]
fn scalar_disconnected_zero_and_ties_are_deterministic() {
    let scalar = make(&[], &[(Vec::<usize>::new(), -2)]);
    let row = make(&[3], &[([0], 7), ([1], 9)]);
    let column = make(&[3], &[([1], 5), ([2], -1)]);
    let indices = [index(9, 3), index(4, 3)];
    let inputs = [
        binding(&[], &scalar),
        binding(&[9], &row),
        binding(&[4], &column),
    ];
    let limits = SparsityAwarePlanningLimits::default();
    let first = plan_sparsity_aware_network(&indices, &inputs, limits).unwrap();
    let repeat = plan_sparsity_aware_network(&indices, &inputs, limits).unwrap();
    assert_eq!(first, repeat);
    assert_eq!(first.plan.steps[0].pair, NetworkPair { left: 0, right: 1 });
    assert_eq!(
        first.support_estimates[0].joined_products,
        SparseJoinProductEstimate::ExactInputCount(2)
    );
    assert_eq!(
        first.support_estimates[1].joined_products,
        SparseJoinProductEstimate::UpperBound(4)
    );
    let execution = execute_sparse_network(
        &indices,
        &inputs,
        SparseNetworkOrder::Plan(&first.plan),
        SparseNetworkLimits::default(),
    )
    .unwrap();
    assert_eq!(
        execution.tensor.entries(),
        &[(3, -70), (4, -90), (6, 14), (7, 18)]
    );

    let one = plan_sparsity_aware_network(&[], &[binding(&[], &scalar)], limits).unwrap();
    assert!(one.plan.steps.is_empty());
    assert!(one.plan.output_labels.is_empty());
    assert!(one.support_estimates.is_empty());
    let zero = make(&[3], &[] as &[([usize; 1], i64)]);
    let zero_pair = [binding(&[9], &zero), binding(&[9], &row)];
    let plan = plan_sparsity_aware_network(&indices[..1], &zero_pair, limits).unwrap();
    assert_eq!(
        plan.support_estimates[0].joined_products,
        SparseJoinProductEstimate::ExactInputCount(0)
    );
    assert_eq!(plan.support_estimates[0].output_support_upper_bound, 0);
}

#[test]
fn planning_counts_large_matches_without_emitting_their_cartesian_product() {
    let entries = 160;
    let left = make(
        &[entries, 1],
        &(0..entries).map(|row| ([row, 0], 1)).collect::<Vec<_>>(),
    );
    let right = make(
        &[1, entries],
        &(0..entries)
            .map(|column| ([0, column], 1))
            .collect::<Vec<_>>(),
    );
    let inputs = [binding(&[0, 1], &left), binding(&[1, 2], &right)];
    let indices = [
        index(0, entries as u64),
        index(1, 1),
        index(2, entries as u64),
    ];
    let limits = SparsityAwarePlanningLimits {
        support: Limits {
            max_entries: entries,
            max_bytes: 32_768,
            max_work: 10_000,
            ..Limits::default()
        },
        ..Default::default()
    };
    let plan = plan_sparsity_aware_network(&indices, &inputs, limits).unwrap();
    assert_eq!(
        plan.support_estimates[0].joined_products,
        SparseJoinProductEstimate::ExactInputCount((entries as u128).pow(2))
    );
    assert!(plan.support_requested_bytes < 32_768);
    assert!(plan.support_work < 10_000);
    assert!(
        execute_sparse_network(
            &indices,
            &inputs,
            SparseNetworkOrder::Plan(&plan.plan),
            SparseNetworkLimits {
                execution: limits.support,
                ..Default::default()
            }
        )
        .is_err()
    );

    let exact = SparsityAwarePlanningLimits {
        support: Limits {
            max_bytes: plan.support_requested_bytes,
            max_work: plan.support_work,
            ..limits.support
        },
        ..limits
    };
    assert_eq!(
        plan_sparsity_aware_network(&indices, &inputs, exact).unwrap(),
        plan
    );
    for (limits, resource) in [
        (
            SparsityAwarePlanningLimits {
                support: Limits {
                    max_bytes: plan.support_requested_bytes - 1,
                    ..exact.support
                },
                ..exact
            },
            Resource::Bytes,
        ),
        (
            SparsityAwarePlanningLimits {
                support: Limits {
                    max_work: plan.support_work - 1,
                    ..exact.support
                },
                ..exact
            },
            Resource::Work,
        ),
        (
            SparsityAwarePlanningLimits {
                support: Limits {
                    max_entries: entries - 1,
                    ..exact.support
                },
                ..exact
            },
            Resource::Entries,
        ),
    ] {
        assert_eq!(
            plan_sparsity_aware_network(&indices, &inputs, limits),
            Err(PlanningError::Storage(TensorError::LimitExceeded(resource)))
        );
    }
    let tight = SparsityAwarePlanningLimits {
        topology: tensor_geometry::network_plan::NetworkPlanLimits {
            max_work: plan.plan.work_used - 1,
            ..limits.topology
        },
        ..limits
    };
    assert!(matches!(
        plan_sparsity_aware_network(&indices, &inputs, tight),
        Err(PlanningError::Topology(NetworkPlanError::WorkLimit { .. }))
    ));
}

#[test]
fn bad_bindings_hyperedges_and_unrepresentable_sparse_shapes_are_rejected() {
    let limits = SparsityAwarePlanningLimits::default();
    let original = make(&[2], &[([0], 1)]);
    assert_eq!(
        plan_sparsity_aware_network(&[], &[binding(&[], &original)], limits),
        Err(PlanningError::AxisCountMismatch {
            tensor: 0,
            labels: 0,
            axes: 1
        })
    );
    assert_eq!(
        plan_sparsity_aware_network(&[index(1, 3)], &[binding(&[1], &original)], limits),
        Err(PlanningError::AxisExtentMismatch {
            tensor: 0,
            axis: 0,
            label: 1,
            expected: 3,
            actual: 2
        })
    );
    assert_eq!(
        plan_sparsity_aware_network(&[index(1, 2)], &[binding(&[1], &original); 3], limits),
        Err(PlanningError::Topology(NetworkPlanError::Hyperedge {
            label: 1
        }))
    );
    assert_eq!(
        plan_sparsity_aware_network(&[], &[], limits),
        Err(PlanningError::Topology(NetworkPlanError::EmptyNetwork))
    );

    let wide = 1usize << (usize::BITS / 2);
    let data = make(&[wide], &[([0], 1)]);
    let inputs = [binding(&[1], &data), binding(&[2], &data)];
    assert_eq!(
        plan_sparsity_aware_network(
            &[index(1, wide as u64), index(2, wide as u64)],
            &inputs,
            limits
        ),
        Err(PlanningError::AmbientShapeOverflow {
            step: 0,
            pair: NetworkPair { left: 0, right: 1 },
            entries: (wide as u128).pow(2),
        }),
    );
}
