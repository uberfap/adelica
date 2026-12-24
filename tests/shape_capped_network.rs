use std::collections::BTreeMap;

use tensor_geometry::{
    explicit::{Error as TensorError, Limits, Resource, SparseTensor},
    network_execute::{
        LabeledSparseTensor, SparseNetworkLimits, SparseNetworkOrder, execute_sparse_network,
    },
    network_plan::{
        NetworkIndex, NetworkPlanError, SparseJoinProductEstimate, SparsityAwareNetworkPlan,
        SparsityAwarePlanningError as PlanningError, SparsityAwarePlanningLimits,
        plan_sparsity_aware_network, plan_sparsity_aware_network_with_shape_cap,
        plan_tensor_network, replay_tensor_network,
    },
};

type Entries = BTreeMap<Vec<usize>, i64>;

struct Table {
    labels: Vec<usize>,
    values: Entries,
}

struct Fixture {
    indices: Vec<NetworkIndex>,
    tables: Vec<Table>,
}

fn table(labels: &[usize], entries: &[(impl AsRef<[usize]>, i64)]) -> Table {
    Table {
        labels: labels.to_vec(),
        values: entries
            .iter()
            .filter(|(_, v)| *v != 0)
            .map(|(coordinates, value)| (coordinates.as_ref().to_vec(), *value))
            .collect(),
    }
}

fn indices(dimensions: &[(usize, u64)]) -> Vec<NetworkIndex> {
    dimensions
        .iter()
        .map(|&(label, cardinality)| NetworkIndex { label, cardinality })
        .collect()
}

fn coordinates(shape: &[usize], mut offset: usize) -> Vec<usize> {
    let mut result = vec![0; shape.len()];
    for (axis, &n) in shape.iter().enumerate().rev() {
        result[axis] = offset % n;
        offset /= n;
    }
    result
}

impl Fixture {
    fn shape(&self, labels: &[usize]) -> Vec<usize> {
        labels
            .iter()
            .map(|label| {
                self.indices
                    .iter()
                    .find(|index| index.label == *label)
                    .unwrap()
                    .cardinality as usize
            })
            .collect()
    }

    fn tensor(&self, table: &Table) -> SparseTensor {
        let entries: Vec<_> = table.values.iter().map(|(c, &v)| (c, v)).collect();
        SparseTensor::new(&self.shape(&table.labels), &entries, Limits::default()).unwrap()
    }

    // Independent global sum over all label assignments; no pair sequence,
    // support estimates, original planner, or tensor arithmetic involved.
    fn global_sum(&self) -> Table {
        let mut open: Vec<_> = self
            .indices
            .iter()
            .filter(|index| {
                self.tables
                    .iter()
                    .filter(|t| t.labels.contains(&index.label))
                    .count()
                    == 1
            })
            .map(|i| i.label)
            .collect();
        open.sort_unstable();
        let all: Vec<_> = self.indices.iter().map(|i| i.label).collect();
        let positions: BTreeMap<_, _> = all
            .iter()
            .enumerate()
            .map(|(i, &label)| (label, i))
            .collect();
        let shape = self.shape(&all);
        let mut values = Entries::new();
        for offset in 0..shape.iter().product() {
            let assignment = coordinates(&shape, offset);
            let projected = |labels: &[usize]| -> Vec<_> {
                labels.iter().map(|l| assignment[positions[l]]).collect()
            };
            let value: i64 = self
                .tables
                .iter()
                .map(|t| t.values.get(&projected(&t.labels)).copied().unwrap_or(0))
                .product();
            *values.entry(projected(&open)).or_default() += value;
        }
        values.retain(|_, v| *v != 0);
        Table {
            labels: open,
            values,
        }
    }

    // Independently enumerate matching coordinate tuples per reported step.
    // Output axes sorted by label, regardless of either operand's order.
    fn check_estimates(&self, report: &SparsityAwareNetworkPlan) -> usize {
        let mut live: BTreeMap<_, _> = self
            .tables
            .iter()
            .enumerate()
            .map(|(i, t)| {
                (
                    i,
                    Table {
                        labels: t.labels.clone(),
                        values: t.values.clone(),
                    },
                )
            })
            .collect();
        assert_eq!(report.plan.steps.len(), report.support_estimates.len());
        let mut total = 0;
        for (step, estimate) in report.plan.steps.iter().zip(&report.support_estimates) {
            let a = live.remove(&step.pair.left).unwrap();
            let b = live.remove(&step.pair.right).unwrap();
            let mut labels: Vec<_> = a
                .labels
                .iter()
                .filter(|l| !b.labels.contains(l))
                .chain(b.labels.iter().filter(|l| !a.labels.contains(l)))
                .copied()
                .collect();
            labels.sort_unstable();
            let mut values = Entries::new();
            let mut matches = 0;
            for (ac, av) in &a.values {
                for (bc, bv) in &b.values {
                    let agrees = a.labels.iter().enumerate().all(|(i, label)| {
                        b.labels
                            .iter()
                            .position(|l| l == label)
                            .is_none_or(|j| ac[i] == bc[j])
                    });
                    if agrees {
                        matches += 1;
                        let combined = labels
                            .iter()
                            .map(|label| {
                                a.labels.iter().position(|l| l == label).map_or_else(
                                    || bc[b.labels.iter().position(|l| l == label).unwrap()],
                                    |i| ac[i],
                                )
                            })
                            .collect();
                        *values.entry(combined).or_default() += av * bv;
                    }
                }
            }
            values.retain(|_, v| *v != 0);
            match estimate.joined_products {
                SparseJoinProductEstimate::ExactInputCount(count) => {
                    assert_eq!(matches as u128, count)
                }
                SparseJoinProductEstimate::UpperBound(count) => assert!(matches as u128 <= count),
            }
            assert!(values.len() as u128 <= estimate.output_support_upper_bound);
            total += matches;
            live.insert(step.result_id, Table { labels, values });
        }
        let (_, mut final_table) = live.pop_first().unwrap();
        assert!(live.is_empty());
        // Single-operand networks are permuted only by the executor.
        if report.plan.steps.is_empty() {
            let old_labels = final_table.labels.clone();
            final_table.labels.sort_unstable();
            final_table.values = final_table
                .values
                .into_iter()
                .map(|(coordinates, value)| {
                    let canonical = final_table
                        .labels
                        .iter()
                        .map(|label| {
                            coordinates[old_labels.iter().position(|old| old == label).unwrap()]
                        })
                        .collect();
                    (canonical, value)
                })
                .collect();
        }
        let global = self.global_sum();
        assert_eq!(final_table.labels, global.labels);
        assert_eq!(final_table.values, global.values);
        total
    }

    fn compare(&self, name: &str, print: bool) -> (usize, usize, usize, Option<usize>) {
        let tensors: Vec<_> = self.tables.iter().map(|t| self.tensor(t)).collect();
        let labels: Vec<_> = self.tables.iter().map(|t| t.labels.as_slice()).collect();
        let bindings: Vec<_> = labels
            .iter()
            .zip(&tensors)
            .map(|(&labels, tensor)| LabeledSparseTensor { labels, tensor })
            .collect();
        let limits = SparsityAwarePlanningLimits::default();
        let execution_limits = SparseNetworkLimits::default();
        let global = self.tensor(&self.global_sum());
        let dimension = plan_tensor_network(&self.indices, &labels, limits.topology).unwrap();
        let legacy = plan_sparsity_aware_network(&self.indices, &bindings, limits).unwrap();
        let private =
            plan_sparsity_aware_network_with_shape_cap(&self.indices, &bindings, u128::MAX, limits)
                .unwrap();
        let cap = dimension.cost.peak_tensor_entries;
        let capped =
            plan_sparsity_aware_network_with_shape_cap(&self.indices, &bindings, cap, limits);
        let execute = |route: &str, plan, estimate: Option<&SparsityAwareNetworkPlan>| {
            let observed = execute_sparse_network(
                &self.indices,
                &bindings,
                SparseNetworkOrder::Plan(plan),
                execution_limits,
            )
            .unwrap();
            assert_eq!(observed.tensor, global);
            if let Some(report) = estimate {
                let schedule: Vec<_> = report.plan.steps.iter().map(|s| s.pair).collect();
                let replay =
                    replay_tensor_network(&self.indices, &labels, &schedule, limits.topology)
                        .unwrap();
                assert_eq!(replay.steps, report.plan.steps);
                assert_eq!(replay.cost, report.plan.cost);
                assert_eq!(observed.joined_products, self.check_estimates(report));
                if route != "support" {
                    for (estimate, step) in report.support_estimates.iter().zip(&report.plan.steps)
                    {
                        assert!(estimate.joined_products.upper_bound() <= step.multiplications);
                    }
                }
            }
            if print {
                println!(
                    "{name}\t{route}\t{}\t{}\t{}\t{}",
                    observed.joined_products,
                    observed.execution_work,
                    observed.requested_bytes,
                    observed.plan.cost.peak_tensor_entries
                );
            }
            observed.joined_products
        };
        let d = execute("dimension", &dimension, None);
        let l = execute("support", &legacy.plan, Some(&legacy));
        let p = execute("private_axes", &private.plan, Some(&private));
        let c = match capped {
            Ok(report) => {
                assert!(report.plan.cost.peak_tensor_entries <= cap);
                assert_eq!(
                    report,
                    plan_sparsity_aware_network_with_shape_cap(
                        &self.indices,
                        &bindings,
                        cap,
                        limits
                    )
                    .unwrap()
                );
                Some(execute("shape_capped", &report.plan, Some(&report)))
            }
            Err(PlanningError::ShapeCapExhausted { .. }) => {
                if print {
                    println!("{name}\tshape_capped\tgreedy cap exhausted");
                }
                None
            }
            Err(other) => panic!("unexpected capped error: {other:?}"),
        };
        (d, l, p, c)
    }
}

#[test]
fn representative_sparse_dense_cancellation_and_disconnected_networks() {
    // Includes contrasting workloads from the original support planner tests.
    let dense: Vec<_> = (0..4)
        .flat_map(|i| (0..4).map(move |j| ([i, j], 1)))
        .collect();
    let empty_join = Fixture {
        indices: indices(&[(0, 4), (1, 4), (2, 4), (3, 4)]),
        tables: vec![
            table(&[0, 1], &dense),
            table(
                &[1, 2],
                &[([0, 0], 1), ([1, 0], 1), ([2, 0], 1), ([3, 0], 1)],
            ),
            table(&[2, 3], &[([1, 0], 1)]),
        ],
    };
    let cancellation = Fixture {
        indices: indices(&[(0, 16), (1, 1), (2, 2), (3, 4)]),
        tables: vec![
            table(&[0, 1], &[([0, 0], 1), ([1, 0], 1)]),
            table(&[1, 2], &[([0, 0], 1), ([0, 1], 1)]),
            table(
                &[2, 3],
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
            ),
        ],
    };
    let dense_chain = Fixture {
        indices: indices(&[(10, 4), (11, 4), (12, 4), (13, 4)]),
        tables: vec![
            table(&[10, 11], &dense),
            table(&[11, 12], &dense),
            table(&[13, 12], &dense),
        ],
    };
    let disconnected = Fixture {
        indices: indices(&[(10, 3), (8, 2), (22, 2)]),
        tables: vec![
            table(&[10, 8], &[([1, 0], 2), ([2, 0], -1)]),
            table(&[8], &[([0], 3), ([1], -2)]),
            table(&[22], &[([1], 5)]),
            table(&[], &[(Vec::<usize>::new(), -1)]),
        ],
    };
    assert_eq!(empty_join.compare("empty_join", true), (16, 0, 0, Some(0)));
    let cancel = cancellation.compare("cancellation", true);
    assert_eq!((cancel.0, cancel.1), (8, 20));
    dense_chain.compare("dense_chain", true);
    disconnected.compare("disconnected", true);
}

#[test]
fn independent_seeded_network_oracles_include_multiple_shared_labels_and_zero() {
    // A fixed small corpus: chains, cycles with two shared labels, a branch,
    // scalars and disconnected components. Vary extents and signed support.
    let layouts: &[&[&[usize]]] = &[
        &[&[10, 8], &[8, 22], &[57, 22]],
        &[&[4, 10, 8], &[8, 4, 22], &[22, 33], &[10, 57, 33]],
        &[&[8, 10, 22], &[10, 3], &[22, 4], &[8, 57], &[]],
        &[&[10, 8], &[8, 10], &[22], &[]],
        &[&[22, 4]],
    ];
    let mut random = 0xc162_f53a_u32;
    let mut next = || {
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        random
    };
    let mut successes = 0;
    for layout in layouts {
        let mut all: Vec<_> = layout
            .iter()
            .flat_map(|labels| labels.iter().copied())
            .collect();
        all.sort_unstable();
        all.dedup();
        for _ in 0..32 {
            let dimensions: Vec<_> = all
                .iter()
                .map(|&label| (label, 1 + u64::from(next() % 3)))
                .collect();
            let mut fixture = Fixture {
                indices: indices(&dimensions),
                tables: Vec::new(),
            };
            for &labels in *layout {
                let shape = fixture.shape(labels);
                let mut values = Entries::new();
                for offset in 0..shape.iter().product() {
                    let value = i64::from(next() % 5) - 2;
                    if value != 0 {
                        values.insert(coordinates(&shape, offset), value);
                    }
                }
                fixture.tables.push(Table {
                    labels: labels.to_vec(),
                    values,
                });
            }
            successes += usize::from(fixture.compare("seeded", false).3.is_some());
        }
    }
    assert!(
        successes > 100,
        "capped route rarely admitted the small fixtures"
    );
    println!(
        "160 independent full-assignment networks and per-step support checks; {successes} capped successes"
    );
}

#[test]
fn exact_caps_and_budget_boundaries_and_malformed_bindings() {
    let a = SparseTensor::new(&[2], &[([0], 1)], Limits::default()).unwrap();
    let inputs = [
        LabeledSparseTensor {
            labels: &[1],
            tensor: &a,
        },
        LabeledSparseTensor {
            labels: &[9],
            tensor: &a,
        },
    ];
    let dims = indices(&[(1, 2), (9, 2)]);
    let limits = SparsityAwarePlanningLimits::default();
    let plan =
        |cap, limits| plan_sparsity_aware_network_with_shape_cap(&dims, &inputs, cap, limits);
    assert_eq!(
        plan(1, limits),
        Err(PlanningError::InputShapeCap {
            tensor: 0,
            entries: 2,
            limit: 1
        })
    );
    assert_eq!(
        plan(3, limits),
        Err(PlanningError::ShapeCapExhausted { step: 0, limit: 3 })
    );
    let admitted = plan(4, limits).unwrap();
    assert_eq!(admitted.plan.cost.peak_tensor_entries, 4);
    let exact = SparsityAwarePlanningLimits {
        support: Limits {
            max_bytes: admitted.support_requested_bytes,
            max_work: admitted.support_work,
            ..limits.support
        },
        ..limits
    };
    assert_eq!(plan(4, exact).unwrap(), admitted);
    assert_eq!(
        plan(
            4,
            SparsityAwarePlanningLimits {
                support: Limits {
                    max_bytes: exact.support.max_bytes - 1,
                    ..exact.support
                },
                ..exact
            }
        ),
        Err(PlanningError::Storage(TensorError::LimitExceeded(
            Resource::Bytes
        )))
    );
    assert_eq!(
        plan(
            4,
            SparsityAwarePlanningLimits {
                support: Limits {
                    max_work: exact.support.max_work - 1,
                    ..exact.support
                },
                ..exact
            }
        ),
        Err(PlanningError::Storage(TensorError::LimitExceeded(
            Resource::Work
        )))
    );
    assert!(matches!(
        plan(
            4,
            SparsityAwarePlanningLimits {
                topology: tensor_geometry::network_plan::NetworkPlanLimits {
                    max_work: admitted.plan.work_used - 1,
                    ..limits.topology
                },
                ..limits
            }
        ),
        Err(PlanningError::Topology(NetworkPlanError::WorkLimit { .. }))
    ));
    assert_eq!(
        plan_sparsity_aware_network_with_shape_cap(&indices(&[(1, 3), (9, 2)]), &inputs, 4, limits),
        Err(PlanningError::AxisExtentMismatch {
            tensor: 0,
            axis: 0,
            label: 1,
            expected: 3,
            actual: 2
        })
    );
    let scalar = SparseTensor::new(&[], &[(Vec::<usize>::new(), 2)], Limits::default()).unwrap();
    assert_eq!(
        plan_sparsity_aware_network_with_shape_cap(
            &[],
            &[LabeledSparseTensor {
                labels: &[],
                tensor: &scalar
            }],
            0,
            limits
        ),
        Err(PlanningError::InputShapeCap {
            tensor: 0,
            entries: 1,
            limit: 0
        })
    );
}
