use std::collections::{BTreeMap, BTreeSet};

use tensor_geometry::network_plan::{
    NetworkCost, NetworkIndex, NetworkPair, NetworkPlan, NetworkPlanError, NetworkPlanLimits,
    NetworkWorkStage, plan_tensor_network, replay_tensor_network,
};

const fn pair(left: usize, right: usize) -> NetworkPair {
    NetworkPair { left, right }
}

fn indices(sizes: &[u64]) -> Vec<NetworkIndex> {
    sizes
        .iter()
        .enumerate()
        .map(|(label, &cardinality)| NetworkIndex { label, cardinality })
        .collect()
}

fn schedule(report: &NetworkPlan) -> Vec<NetworkPair> {
    report.steps.iter().map(|step| step.pair).collect()
}

#[test]
fn matrix_chain_reports_exact_arithmetic_for_two_orders() {
    let labels: &[&[usize]] = &[&[1, 0], &[2, 1], &[2, 3]];
    let sizes = indices(&[100, 2, 100, 2]);
    let limits = NetworkPlanLimits::default();
    let greedy = plan_tensor_network(&sizes, labels, limits).unwrap();
    assert_eq!(schedule(&greedy), [pair(1, 2), pair(0, 3)]);
    assert_eq!(greedy.output_labels, [0, 3]);
    assert_eq!(greedy.output_entries, 200);
    assert_eq!(
        greedy.cost,
        NetworkCost {
            multiplications: 800,
            additions: 596,
            peak_tensor_entries: 200,
        }
    );

    let naive = replay_tensor_network(&sizes, labels, &[pair(0, 1), pair(2, 3)], limits).unwrap();
    assert_eq!(naive.output_labels, greedy.output_labels);
    assert_eq!(
        naive.cost,
        NetworkCost {
            multiplications: 40_000,
            additions: 29_800,
            peak_tensor_entries: 10_000,
        }
    );
    let replayed = replay_tensor_network(&sizes, labels, &schedule(&greedy), limits).unwrap();
    assert_eq!(replayed.steps, greedy.steps);
    assert_eq!(replayed.cost, greedy.cost);
}

#[test]
fn a_smaller_intermediate_does_not_prove_fewer_operations() {
    let sizes = indices(&[3, 2, 3, 5]);
    let labels: &[&[usize]] = &[&[0, 1], &[1, 2], &[2, 3]];
    let limits = NetworkPlanLimits::default();
    let greedy = plan_tensor_network(&sizes, labels, limits).unwrap();
    let alternate =
        replay_tensor_network(&sizes, labels, &[pair(1, 2), pair(0, 3)], limits).unwrap();
    assert_eq!(greedy.steps[0].output_entries, 9);
    assert_eq!(alternate.steps[0].output_entries, 10);
    assert_eq!(greedy.cost.multiplications, 63);
    assert_eq!(alternate.cost.multiplications, 60);
}

#[test]
fn scalars_multiedges_ties_and_disconnected_components() {
    let limits = NetworkPlanLimits::default();
    let scalar = plan_tensor_network(&[], &[&[]], limits).unwrap();
    assert_eq!(scalar.output_entries, 1);
    assert_eq!(scalar.cost.peak_tensor_entries, 1);
    assert!(scalar.steps.is_empty());
    assert!(scalar.output_labels.is_empty());

    let unit_edge = plan_tensor_network(&indices(&[1]), &[&[], &[0], &[0]], limits).unwrap();
    assert_eq!(schedule(&unit_edge), [pair(1, 2), pair(0, 3)]);
    assert_eq!(unit_edge.cost.additions, 0);

    let ties = plan_tensor_network(&indices(&[2, 2]), &[&[0], &[1, 0], &[1]], limits).unwrap();
    assert_eq!(schedule(&ties)[0], pair(0, 1));

    let sizes = [
        NetworkIndex {
            label: 80,
            cardinality: 2,
        },
        NetworkIndex {
            label: 90,
            cardinality: 3,
        },
        NetworkIndex {
            label: 11,
            cardinality: 5,
        },
        NetworkIndex {
            label: 7,
            cardinality: 7,
        },
    ];
    let labels: &[&[usize]] = &[&[90, 80], &[80, 90], &[11], &[7]];
    let greedy = plan_tensor_network(&sizes, labels, limits).unwrap();
    assert_eq!(schedule(&greedy), [pair(0, 1), pair(2, 4), pair(3, 5)]);
    assert_eq!(greedy.output_labels, [7, 11]);
    assert_eq!(greedy.output_entries, 35);
    assert_eq!(greedy.steps[0].summed_entries, 6);
    assert_eq!(greedy.cost.multiplications, 46);
    assert_eq!(greedy.cost.additions, 5);
}

#[test]
fn invalid_topology_and_schedule_are_rejected() {
    let limits = NetworkPlanLimits::default();
    let sizes = indices(&[2, 3]);
    let check =
        |sizes: &[NetworkIndex], labels: &[&[usize]]| plan_tensor_network(sizes, labels, limits);
    assert_eq!(check(&[], &[]), Err(NetworkPlanError::EmptyNetwork));
    assert_eq!(
        check(&[sizes[0], sizes[0]], &[&[0]]),
        Err(NetworkPlanError::DuplicateIndex { label: 0 })
    );
    assert_eq!(
        check(&indices(&[0]), &[&[0]]),
        Err(NetworkPlanError::ZeroCardinality { label: 0 })
    );
    assert_eq!(
        check(&sizes, &[&[9]]),
        Err(NetworkPlanError::UnknownIndex {
            tensor: 0,
            label: 9
        })
    );
    assert_eq!(
        check(&sizes, &[&[0, 0]]),
        Err(NetworkPlanError::RepeatedIndexInTensor {
            tensor: 0,
            label: 0
        })
    );
    assert_eq!(
        check(&sizes, &[&[0], &[0], &[0, 1]]),
        Err(NetworkPlanError::Hyperedge { label: 0 })
    );
    assert_eq!(
        check(&sizes, &[&[0]]),
        Err(NetworkPlanError::UnusedIndex { label: 1 })
    );
    let labels: &[&[usize]] = &[&[0], &[0, 1], &[1]];
    let check = |steps: &[NetworkPair]| replay_tensor_network(&sizes, labels, steps, limits);
    assert_eq!(
        check(&[pair(0, 1)]),
        Err(NetworkPlanError::IncorrectStepCount {
            count: 1,
            expected: 2
        })
    );
    assert_eq!(
        check(&[pair(0, 0), pair(2, 3)]),
        Err(NetworkPlanError::InvalidPair {
            step: 0,
            pair: pair(0, 0)
        })
    );
    assert_eq!(
        check(&[pair(0, 1), pair(3, 1)]),
        Err(NetworkPlanError::InvalidPair {
            step: 1,
            pair: pair(3, 1)
        })
    );
    assert_eq!(
        check(&[pair(0, 3), pair(1, 2)]),
        Err(NetworkPlanError::InvalidPair {
            step: 0,
            pair: pair(0, 3)
        })
    );
}

#[test]
fn skips_overflowed_candidates_but_rejects_unrepresentable_counts() {
    let limits = NetworkPlanLimits::default();
    let max = u64::MAX;
    let sizes = indices(&[max, max, max]);
    assert_eq!(
        plan_tensor_network(&sizes, &[&[0, 1, 2]], limits),
        Err(NetworkPlanError::InputSizeOverflow { tensor: 0 })
    );

    let individually_small: &[&[usize]] = &[&[0, 1], &[1, 2]];
    let err = Err(NetworkPlanError::ContractionOverflow {
        step: 0,
        pair: pair(0, 1),
    });
    assert_eq!(plan_tensor_network(&sizes, individually_small, limits), err);
    assert_eq!(
        replay_tensor_network(&sizes, individually_small, &[pair(0, 1)], limits),
        err
    );

    // Every cross-component outer product exceeds u128, but the two
    // component contractions do not. Greedy should ignore bad alternatives.
    let disconnected: &[&[usize]] = &[&[0], &[0], &[1, 2], &[1, 2]];
    let greedy = plan_tensor_network(&sizes, disconnected, limits).unwrap();
    assert_eq!(schedule(&greedy)[..2], [pair(0, 1), pair(2, 3)]);
    assert_eq!(greedy.output_entries, 1);
    let max = u128::from(max);
    assert_eq!(greedy.cost.multiplications, max * max + max + 1);

    // Each connected contraction fits on its own, but the sum does not.
    let sizes = indices(&[u64::MAX; 4]);
    let labels: &[&[usize]] = &[&[0, 1], &[0, 1], &[2, 3], &[2, 3]];
    assert_eq!(
        plan_tensor_network(&sizes, labels, limits),
        Err(NetworkPlanError::ContractionOverflow {
            step: 1,
            pair: pair(2, 3)
        })
    );
}

#[test]
fn exact_budget_boundaries_and_phase_errors() {
    let sizes = indices(&[100, 2, 100, 2]);
    let labels: &[&[usize]] = &[&[0, 1], &[1, 2], &[2, 3]];
    let by_work = |max_work| NetworkPlanLimits {
        max_work,
        ..NetworkPlanLimits::default()
    };
    let greedy = plan_tensor_network(&sizes, labels, by_work(43)).unwrap();
    assert_eq!(greedy.work_used, 43);
    for (budget, stage) in [
        (12, NetworkWorkStage::ValidateInputs),
        (13, NetworkWorkStage::ProbeCandidates),
        (42, NetworkWorkStage::UpdateShape),
    ] {
        assert_eq!(
            plan_tensor_network(&sizes, labels, by_work(budget)),
            Err(NetworkPlanError::WorkLimit { stage })
        );
    }
    let schedule = schedule(&greedy);
    let replayed = replay_tensor_network(&sizes, labels, &schedule, by_work(33)).unwrap();
    assert_eq!(replayed.work_used, 33);
    assert_eq!(
        replay_tensor_network(&sizes, labels, &schedule, by_work(13)),
        Err(NetworkPlanError::WorkLimit {
            stage: NetworkWorkStage::ReplayStep
        })
    );
    let limits = NetworkPlanLimits {
        max_tensors: 2,
        ..by_work(100)
    };
    assert_eq!(
        plan_tensor_network(&sizes, labels, limits),
        Err(NetworkPlanError::TooManyTensors { count: 3, limit: 2 })
    );
    let limits = NetworkPlanLimits {
        max_indices: 3,
        ..by_work(100)
    };
    assert_eq!(
        plan_tensor_network(&sizes, labels, limits),
        Err(NetworkPlanError::TooManyIndices { count: 4, limit: 3 })
    );
}

// Independent oracle uses sets and multiplies the cardinalities in the union
// directly. It does not divide cached input sizes or select greedy candidates.
fn check_costs(sizes: &[NetworkIndex], tensors: &[&[usize]], report: &NetworkPlan) {
    let d: BTreeMap<_, _> = sizes
        .iter()
        .map(|i| (i.label, u128::from(i.cardinality)))
        .collect();
    let mut operands: BTreeMap<_, BTreeSet<_>> = tensors
        .iter()
        .enumerate()
        .map(|(id, labels)| (id, labels.iter().copied().collect()))
        .collect();
    let mut cost = NetworkCost {
        peak_tensor_entries: operands
            .values()
            .map(|s| s.iter().map(|i| d[i]).product())
            .max()
            .unwrap(),
        ..NetworkCost::default()
    };
    for (i, step) in report.steps.iter().enumerate() {
        let a = operands.remove(&step.pair.left).unwrap();
        let b = operands.remove(&step.pair.right).unwrap();
        let result: BTreeSet<_> = a.symmetric_difference(&b).copied().collect();
        let mult: u128 = a.union(&b).map(|i| d[i]).product();
        let out: u128 = result.iter().map(|i| d[i]).product();
        let summed: u128 = a.intersection(&b).map(|i| d[i]).product();
        assert_eq!(step.result_id, tensors.len() + i);
        assert_eq!(step.multiplications, mult);
        assert_eq!(step.additions, mult - out);
        assert_eq!(step.output_entries, out);
        assert_eq!(step.summed_entries, summed);
        cost.multiplications += mult;
        cost.additions += mult - out;
        cost.peak_tensor_entries = cost.peak_tensor_entries.max(out);
        operands.insert(step.result_id, result);
    }
    assert_eq!(operands.len(), 1);
    let output: Vec<_> = operands.into_values().next().unwrap().into_iter().collect();
    assert_eq!(report.output_entries, output.iter().map(|i| d[i]).product());
    assert_eq!(report.output_labels, output);
    assert_eq!(report.cost, cost);
}

fn enumerate_orders(
    live: &[usize],
    prefix: &mut Vec<NetworkPair>,
    next: usize,
    test: &mut impl FnMut(&[NetworkPair]),
) {
    if live.len() == 1 {
        test(prefix);
        return;
    }
    for (i, &left) in live.iter().enumerate() {
        for &right in &live[i + 1..] {
            let mut remains: Vec<_> = live
                .iter()
                .copied()
                .filter(|&v| v != left && v != right)
                .collect();
            remains.push(next);
            prefix.push(pair(left, right));
            enumerate_orders(&remains, prefix, next + 1, test);
            prefix.pop();
        }
    }
}

#[test]
fn independent_oracle_checks_generated_networks_and_all_small_orders() {
    let limits = NetworkPlanLimits::default();
    let mut state = 0x38477ced10ca93f1u64;
    let mut random = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        state >> 32
    };
    let mut exhaustive_count = 0;
    for sample in 0..96 {
        let n = 2 + sample % 4;
        let mut tensors = vec![Vec::new(); n];
        let mut sizes = Vec::new();
        let mut edge = |from: usize, to: Option<usize>, cardinality: u64| {
            let label = sizes.len() * 3 + 50;
            sizes.push(NetworkIndex { label, cardinality });
            tensors[from].push(label);
            if let Some(to) = to {
                tensors[to].push(label);
            }
        };
        for a in 0..n {
            if random() % 3 < 2 {
                edge(a, None, random() % 5 + 1);
            }
            for b in a + 1..n {
                for _ in 0..random() % 3 {
                    edge(a, Some(b), random() % 5 + 1);
                }
            }
        }
        let tensors: Vec<_> = tensors.iter().map(Vec::as_slice).collect();
        let greedy = plan_tensor_network(&sizes, &tensors, limits).unwrap();
        check_costs(&sizes, &tensors, &greedy);
        assert_eq!(
            greedy,
            plan_tensor_network(&sizes, &tensors, limits).unwrap()
        );
        if sample < 16 {
            enumerate_orders(
                &(0..n).collect::<Vec<_>>(),
                &mut Vec::new(),
                n,
                &mut |order| {
                    exhaustive_count += 1;
                    let report = replay_tensor_network(&sizes, &tensors, order, limits).unwrap();
                    check_costs(&sizes, &tensors, &report);
                },
            );
        }
    }
    assert_eq!(exhaustive_count, 4 * (1 + 3 + 18 + 180));
}
