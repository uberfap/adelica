//! Compare two exact cost estimates for a matrix chain without allocating matrices.
use tensor_geometry::network_plan::{
    NetworkIndex, NetworkPair, NetworkPlanLimits, plan_tensor_network, replay_tensor_network,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // A is 100 × 2, B is 2 × 100 and C is 100 × 2.
    let indices = [100, 2, 100, 2]
        .into_iter()
        .enumerate()
        .map(|(label, cardinality)| NetworkIndex { label, cardinality })
        .collect::<Vec<_>>();
    let tensors: &[&[usize]] = &[&[0, 1], &[1, 2], &[2, 3]];
    let limits = NetworkPlanLimits::default();
    let greedy = plan_tensor_network(&indices, tensors, limits)?;
    let left_to_right = replay_tensor_network(
        &indices,
        tensors,
        &[
            NetworkPair { left: 0, right: 1 },
            NetworkPair { left: 3, right: 2 },
        ],
        limits,
    )?;
    assert_eq!(greedy.output_labels, left_to_right.output_labels);
    assert_eq!(greedy.cost.multiplications, 800);
    assert_eq!(left_to_right.cost.multiplications, 40_000);
    for (name, plan) in [
        ("Greedy B×C first", greedy),
        ("Left-to-right A×B first", left_to_right),
    ] {
        println!(
            "{name}: {} multiplications, {} additions, peak single tensor {} entries",
            plan.cost.multiplications, plan.cost.additions, plan.cost.peak_tensor_entries
        );
    }
    Ok(())
}
