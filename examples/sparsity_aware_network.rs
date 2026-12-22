//! Compare actual sparse work for two planners on reproducible matrix chains.
use tensor_geometry::{
    explicit::{Limits, SparseTensor},
    network_execute::{
        LabeledSparseTensor, SparseNetworkLimits, SparseNetworkOrder, execute_sparse_network,
    },
    network_plan::{
        NetworkIndex, NetworkPlan, SparsityAwarePlanningLimits, plan_sparsity_aware_network,
        plan_tensor_network,
    },
};

fn random(state: &mut u32) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    *state
}

fn matrix(
    rows: usize,
    columns: usize,
    density: u32,
    random_state: &mut u32,
) -> Result<SparseTensor, Box<dyn std::error::Error>> {
    let mut entries = Vec::new();
    for row in 0..rows {
        for column in 0..columns {
            if random(random_state) % 100 < density {
                let value = i64::from(random(random_state) % 7) - 3;
                if value != 0 {
                    entries.push(([row, column], value));
                }
            }
        }
    }
    Ok(SparseTensor::new(
        &[rows, columns],
        &entries,
        Limits::default(),
    )?)
}

// Re-materialize the checked steps using the existing sparse kernel to
// measure peak stored entries of a single tensor. This is not a timing
// benchmark or a measurement of simultaneously resident memory.
fn observed_peak(
    tensors: &[SparseTensor],
    axes: &[&[usize]],
    plan: &NetworkPlan,
) -> Result<usize, Box<dyn std::error::Error>> {
    let mut peak = tensors
        .iter()
        .map(|tensor| tensor.entries().len())
        .max()
        .unwrap_or(0);
    let mut computed = Vec::new();
    let mut live_labels = axes
        .iter()
        .map(|labels| labels.to_vec())
        .collect::<Vec<_>>();
    for step in &plan.steps {
        let left = step.pair.left;
        let right = step.pair.right;
        let operands = |id| {
            if id < tensors.len() {
                &tensors[id]
            } else {
                &computed[id - tensors.len()]
            }
        };
        let left_labels = &live_labels[left];
        let right_labels = &live_labels[right];
        let paired = left_labels
            .iter()
            .enumerate()
            .filter_map(|(i, label)| {
                right_labels
                    .iter()
                    .position(|other| other == label)
                    .map(|j| (i, j))
            })
            .collect::<Vec<_>>();
        let output = operands(left).contract(operands(right), &paired, Limits::default())?;
        let labels = left_labels
            .iter()
            .filter(|label| !right_labels.contains(label))
            .chain(
                right_labels
                    .iter()
                    .filter(|label| !left_labels.contains(label)),
            )
            .copied()
            .collect();
        peak = peak.max(output.entries().len());
        assert_eq!(live_labels.len(), step.result_id);
        computed.push(output);
        live_labels.push(labels);
    }
    Ok(peak)
}

#[derive(Default)]
struct Totals {
    matched_products: usize,
    maximum_single_support: usize,
    output_entries: usize,
}

impl Totals {
    fn record(&mut self, matched: usize, peak: usize, output: usize) {
        self.matched_products += matched;
        self.maximum_single_support = self.maximum_single_support.max(peak);
        self.output_entries += output;
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const CASES: usize = 96;
    let mut random_state = 0x94f8_120d;
    let limits = SparsityAwarePlanningLimits::default();
    let axes: &[&[usize]] = &[&[0, 1], &[1, 2], &[2, 3]];
    let mut dimension_totals = Totals::default();
    let mut support_totals = Totals::default();
    let (mut fewer, mut equal, mut more) = (0, 0, 0);
    for case in 0..CASES {
        let shape = [6 + case % 6, 3 + case % 5, 4 + case % 7, 2 + case % 8];
        let tensors = [
            matrix(
                shape[0],
                shape[1],
                12 + (case % 4) as u32 * 15,
                &mut random_state,
            )?,
            matrix(
                shape[1],
                shape[2],
                10 + (case % 5) as u32 * 9,
                &mut random_state,
            )?,
            matrix(
                shape[2],
                shape[3],
                8 + (case % 7) as u32 * 10,
                &mut random_state,
            )?,
        ];
        let indices = shape
            .into_iter()
            .enumerate()
            .map(|(label, dimension)| NetworkIndex {
                label,
                cardinality: dimension as u64,
            })
            .collect::<Vec<_>>();
        let inputs = axes
            .iter()
            .zip(&tensors)
            .map(|(&labels, tensor)| LabeledSparseTensor { labels, tensor })
            .collect::<Vec<_>>();
        let dimension_plan = plan_tensor_network(&indices, axes, limits.topology)?;
        let support_plan = plan_sparsity_aware_network(&indices, &inputs, limits)?;
        let execute = |plan| {
            execute_sparse_network(
                &indices,
                &inputs,
                SparseNetworkOrder::Plan(plan),
                SparseNetworkLimits::default(),
            )
        };
        let dimension = execute(&dimension_plan)?;
        let support = execute(&support_plan.plan)?;
        assert_eq!(support.tensor, dimension.tensor);
        match support.joined_products.cmp(&dimension.joined_products) {
            std::cmp::Ordering::Less => fewer += 1,
            std::cmp::Ordering::Equal => equal += 1,
            std::cmp::Ordering::Greater => more += 1,
        }
        dimension_totals.record(
            dimension.joined_products,
            observed_peak(&tensors, axes, &dimension_plan)?,
            dimension.tensor.entries().len(),
        );
        support_totals.record(
            support.joined_products,
            observed_peak(&tensors, axes, &support_plan.plan)?,
            support.tensor.entries().len(),
        );
    }
    println!("Seeded signed sparse matrix chains: {CASES}");
    for (name, totals) in [("dimension", dimension_totals), ("support", support_totals)] {
        println!(
            "{name}: {} matched products, {} peak stored entries in a single tensor, {} output stored entries",
            totals.matched_products, totals.maximum_single_support, totals.output_entries,
        );
    }
    println!("Support order: fewer products in {fewer}, equal in {equal}, more in {more}");
    Ok(())
}
