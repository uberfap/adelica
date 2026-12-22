//! Execute a labeled dense matrix-vector chain, then replay its saved plan.
use tensor_geometry::explicit::{DenseTensor, Limits};
use tensor_geometry::network_execute::{
    DenseNetworkLimits, DenseNetworkOrder, LabeledDenseTensor, execute_dense_network,
};
use tensor_geometry::network_plan::NetworkIndex;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = DenseNetworkLimits::default();
    let a = DenseTensor::new(&[2, 3], &[1, 2, 0, 0, -1, 3], Limits::default())?;
    let b = DenseTensor::new(&[3, 2], &[4, 0, 1, 5, 2, -1], Limits::default())?;
    let c = DenseTensor::new(&[2], &[2, -1], Limits::default())?;
    let declarations = [
        NetworkIndex {
            label: 2,
            cardinality: 2,
        },
        NetworkIndex {
            label: 4,
            cardinality: 3,
        },
        NetworkIndex {
            label: 8,
            cardinality: 2,
        },
    ];
    let inputs = [
        LabeledDenseTensor {
            labels: &[2, 4],
            tensor: &a,
        },
        LabeledDenseTensor {
            labels: &[4, 8],
            tensor: &b,
        },
        LabeledDenseTensor {
            labels: &[8],
            tensor: &c,
        },
    ];
    let execution =
        execute_dense_network(&declarations, &inputs, DenseNetworkOrder::Greedy, limits)?;
    let checked = execute_dense_network(
        &declarations,
        &inputs,
        DenseNetworkOrder::Plan(&execution.plan),
        limits,
    )?;
    assert_eq!(execution.tensor.entries(), &[2, 18]);
    assert_eq!(execution.tensor, checked.tensor);
    println!(
        "open labels {:?}, values {:?}, {} multiplications and {} additions",
        execution.plan.output_labels,
        execution.tensor.entries(),
        execution.plan.cost.multiplications,
        execution.plan.cost.additions
    );
    Ok(())
}
