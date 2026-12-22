//! Execute a sparse rank-two network without allocating its ambient matrices.
use tensor_geometry::explicit::{Limits, SparseTensor};
use tensor_geometry::network_execute::{
    LabeledSparseTensor, SparseNetworkLimits, SparseNetworkOrder, execute_sparse_network,
};
use tensor_geometry::network_plan::NetworkIndex;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let n = 1usize << (usize::BITS / 2 - 2);
    let budget = Limits {
        max_order: 2,
        max_entries: 3,
        max_bytes: 4096,
        max_work: 1000,
    };
    let left = SparseTensor::new(&[n, n], &[([7, 5], 3), ([11, 19], -2)], budget)?;
    let right = SparseTensor::new(&[n, n], &[([5, 2], 4), ([19, 4], 5), ([6, 3], 9)], budget)?;
    let indices = [1, 3, 99].map(|label| NetworkIndex {
        label,
        cardinality: n as u64,
    });
    let axes = [
        LabeledSparseTensor {
            labels: &[99, 3],
            tensor: &left,
        },
        LabeledSparseTensor {
            labels: &[3, 1],
            tensor: &right,
        },
    ];
    let result = execute_sparse_network(
        &indices,
        &axes,
        SparseNetworkOrder::Greedy,
        SparseNetworkLimits {
            execution: budget,
            ..SparseNetworkLimits::default()
        },
    )?;
    assert_eq!(result.plan.output_labels, [1, 99]);
    assert_eq!(result.tensor.get(&[2, 7])?, 12);
    assert_eq!(result.tensor.get(&[4, 11])?, -10);
    assert_eq!(result.joined_products, 2);
    println!(
        "{} ambient entries, {} stored; {} actual joined products vs. {} theoretical dense multiplications",
        result.tensor.shape().volume(),
        result.tensor.entries().len(),
        result.joined_products,
        result.plan.cost.multiplications
    );
    Ok(())
}
