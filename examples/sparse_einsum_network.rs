//! Execute text-defined sparse contraction without allocating ambient matrices.
use tensor_geometry::{
    einsum::{EinsumNetwork, EinsumParseLimits},
    explicit::{Limits, SparseTensor},
    network_execute::{SparseNetworkLimits, SparseNetworkOrder},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let side = 1usize << (usize::BITS / 2 - 2);
    let budget = Limits {
        max_order: 2,
        max_entries: 3,
        max_bytes: 4096,
        max_work: 1000,
    };
    let left = SparseTensor::new(&[side, side], &[([7, 5], 3), ([11, 19], -2)], budget)?;
    let right = SparseTensor::new(
        &[side, side],
        &[([5, 2], 4), ([19, 4], 5), ([6, 3], 9)],
        budget,
    )?;
    let network = EinsumNetwork::parse(
        "ij,jk->ki",
        &[left.shape().extents(), right.shape().extents()],
        EinsumParseLimits::default(),
    )?;
    let limits = SparseNetworkLimits {
        execution: budget,
        ..Default::default()
    };
    let plan = network.plan(limits.planning)?;
    let result =
        network.execute_sparse(&[&left, &right], SparseNetworkOrder::Plan(&plan), limits)?;

    assert_eq!(network.output_labels().collect::<String>(), "ki");
    assert_eq!(result.tensor.get(&[2, 7])?, 12);
    assert_eq!(result.tensor.get(&[4, 11])?, -10);
    assert_eq!(result.joined_products, 2);
    println!(
        "Axes {}: {} ambient entries, {} stored entries, {} actual matched products",
        network.output_labels().collect::<String>(),
        result.tensor.shape().volume(),
        result.tensor.entries().len(),
        result.joined_products,
    );
    Ok(())
}
