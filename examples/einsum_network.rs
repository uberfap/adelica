//! Use explicit einsum notation with the checked dense tensor-network tools.
use tensor_geometry::{
    einsum::{EinsumNetwork, EinsumParseLimits},
    explicit::{DenseTensor, Limits},
    network_execute::{DenseNetworkLimits, DenseNetworkOrder},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let parse = EinsumParseLimits::default();
    let execute = DenseNetworkLimits::default();
    let storage = Limits::default();

    let a = DenseTensor::new(&[2, 3], &[1, 2, 3, 4, 5, 6], storage)?;
    let b = DenseTensor::new(
        &[3, 4],
        &[7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18],
        storage,
    )?;
    let multiply = EinsumNetwork::parse(
        "ij,jk->ki",
        &[a.shape().extents(), b.shape().extents()],
        parse,
    )?;
    let plan = multiply.plan(execute.planning)?;
    let product = multiply.execute(&[&a, &b], DenseNetworkOrder::Plan(&plan), execute)?;
    assert_eq!(product.tensor.shape().extents(), &[4, 2]);
    assert_eq!(
        product.tensor.entries(),
        &[74, 173, 80, 188, 86, 203, 92, 218]
    );
    println!(
        "Transposed product {:?}: {:?}",
        product.tensor.shape().extents(),
        product.tensor.entries()
    );

    let x = DenseTensor::new(&[3], &[2, -1, 4], storage)?;
    let y = DenseTensor::new(&[3], &[-3, 5, 2], storage)?;
    let dot = EinsumNetwork::parse("i,i->", &[&[3], &[3]], parse)?;
    let result = dot.execute(&[&x, &y], DenseNetworkOrder::Greedy, execute)?;
    assert_eq!(result.tensor.entries(), &[-3]);
    println!("Inner product: {}", result.tensor.entries()[0]);
    Ok(())
}
