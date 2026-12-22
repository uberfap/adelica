//! Feed an exact inverse and a solver result into a prime-field tensor network.

use tensor_geometry::{
    einsum::{EinsumNetwork, EinsumParseLimits},
    explicit::{
        DenseTensor, Limits, PrimeField, PrimeLinearSystem, prime_tensor::PrimeDenseTensor,
    },
    network_execute::{
        DenseNetworkLimits, DenseNetworkOrder, SparseNetworkLimits, SparseNetworkOrder,
    },
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = Limits::default();
    let field = PrimeField::new(18_446_744_073_709_551_557)?;
    let signed = DenseTensor::new(&[2, 2], &[1, 1, 0, 1], limits)?;
    let matrix = signed.flatten(&[true, false], limits)?;
    let inverse = matrix.inverse_prime(field, limits)?;
    assert_eq!(inverse.entries(), &[1, field.modulus() - 1, 0, 1]);

    let left = PrimeDenseTensor::from_signed(field, &signed, limits)?;
    let right = PrimeDenseTensor::new(
        inverse.field(),
        &[inverse.order(); 2],
        inverse.entries(),
        limits,
    )?;
    let notation = EinsumNetwork::parse(
        "ij,jk->ik",
        &[&[2, 2], &[2, 2]],
        EinsumParseLimits::default(),
    )?;
    let result = notation.execute_prime_dense(
        &[&left, &right],
        DenseNetworkOrder::Greedy,
        DenseNetworkLimits::default(),
    )?;
    assert_eq!(result.tensor.entries(), &[1, 0, 0, 1]);
    let sparse_left = left.to_sparse(limits)?;
    let sparse_right = right.to_sparse(limits)?;
    let sparse = notation.execute_prime_sparse(
        &[&sparse_left, &sparse_right],
        SparseNetworkOrder::Greedy,
        SparseNetworkLimits::default(),
    )?;
    assert_eq!(sparse.tensor.entries(), &[(0, 1), (3, 1)]);

    let PrimeLinearSystem::Consistent(solution) = matrix.solve_prime(&[0, 1], field, limits)?
    else {
        return Err(std::io::Error::other("the example matrix is invertible").into());
    };
    let vector = PrimeDenseTensor::new(solution.field(), &[2], solution.particular(), limits)?;
    let check = EinsumNetwork::parse("ij,j->i", &[&[2, 2], &[2]], EinsumParseLimits::default())?;
    let applied = check.execute_prime_dense(
        &[&left, &vector],
        DenseNetworkOrder::Greedy,
        DenseNetworkLimits::default(),
    )?;
    assert_eq!(applied.tensor.entries(), &[0, 1]);

    println!(
        "Verified dense and sparse inverse identities over F_{}.",
        field.modulus()
    );
    println!("Verified the original right-hand side from an exact solver residue vector.");
    Ok(())
}
