//! Reuse a rational inverse and solver result directly in tensor contractions.

use tensor_geometry::{
    einsum::{EinsumNetwork, EinsumParseLimits},
    explicit::{
        DenseTensor, Field, Limits, LinearSystem, LinearValue, rational_tensor::RationalDenseTensor,
    },
    network_execute::{
        DenseNetworkLimits, DenseNetworkOrder, SparseNetworkLimits, SparseNetworkOrder,
    },
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = Limits::default();
    let signed = DenseTensor::new(&[2, 2], &[2, 1, 1, 2], limits)?;
    let matrix = signed.flatten(&[true, false], limits)?;
    let inverse = matrix.inverse(Field::Rational, limits)?;
    let q = |n, d| LinearValue::from_ratio(n, d).unwrap();
    assert_eq!(inverse.entries(), &[q(2, 3), q(-1, 3), q(-1, 3), q(2, 3)]);

    let left = RationalDenseTensor::from_signed(&signed, limits)?;
    let right = RationalDenseTensor::new(&[inverse.order(); 2], inverse.entries(), limits)?;
    let notation = EinsumNetwork::parse(
        "ij,jk->ik",
        &[&[2, 2], &[2, 2]],
        EinsumParseLimits::default(),
    )?;
    let result = notation.execute_rational_dense(
        &[&left, &right],
        DenseNetworkOrder::Greedy,
        DenseNetworkLimits::default(),
    )?;
    assert_eq!(
        result.tensor.entries(),
        &[q(1, 1), q(0, 1), q(0, 1), q(1, 1)]
    );
    let sparse_left = left.to_sparse(limits)?;
    let sparse_right = right.to_sparse(limits)?;
    let sparse = notation.execute_rational_sparse(
        &[&sparse_left, &sparse_right],
        SparseNetworkOrder::Greedy,
        SparseNetworkLimits::default(),
    )?;
    assert_eq!(sparse.tensor.entries(), &[(0, q(1, 1)), (3, q(1, 1))]);

    let LinearSystem::Consistent(solution) = matrix.solve(&[1, 0], Field::Rational, limits)? else {
        return Err(std::io::Error::other("the example matrix is invertible").into());
    };
    let vector = RationalDenseTensor::new(&[2], solution.particular(), limits)?;
    assert_eq!(vector.entries(), &[q(2, 3), q(-1, 3)]);
    let check = EinsumNetwork::parse("ij,j->i", &[&[2, 2], &[2]], EinsumParseLimits::default())?;
    let rhs = check.execute_rational_dense(
        &[&left, &vector],
        DenseNetworkOrder::Greedy,
        DenseNetworkLimits::default(),
    )?;
    assert_eq!(rhs.tensor.entries(), &[q(1, 1), q(0, 1)]);
    println!("Verified a rational inverse with dense and sparse identity contractions.");
    println!("Replayed the rational solution (2/3, -1/3) against its original right-hand side.");
    Ok(())
}
