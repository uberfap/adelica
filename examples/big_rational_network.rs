//! Non-densifying arbitrary-precision rational network execution and replay.

use tensor_geometry::{
    big_rational::BigRational,
    bigint::{BigIntBudget, BigIntLimits},
    einsum::{EinsumNetwork, EinsumParseLimits},
    explicit::{Limits, big_rational_tensor::BigRationalSparseTensor},
    network_execute::{
        DenseNetworkLimits, DenseNetworkOrder, SparseNetworkLimits, SparseNetworkOrder,
    },
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let budget = &mut BigIntBudget::new(BigIntLimits::default());
    let limits = Limits::default();
    let m = "1606938044258990275541962092341162602522202993782792835301376";
    let wide = BigRational::parse_decimal_parts(m, "3", budget)?;
    let negative = wide.checked_clone(budget)?.into_negated();

    let a = BigRationalSparseTensor::new(
        &[2, 3],
        &[
            ([0, 0], wide),
            ([0, 1], negative),
            ([0, 2], BigRational::from_i128(2, 5, budget)?),
            ([1, 1], BigRational::from_i128(1, 7, budget)?),
        ],
        limits,
        budget,
    )?;
    let b = BigRationalSparseTensor::new(
        &[3, 2],
        &[
            ([0, 0], BigRational::from_i128(3, 1, budget)?),
            ([1, 0], BigRational::from_i128(3, 1, budget)?),
            ([2, 1], BigRational::from_i128(5, 2, budget)?),
        ],
        limits,
        budget,
    )?;
    let c = BigRationalSparseTensor::new(
        &[2, 2],
        &[
            ([0, 0], BigRational::from_i128(2, 1, budget)?),
            ([1, 1], BigRational::from_i128(1, 1, budget)?),
        ],
        limits,
        budget,
    )?;
    let equation = EinsumNetwork::parse(
        "ij,jk,kl->li",
        &[&[2, 3], &[3, 2], &[2, 2]],
        EinsumParseLimits::default(),
    )?;
    let plan = equation.plan(Default::default())?;
    let sparse = equation.execute_big_rational_sparse(
        &[&a, &b, &c],
        SparseNetworkOrder::Plan(&plan),
        SparseNetworkLimits::default(),
        budget,
    )?;
    assert_eq!(
        sparse
            .tensor
            .entries()
            .iter()
            .map(|x| x.0)
            .collect::<Vec<_>>(),
        [1, 2]
    );
    assert_eq!(
        sparse
            .tensor
            .get(&[0, 1])?
            .unwrap()
            .to_decimal_parts(budget)?,
        ("6".into(), "7".into())
    );
    assert!(sparse.tensor.get(&[0, 0])?.is_none());

    let (a, b, c) = (
        a.to_dense(limits, budget)?,
        b.to_dense(limits, budget)?,
        c.to_dense(limits, budget)?,
    );
    let dense = equation.execute_big_rational_dense(
        &[&a, &b, &c],
        DenseNetworkOrder::Plan(&plan),
        DenseNetworkLimits::default(),
        budget,
    )?;
    assert_eq!(dense.tensor, sparse.tensor.to_dense(limits, budget)?);
    assert!(sparse.multiplied_pairs < dense.multiplied_pairs);
    println!("Verified exact wide-term cancellation and output order: [[0, 6/7], [1, 0]].");
    println!(
        "Sparse products: {}; dense products: {}.",
        sparse.multiplied_pairs, dense.multiplied_pairs
    );
    println!(
        "Sparse arithmetic work: {}, requested integer bytes: {}.",
        sparse.arithmetic_work, sparse.arithmetic_requested_bytes
    );
    Ok(())
}
