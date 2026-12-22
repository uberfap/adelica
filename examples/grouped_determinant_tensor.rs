//! Look up signed exterior coefficients and compare symbolic and materialized ranks.

use tensor_geometry::explicit::exterior::{
    ExteriorBasisProduct, ExteriorBudget, ExteriorLimits, GroupedDeterminantTensor, SubsetBasis,
    exterior_basis_product,
};
use tensor_geometry::explicit::{Field, Limits};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let budget = &mut ExteriorBudget::new(ExteriorLimits::default());
    let tensor = GroupedDeterminantTensor::new(&[1, 1, 1, 1], budget)?;
    let cut = [true, true, false, false];
    let rank = tensor.cut_rank(&cut, budget)?.try_to_u64().unwrap();
    assert_eq!(rank, 6);

    let wedge = exterior_basis_product(4, &[0, 2], &[1, 3], budget)?;
    assert_eq!(
        wedge,
        ExteriorBasisProduct::Term {
            sign: -1,
            subset: vec![0, 1, 2, 3]
        }
    );
    let basis = SubsetBasis::new(4, 2, budget)?;
    let index = basis.index_of(&[0, 2], budget)?;
    assert_eq!(basis.subset_at(&index, budget)?, [0, 2]);

    let grouped = GroupedDeterminantTensor::new(&[2, 0, 2], budget)?;
    let sparse = grouped.materialize_sparse(budget)?;
    assert_eq!(sparse.shape().extents(), &[6, 1, 6]);
    assert_eq!(sparse.entries().len(), 6);
    let explicit_limits = Limits::default();
    let flattening = sparse.flatten(&[true, false, false], explicit_limits)?;
    assert_eq!(flattening.rank(Field::Rational, explicit_limits)?, 6);
    assert_eq!(flattening.rank(Field::F2, explicit_limits)?, 6);
    println!("Order-four determinant, two-by-two cut rank: {rank}");
    println!("Grouped shape [6, 1, 6], six signed entries; rank 6 over the rationals and F₂.");
    Ok(())
}
