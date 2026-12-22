use core::num::NonZeroUsize;

use tensor_geometry::explicit::prime_tensor_train::{
    PrimeTensorTreeEdge, analyze_prime_tensor_tree, decompose_prime_tensor_train,
};
use tensor_geometry::explicit::{Limits, PrimeField};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let field = PrimeField::new(5)?;
    let limits = Limits::default();
    let shape = [2; 6];
    let entries = (0..64_u64)
        .map(|code| u64::from(code.count_ones() % 2 == 0))
        .collect::<Vec<_>>();
    let train = decompose_prime_tensor_train(&shape, &entries, &[4, 0, 5, 1, 3, 2], field, limits)?;
    assert_eq!(train.bond_dimensions(), &[2; 5]);
    assert!(train.verify_against(&shape, &entries, field, limits)?);
    let stored = train
        .cores()
        .iter()
        .map(|core| core.entries().len())
        .sum::<usize>();
    assert_eq!(stored, 40);
    println!(
        "Verified parity: bond dimensions {:?}, {stored}/64 stored core/ambient entries",
        train.bond_dimensions()
    );

    // A branching star can also represent parity, but each leaf edge needs
    // dimension two. This part checks capacities, not star core synthesis.
    let mut star = (1..shape.len())
        .map(|leaf| PrimeTensorTreeEdge {
            axes: [0, leaf],
            capacity: NonZeroUsize::new(2).unwrap(),
        })
        .collect::<Vec<_>>();
    let fits = analyze_prime_tensor_tree(&shape, &entries, &star, field, limits)?;
    assert!(fits.admitted());
    star[0].capacity = NonZeroUsize::MIN;
    let too_small = analyze_prime_tensor_tree(&shape, &entries, &star, field, limits)?;
    assert!(!too_small.admitted());
    let first = too_small.edges()[0];
    assert_eq!(first.split_rank, 2);
    println!(
        "Star edge {:?} requires dimension {}, not {}",
        first.edge.axes,
        first.minimum_bond_dimension(),
        first.edge.capacity
    );

    Ok(())
}
