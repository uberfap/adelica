use tensor_geometry::explicit::{
    DenseTensor, Field, Limits, MatrixInvariantError, PrimeField, PrimeLinearSystem,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let l = Limits::default();
    let five = PrimeField::new(5)?;
    let large = PrimeField::new(18_446_744_073_709_551_557)?;
    let a = DenseTensor::new(&[2, 2], &[5, 0, 0, 2], l)?.flatten(&[true, false], l)?;
    assert_eq!(a.rank(Field::Rational, l)?, 2);
    assert_eq!(a.rank_prime(five, l)?, 1);
    assert_eq!(
        a.inverse_prime(five, l),
        Err(MatrixInvariantError::Singular)
    );

    assert_eq!(a.determinant_prime(large, l)?, 10);
    let result = a.solve_prime(&[10, -4], large, l)?;
    let PrimeLinearSystem::Consistent(solution) = result else {
        panic!("a known solution exists")
    };
    assert_eq!(solution.particular(), [2, large.reduce_i64(-2)]);
    let inverse = a.inverse_prime(large, l)?;
    assert_eq!(large.multiply(inverse.get(0, 0).unwrap(), 5), 1);
    assert_eq!(large.multiply(inverse.get(1, 1).unwrap(), 2), 1);
    println!("over Q: rank 2; over F₅: rank 1 and singular");
    println!(
        "over F_{}: determinant 10, solution {:?}",
        large.modulus(),
        solution.particular()
    );
    Ok(())
}
