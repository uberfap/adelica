use tensor_geometry::explicit::{DenseTensor, Field, Limits, MatrixInvariantError, SparseTensor};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = Limits::default();
    // A real integral input matrix, not a structured expression.
    let a = DenseTensor::new(&[2, 2], &[1, 1, 1, 3], limits)?.flatten(&[true, false], limits)?;
    let det = a.determinant(Field::Rational, limits)?;
    let inverse = a.inverse(Field::Rational, limits)?;
    assert_eq!(det, 2);
    let exact: Vec<_> = inverse
        .entries()
        .iter()
        .map(|&v| (v.numerator(), v.denominator()))
        .collect();
    assert_eq!(exact, [(3, 2), (-1, 2), (-1, 2), (1, 2)]);
    println!("over Q: det = {det}, inverse = [[3/2, -1/2], [-1/2, 1/2]]");

    let modular = SparseTensor::new(
        &[2, 2],
        &[([0, 0], 1), ([0, 1], 1), ([1, 0], 1), ([1, 1], 3)],
        limits,
    )?
    .flatten(&[true, false], limits)?;
    assert_eq!(modular.determinant(Field::F2, limits)?, 0);
    assert_eq!(
        modular.inverse(Field::F2, limits),
        Err(MatrixInvariantError::Singular)
    );
    let third = modular.inverse(Field::F3, limits)?;
    let residues: Vec<_> = third.entries().iter().map(|&v| v.numerator()).collect();
    assert_eq!(residues, [0, 1, 1, 2]);
    println!("over F₂: singular; over F₃: inverse = [[0, 1], [1, 2]]");
    Ok(())
}
