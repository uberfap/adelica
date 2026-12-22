use tensor_geometry::explicit::{
    Field, LinearSystem, MatrixMarketLimits, read_matrix_market, write_matrix_market,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = MatrixMarketLimits::default();
    let input = "%%MatrixMarket matrix coordinate integer general\n\
                 % One-based indices; the input rows may be unsorted.\n\
                 2 2 2\n2 2 -3\n1 1 2\n";
    let matrix = read_matrix_market(input, limits)?;
    let q = matrix.rank(Field::Rational, limits.storage)?;
    let f2 = matrix.rank(Field::F2, limits.storage)?;
    assert_eq!((q, f2), (2, 1));
    println!("Exact ranks: Q={q}, F2={f2}");

    let LinearSystem::Consistent(solution) =
        matrix.solve(&[1, 1], Field::Rational, limits.storage)?
    else {
        return Err("expected a rational solution".into());
    };
    let x = solution.particular();
    println!(
        "Ax=b: x=({}/{}, {}/{})",
        x[0].numerator(),
        x[0].denominator(),
        x[1].numerator(),
        x[1].denominator(),
    );

    let canonical = write_matrix_market(&matrix, limits)?;
    assert_eq!(read_matrix_market(&canonical, limits)?, matrix);
    print!("{canonical}");
    Ok(())
}
