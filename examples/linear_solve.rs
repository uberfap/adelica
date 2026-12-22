use tensor_geometry::explicit::{DenseTensor, Field, Limits, LinearSystem};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = Limits::default();
    let tensor = DenseTensor::new(&[2, 3], &[2, 1, 1, 0, 2, 0], limits)?;
    let matrix = tensor.flatten(&[true, false], limits)?;
    let LinearSystem::Consistent(solution) = matrix.solve(&[1, 1], Field::Rational, limits)? else {
        return Err("expected a rational solution".into());
    };

    let pairs = |v: &[tensor_geometry::explicit::LinearValue]| {
        v.iter()
            .map(|x| (x.numerator(), x.denominator()))
            .collect::<Vec<_>>()
    };
    // x = (1/4, 1/2, 0) + t * (-1/2, 0, 1).
    assert_eq!(pairs(solution.particular()), [(1, 4), (1, 2), (0, 1)]);
    assert_eq!(
        pairs(solution.kernel_basis().next().unwrap()),
        [(-1, 2), (0, 1), (1, 1)],
    );
    println!("particular: {:?}", pairs(solution.particular()));
    for vector in solution.kernel_basis() {
        println!("kernel: {:?}", pairs(vector));
    }

    // Over F2 the second equation becomes 0 = 1.
    assert_eq!(
        matrix.solve(&[1, 1], Field::F2, limits)?,
        LinearSystem::Inconsistent { rank: 1 },
    );
    Ok(())
}
