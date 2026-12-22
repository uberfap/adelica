use tensor_geometry::explicit::{DenseTensor, Limits, SparseTensor};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = Limits::default();

    // Two rows of signed measurements and a matching baseline.
    let measured = DenseTensor::new(&[2, 3], &[8, -1, 4, 0, 5, 2], limits)?;
    let baseline = DenseTensor::new(&[2, 3], &[8, 1, 2, 0, 1, 2], limits)?;
    let residual = measured.checked_sub(&baseline, limits)?.to_sparse(limits)?;

    // Keep only selected sensors. Values at differing offsets multiply to zero.
    let mask = SparseTensor::new(&[2, 3], &[([0, 1], 1), ([0, 2], 1)], limits)?;
    let retained = residual.checked_hadamard(&mask, limits)?;
    let correction = retained.checked_scale(-1, limits)?;
    let corrected = residual.checked_add(&correction, limits)?;
    assert_eq!(corrected.entries(), &[(4, 4)]);
    println!(
        "corrected residuals (row-major offsets): {:?}",
        corrected.entries()
    );
    Ok(())
}
