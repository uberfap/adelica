use tensor_geometry::explicit::{AxisSelection, DenseTensor, Limits};

pub(crate) fn main() -> Result<(), Box<dyn std::error::Error>> {
    use AxisSelection::{All, Index, Range};
    let limits = Limits::default();
    // Two batches of three rows and two channels, with signed coefficients.
    let tensor = DenseTensor::new(
        &[2, 3, 2],
        &[0, -1, 0, -3, 4, -5, 6, -7, 8, 0, 10, 11],
        limits,
    )?;

    // Keep both batches, rows 1 and 2, and only channel 1.
    let selection = [All, Range { start: 1, end: 3 }, Index(1)];
    let dense = tensor.slice(&selection, limits)?;
    let sparse = tensor.to_sparse(limits)?.slice(&selection, limits)?;
    assert_eq!(dense.shape().extents(), &[2, 2]);
    assert_eq!(dense.entries(), &[-3, -5, 0, 11]);
    assert_eq!(sparse.entries(), &[(0, -3), (1, -5), (3, 11)]);

    let flat = sparse.reshape(&[4], limits)?;
    assert_eq!(flat.shape().extents(), &[4]);
    assert_eq!(flat.get(&[2])?, 0);
    println!(
        "Slice: {:?}; flattened sparse entries: {:?}",
        dense.entries(),
        flat.entries()
    );
    Ok(())
}
