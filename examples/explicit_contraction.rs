use tensor_geometry::explicit::{DenseTensor, Limits, SparseTensor};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = Limits::default();

    // Two batches of three features, followed by a map to two output values.
    let features = DenseTensor::new(&[2, 3], &[1, 2, 0, 0, -1, 3], limits)?;
    let map = SparseTensor::new(
        &[3, 2],
        &[
            ([0, 0], 4),
            ([1, 0], 1),
            ([1, 1], 5),
            ([2, 0], 2),
            ([2, 1], -1),
        ],
        limits,
    )?;

    // Sum over feature axis 1 on the left and axis 0 on the right.
    let result = features
        .to_sparse(limits)?
        .contract(&map, &[(1, 0)], limits)?;
    assert_eq!(result.shape().extents(), &[2, 2]);
    assert_eq!(result.entries(), &[(0, 6), (1, 10), (2, 5), (3, -8)]);
    println!(
        "signed feature map: {:?}",
        result.to_dense(limits)?.entries()
    );
    Ok(())
}
