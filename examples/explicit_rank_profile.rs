use tensor_geometry::explicit::{DenseTensor, Field, RankProfileLimits, SparseTensor};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = RankProfileLimits::default();
    let four_qubits = [2, 2, 2, 2];
    let ghz = SparseTensor::new(
        &four_qubits,
        &[([0, 0, 0, 0], 1), ([1, 1, 1, 1], 1)],
        limits.tensor,
    )?;
    let pairs = SparseTensor::new(
        &four_qubits,
        &[
            ([0, 0, 0, 0], 1),
            ([0, 0, 1, 1], 1),
            ([1, 1, 0, 0], 1),
            ([1, 1, 1, 1], 1),
        ],
        limits.tensor,
    )?;
    let ghz_profile = ghz.bipartition_rank_profile(Field::Rational, limits)?;
    assert_eq!(ghz_profile.cuts().len(), 7);
    assert!(ghz_profile.cuts().iter().all(|cut| cut.rank == 2));
    let pair_extrema = pairs
        .bipartition_rank_extrema(Field::Rational, limits)?
        .unwrap();
    let rows: Vec<_> = pair_extrema.minimum.row_axes().collect();
    assert_eq!(
        (pair_extrema.minimum.rank, pair_extrema.maximum.rank),
        (1, 4)
    );
    assert_eq!(rows, [false, false, true, true]);
    println!("GHZ: rank 2 for all seven cuts");
    println!("Independent pairs: ranks 1–4, separating pairs with row axes {rows:?}");

    let coeffs = [1, 1, 0, 1, 0, 1, 0, 1, 1];
    let general = DenseTensor::new(&[3, 3], &coeffs, limits.tensor)?;
    for (field, expected) in [(Field::Rational, 3), (Field::F2, 2), (Field::F3, 3)] {
        let profile = general.bipartition_rank_profile(field, limits)?;
        assert_eq!(profile.cuts()[0].rank, expected);
        println!("Integral 3×3 tensor over {field:?}: rank {expected}");
    }
    Ok(())
}
