//! Leaf peeling unlocks a cubic pivot; the exact backend handles the rest.

use tensor_geometry::explicit::{Field, Limits, SparseTensor};
use tensor_geometry::sparse_rank::{AutomaticLimits, rank_automatically, reduce_automatically};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = Limits::default();
    let mut entries: Vec<_> = (0..4)
        .flat_map(|row| {
            (0..5)
                .filter(move |&col| col != row)
                .map(move |col| ([row, col], 1))
        })
        .collect();
    entries.push(([4, 4], 1));
    let matrix = SparseTensor::new(&[5, 5], &entries, limits)?.flatten(&[true, false], limits)?;
    let automatic = AutomaticLimits {
        max_cubic_pivots: 1,
        ..AutomaticLimits::default()
    };
    let reduced = reduce_automatically(&matrix, Field::Rational, automatic)?;
    let report = rank_automatically(&matrix, Field::Rational, automatic)?;
    assert_eq!(report.rank, 5);
    assert_eq!(report.rank_offset, 2);
    assert_eq!(report.residual.rank, 3);
    println!(
        "rank {} = offset {} + residual rank {} ({} remaining entries)",
        report.rank,
        reduced.rank_offset(),
        report.residual.rank,
        reduced.residual().entries().len()
    );
    Ok(())
}
