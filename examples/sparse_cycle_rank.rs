use tensor_geometry::explicit::{Field, Limits, SparseTensor};
use tensor_geometry::sparse_rank::{LimitsForAnalysis, Strategy, rank};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = Limits::default();
    let entries = [
        ([0, 0], 1),
        ([0, 1], -1),
        ([1, 1], 1),
        ([1, 2], 1),
        ([2, 0], 1),
        ([2, 2], 1),
    ];
    let matrix = SparseTensor::new(&[3, 3], &entries, limits)?.flatten(&[true, false], limits)?;
    let report = rank(
        &matrix,
        Field::Rational,
        Strategy::PeelCyclesAndComponents,
        LimitsForAnalysis {
            max_block_cells: 0,
            ..LimitsForAnalysis::default()
        },
    )?;
    assert_eq!(
        (
            report.rank,
            report.cycle_components,
            report.peak_block_cells
        ),
        (2, 1, 0)
    );
    Ok(())
}
