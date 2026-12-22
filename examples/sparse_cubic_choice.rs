//! Pick one coefficient-aware pivot, then replay it through exact sparse rank.

use tensor_geometry::explicit::{Field, Limits, SparseTensor, choose_cubic_pivot, cubic_pivot};
use tensor_geometry::sparse_rank::{LimitsForAnalysis, Strategy, rank};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = Limits::default();
    let entries: Vec<_> = (0..4)
        .flat_map(|row| {
            (0..4)
                .filter(move |&column| row != column)
                .map(move |column| ([row, column], 1))
        })
        .collect();
    let matrix = SparseTensor::new(&[4, 4], &entries, limits)?.flatten(&[true, false], limits)?;
    let field = Field::Rational;
    let choice = choose_cubic_pivot(&matrix, field, limits)?.expect("cube has a cubic pivot");
    let pivot = cubic_pivot(&matrix, choice.position, field, limits)?;
    let reduced = rank(
        &pivot.residual,
        field,
        Strategy::PeelCyclesAndComponents,
        LimitsForAnalysis::default(),
    )?;
    assert_eq!(choice.position, [0, 1]);
    assert_eq!(choice.live_entries_removed, 5);
    assert_eq!(1 + reduced.rank, 4);
    println!(
        "pivot {:?} removes {} live entries; exact rank {}",
        choice.position,
        choice.live_entries_removed,
        1 + reduced.rank
    );
    Ok(())
}
