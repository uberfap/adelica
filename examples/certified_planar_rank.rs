//! Integrate the exact structured cut ranks at a four-site integer placement.
use std::{error::Error, num::NonZeroU32};
use tensor_geometry::Point;
use tensor_geometry::expression::{Arena, Op, certified_planar_rank_integral};

fn main() -> Result<(), Box<dyn Error>> {
    let points = [0., 2., 5., 9.]
        .into_iter()
        .map(|x| Point::new(x, 0.).expect("finite point"))
        .collect();
    let mut arena = Arena::new(points)?;
    let [a, b, c, d] = std::array::from_fn(|i| arena.site(i).expect("four sites"));
    let ac = arena.placement(&[a, c])?;
    let bd = arena.placement(&[b, d])?;
    let all = arena.placement(&[a, b, c, d])?;
    let wire = |dimension| Op::Diagonal {
        cardinality: NonZeroU32::new(dimension).expect("positive dimension"),
    };
    let binary = arena.push(ac, wire(2))?;
    let quaternary = arena.push(bd, wire(4))?;
    let root = arena.push(
        all,
        Op::Product {
            children: vec![binary, quaternary],
        },
    )?;

    let report = certified_planar_rank_integral(&arena, root, Default::default())?;
    for row in &report.cuts {
        let rank = row.rank.checked_value().expect("tiny example rank");
        println!(
            "{:04b}  rank {rank:2}  mass [{}, {}]  contribution [{}, {}]",
            row.geometry.side_mask,
            row.mass.lower(),
            row.mass.upper(),
            row.integrated_log_rank.lower(),
            row.integrated_log_rank.upper(),
        );
    }
    let whole = report.integrated_log_cut_rank;
    println!(
        "certified planar I in [{}, {}]",
        whole.lower(),
        whole.upper()
    );
    // By hand: 2×log₂(2) + 3×log₂(8) + 4×log₂(4) = 19.
    assert!(whole.lower() <= 19.0 && 19.0 <= whole.upper());
    Ok(())
}
