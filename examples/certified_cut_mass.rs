//! Certify the geometric cut mass of two four-site placements.
use tensor_geometry::Point;
use tensor_geometry::planar_cuts::{PlanarCutSeparation, certified_planar_cut_mass};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let sites = [
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
        (3.0, 0.0),
        (4.0, 0.0),
        (4.0, 1.0),
        (3.0, 1.0),
    ]
    .map(|(x, y)| Point::new(x, y).unwrap());
    let sides = [false, false, false, false, true, true, true, true];
    let answer = certified_planar_cut_mass(&sites, &sides, 16)?;
    assert_eq!(answer.separation, PlanarCutSeparation::Strict);
    let mass = answer.mass?;
    println!(
        "Exact separation: {:?}; cut mass in [{:.17}, {:.17}]",
        answer.separation,
        mass.lower(),
        mass.upper()
    );
    Ok(())
}
