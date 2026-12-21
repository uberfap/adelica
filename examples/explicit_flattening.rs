use tensor_geometry::{
    Point,
    explicit::{BridgeLimits, DenseTensor, Field, Limits, materialize},
    expression::{Arena, Op},
};
use std::num::NonZeroU32;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = Limits::default();
    let dense = DenseTensor::new(&[3, 3], &[1, 1, 0, 1, 0, 1, 0, 1, 1], limits)?;
    let matrix = dense.flatten(&[true, false], limits)?;
    let rational = matrix.rank(Field::Rational, limits)?;
    let binary = matrix.rank(Field::F2, limits)?;
    assert_eq!((rational, binary), (3, 2));
    println!("explicit matrix: rational rank {rational}; binary rank {binary}");

    let mut arena = Arena::new(vec![
        Point::new(0.0, 0.0).unwrap(),
        Point::new(1.0, 0.0).unwrap(),
    ])?;
    let sites = [arena.site(0)?, arena.site(1)?];
    let place = arena.placement(&sites)?;
    let root = arena.push(
        place,
        Op::Diagonal {
            cardinality: NonZeroU32::new(3).unwrap(),
        },
    )?;
    let materialized = materialize(&arena, root, BridgeLimits::default())?;
    let wire = materialized.tensor.flatten(&[true, false], limits)?;
    for field in [Field::Rational, Field::F2, Field::F3] {
        assert_eq!(wire.rank(field, limits)?, 3);
    }
    println!(
        "ternary wire: axes {:?}; exact cut rank 3 in all three fields",
        materialized.sites
    );
    Ok(())
}
