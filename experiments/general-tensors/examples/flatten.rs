use adelica::expression::Arena;
use adelica::{Point, TensorProduct};
use adelica_general_tensors_experiment::{BridgeLimits, DenseTensor, Field, Limits, materialize};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let limits = Limits::default();
    let dense = DenseTensor::new(&[2, 2], &[1, 1, 1, -1], limits)?;
    let cut = [true, false];
    let matrix = dense.flatten(&cut, limits)?;
    println!(
        "explicit matrix Q rank {}, F2 rank {}",
        matrix.rank(Field::Rational, limits)?,
        matrix.rank(Field::F2, limits)?
    );

    let mut structured = TensorProduct::new(vec![
        Point::new(0., 0.).unwrap(),
        Point::new(1., 0.).unwrap(),
    ]);
    structured.add_index(&[0, 1], 3)?;
    let (arena, root) = Arena::from_tensor_product(&structured)?;
    let materialized = materialize(&arena, root, BridgeLimits::default())?;
    let rank = materialized
        .tensor
        .flatten(&cut, limits)?
        .rank(Field::Rational, limits)?;
    assert_eq!(
        Some(rank as u128),
        structured.cut_rank(&cut)?.checked_value()
    );
    println!(
        "ternary wire: axes {:?}, support {}, Q rank {rank}",
        materialized.sites,
        materialized.tensor.entries().len()
    );
    Ok(())
}
