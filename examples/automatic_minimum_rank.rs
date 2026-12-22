//! Find a canonical minimum cut without inspecting effective supports first.

use std::{error::Error, num::NonZeroU32};
use tensor_geometry::{
    Point,
    expression::{Arena, LaminarMinRankLimits, Op, expression_minimum_rank_almost_laminar_auto},
};

fn main() -> Result<(), Box<dyn Error>> {
    let mut arena = Arena::new(
        (0..3)
            .map(|i| Point::new(f64::from(i), 0.0).unwrap())
            .collect(),
    )?;
    let [a, b, c] = std::array::from_fn(|i| arena.site(i).unwrap());
    let left = arena.placement(&[a, b])?;
    let right = arena.placement(&[b, c])?;
    let full = arena.placement(&[a, b, c])?;
    let ab = arena.push(
        left,
        Op::Diagonal {
            cardinality: NonZeroU32::new(2).unwrap(),
        },
    )?;
    let bc = arena.push(
        right,
        Op::Diagonal {
            cardinality: NonZeroU32::new(3).unwrap(),
        },
    )?;
    let root = arena.push(
        full,
        Op::Product {
            children: vec![ab, bc],
        },
    )?;
    let plan = arena.plan(&[root])?;

    // The rank-2 and rank-3 wires cross at B. Removing one of their
    // supports just for the structural test makes the family laminar.
    let result =
        expression_minimum_rank_almost_laminar_auto(&plan, 1, LaminarMinRankLimits::default())?
            .expect("three sites admit a proper cut");

    assert_eq!(result.exceptions.len(), 1);
    // Separating B and C from A crosses only the rank-2 wire.
    assert_eq!(result.minimum.rank.checked_value(), Some(2));
    assert_eq!(result.minimum.side, [false, true, true]);
    println!(
        "minimum: 2; side: {:?}; exceptions: {}",
        result.minimum.side,
        result.exceptions.len()
    );
    Ok(())
}
