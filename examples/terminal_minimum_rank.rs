//! Find a bottleneck cut separating designated tensor labels.
use std::{error::Error, num::NonZeroU32};
use tensor_geometry::{
    Point,
    expression::{Arena, MinRankBoundsLimits, Op, expression_minimum_rank_between},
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

    // Keep A and C on opposite sides. B can be assigned either way.
    let limits = MinRankBoundsLimits::default();
    let seed = expression_minimum_rank_between(&plan, &[a], &[c], 0, limits)?;
    assert_eq!(seed.lower_bound().checked_value(), Some(1));
    assert_eq!(seed.upper_bound().checked_value(), Some(3));
    assert!(seed.canonical_minimum().is_none());

    let refined = expression_minimum_rank_between(&plan, &[a], &[c], 2, limits)?;
    let (rank, side) = refined
        .canonical_minimum()
        .expect("two refinements close this bracket");
    assert_eq!(rank.checked_value(), Some(2));
    assert_eq!(side, [false, true, true]);
    println!("initial certified bracket: [1, 3]; exact minimum: 2, cut: {side:?}");
    Ok(())
}
