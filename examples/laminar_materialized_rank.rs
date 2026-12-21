//! Compare a canonical laminar cut with independent dense matrix elimination.

use tensor_geometry::{
    Point,
    explicit::{BridgeLimits, Field, Limits, materialize},
    expression::{
        Arena, InvariantLimits, LaminarMinRankLimits, Op, expression_cut_rank,
        expression_minimum_rank_laminar,
    },
};
use std::num::NonZeroU32;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let points = [(0.0, 0.0), (3.0, 0.0), (0.0, 4.0)].map(|(x, y)| Point::new(x, y).unwrap());
    let mut arena = Arena::new(points.to_vec())?;
    let [a, b, c] = [arena.site(0)?, arena.site(1)?, arena.site(2)?];
    let full = arena.placement(&[a, b, c])?;
    let ab = arena.placement(&[a, b])?;
    let whole = arena.push(
        full,
        Op::Diagonal {
            cardinality: NonZeroU32::new(3).unwrap(),
        },
    )?;
    let wire = arena.push(
        ab,
        Op::Diagonal {
            cardinality: NonZeroU32::new(2).unwrap(),
        },
    )?;
    let root = arena.push(
        full,
        Op::Product {
            children: vec![whole, wire],
        },
    )?;
    let plan = arena.plan(&[root])?;
    let answer = expression_minimum_rank_laminar(&plan, LaminarMinRankLimits::default())?
        .expect("three sites admit a proper cut");

    let mut exhaustive = None;
    for mask in 1..4 {
        let side = [false, mask & 1 != 0, mask & 2 != 0];
        let rank = expression_cut_rank(&arena, root, &side, InvariantLimits::default())?;
        if exhaustive.as_ref().is_none_or(|(best, _)| rank < *best) {
            exhaustive = Some((rank, side));
        }
    }
    let (rank, side) = exhaustive.unwrap();
    assert_eq!(answer.side, side);
    assert_eq!(answer.rank, rank);
    assert_eq!(answer.rank.checked_value(), Some(3));
    assert_eq!(answer.side, [false, false, true]);

    let explicit = materialize(&arena, root, BridgeLimits::default())?;
    let limits = Limits::default();
    let dense = explicit
        .tensor
        .to_dense(limits)?
        .flatten(&answer.side, limits)?;
    for field in [Field::Rational, Field::F2, Field::F3] {
        assert_eq!(dense.rank(field, limits)?, 3);
    }
    println!(
        "canonical side {:?}, exact rank 3 (Q, F2, F3), agrees with exhaustive search",
        answer.side
    );
    Ok(())
}
