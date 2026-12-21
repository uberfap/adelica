//! Compare spectral cost and a known planar cut integral for two binary wires.

use tensor_geometry::Point;
use tensor_geometry::expression::{
    Arena, BlockTerm, InvariantLimits, Op, expression_cut_rank, expression_invariants,
};
use std::error::Error;
use std::num::{NonZeroU32, NonZeroU128};

fn main() -> Result<(), Box<dyn Error>> {
    let points = [(0., 0.), (3., 0.), (0., 4.)].map(|(x, y)| Point::new(x, y).unwrap());
    let mut arena = Arena::new(points.to_vec())?;
    let [a, b, c] = [arena.site(0)?, arena.site(1)?, arena.site(2)?];
    let full = arena.placement(&[a, b, c])?;
    let ab = arena.placement(&[a, b])?;
    let ac = arena.placement(&[a, c])?;
    let diagonal = Op::Diagonal {
        cardinality: NonZeroU32::new(2).unwrap(),
    };
    let wire_ab = arena.push(ab, diagonal.clone())?;
    let wire_ac = arena.push(ac, diagonal)?;
    // Lift before blocking: the trivial factors still get separate local
    // blocks in the sum.
    let lifted_ab = arena.push(full, Op::Lift { child: wire_ab })?;
    let lifted_ac = arena.push(full, Op::Lift { child: wire_ac })?;
    let mixed = arena.push(
        full,
        Op::BlockSum {
            terms: vec![
                BlockTerm {
                    child: lifted_ab,
                    copies: NonZeroU128::MIN,
                },
                BlockTerm {
                    child: lifted_ac,
                    copies: NonZeroU128::MIN,
                },
            ],
        },
    )?;
    let identical = arena.push(
        full,
        Op::BlockSum {
            terms: vec![BlockTerm {
                child: lifted_ab,
                copies: NonZeroU128::new(2).unwrap(),
            }],
        },
    )?;

    let costs = arena
        .plan(&[wire_ab, wire_ac, mixed, identical])?
        .evaluate()?;
    assert_eq!(&costs[..2], &[3., 4.]);
    let limits = InvariantLimits::default();
    let stats = expression_invariants(&arena, mixed, limits)?;
    assert_eq!(stats.ambient_entry_count().checked_value(), Some(36));
    assert_eq!(stats.nonzero_entry_count().checked_value(), Some(4));

    // The masses of the three singleton cuts are known analytically for
    // this particular 3-4-5 triangle. They are not produced by the engine.
    let cuts = [
        [true, false, false],
        [false, true, false],
        [false, false, true],
    ];
    let masses = [1.0, 2.0, 3.0];
    for (label, root, spectral, expected) in [
        ("AB + AC", mixed, costs[2], [4, 3, 3]),
        ("AB + AB", identical, costs[3], [4, 4, 2]),
    ] {
        let mut integral = 0.0;
        for ((side, mass), rank) in cuts.iter().zip(masses).zip(expected) {
            let actual = expression_cut_rank(&arena, root, side, limits)?;
            assert_eq!(actual.checked_value(), Some(rank));
            integral += mass * actual.log2().expect("nonzero cut rank");
        }
        let gap = integral - spectral;
        if root == mixed {
            assert!((gap - 0.410_379_960_315_047_2).abs() < 1e-12);
        } else {
            assert!(gap.abs() < 1e-12);
        }
        println!(
            "{label}: ranks {expected:?}; spectral {spectral:.9}; cut integral {integral:.9}; gap {gap:.9}"
        );
    }
    Ok(())
}
