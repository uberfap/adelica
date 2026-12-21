//! Exact rank bounds: when a bottleneck certifies the value, and when it does not.

use std::error::Error;
use std::num::{NonZeroU32, NonZeroU128};
use tensor_geometry::Point;
use tensor_geometry::expression::{
    Arena, BlockTerm, InvariantLimits, MinRankBoundsLimits, NodeId, Op, PlacementId,
    expression_cut_rank, expression_minimum_rank_bounds,
};

fn product_on(
    arena: &mut Arena,
    full: PlacementId,
    supports: &[(&[usize], u32)],
) -> Result<NodeId, Box<dyn Error>> {
    let mut children = Vec::new();
    for &(sites, dimension) in supports {
        let ids = sites
            .iter()
            .map(|&i| arena.site(i))
            .collect::<Result<Vec<_>, _>>()?;
        let support = arena.placement(&ids)?;
        children.push(arena.push(
            support,
            Op::Diagonal {
                cardinality: NonZeroU32::new(dimension).unwrap(),
            },
        )?);
    }
    Ok(arena.push(full, Op::Product { children })?)
}

fn bracket(
    n: usize,
    left: &[(&[usize], u32)],
    right: &[(&[usize], u32)],
    exact_fixture: bool,
) -> Result<(), Box<dyn Error>> {
    // The rank bound doesn't use geometry, but the expression arena still
    // needs distinct places and explicit full-block site identity.
    let points = (0..n).map(|i| Point::new(i as f64, 0.).unwrap()).collect();
    let mut arena = Arena::new(points)?;
    let sites = (0..n)
        .map(|i| arena.site(i))
        .collect::<Result<Vec<_>, _>>()?;
    let full = arena.placement(&sites)?;
    let a = product_on(&mut arena, full, left)?;
    let b = product_on(&mut arena, full, right)?;
    let root = arena.push(
        full,
        Op::BlockSum {
            terms: vec![
                BlockTerm {
                    child: a,
                    copies: NonZeroU128::MIN,
                },
                BlockTerm {
                    child: b,
                    copies: NonZeroU128::MIN,
                },
            ],
        },
    )?;
    let plan = arena.plan(&[root])?;
    let bounds = expression_minimum_rank_bounds(&plan, MinRankBoundsLimits::default())?
        .expect("at least two sites");
    let low = bounds.lower_bound().checked_value().unwrap();
    let high = bounds.upper_witness().rank.checked_value().unwrap();
    println!("minimum-rank bracket: [{low}, {high}]");
    if exact_fixture {
        assert_eq!(
            bounds.certified_value().and_then(|r| r.checked_value()),
            Some(5)
        );
        println!("certified value 5; no claim about canonical tie-breaking");
    } else {
        assert!(bounds.certified_value().is_none());
        assert_eq!(high, 7);
        let isolate_b = expression_cut_rank(
            &arena,
            root,
            &[false, true, false, false],
            InvariantLimits::default(),
        )?;
        assert_eq!(isolate_b.checked_value(), Some(6));
        println!("testing B gives rank 6; the tree alone did not find it");
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    // Guarded family k=2, with each cardinality-eight guard grouped exactly.
    bracket(
        5,
        &[(&[0, 1, 3], 2), (&[0, 1, 4], 2), (&[1, 3], 8), (&[1, 4], 8)],
        &[(&[1, 2, 3], 2), (&[1, 2, 4], 2), (&[1, 3], 8), (&[1, 4], 8)],
        true,
    )?;
    // Unique maximum spanning tree, yet no fundamental cut gives the optimum.
    bracket(
        4,
        &[(&[0, 2], 2), (&[0, 3], 3), (&[1, 3], 3)],
        &[(&[1, 2], 3), (&[2, 3], 2)],
        false,
    )
}
