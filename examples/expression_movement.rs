use tensor_geometry::Point;
use tensor_geometry::expression::{Arena, BlockTerm, NodeId, Op, SensitivityError};
use std::error::Error;
use std::num::{NonZeroU32, NonZeroU128};

fn triangle(y: f64) -> Result<(Arena, NodeId), Box<dyn Error>> {
    let mut arena = Arena::new(vec![
        Point::new(0., 0.).unwrap(),
        Point::new(3., 0.).unwrap(),
        Point::new(0., y).unwrap(),
    ])?;
    let (a, b, c) = (arena.site(0)?, arena.site(1)?, arena.site(2)?);
    let ab = arena.placement(&[a, b])?;
    let ac = arena.placement(&[a, c])?;
    let abc = arena.placement(&[a, b, c])?;
    let bit = Op::Diagonal {
        cardinality: NonZeroU32::new(2).unwrap(),
    };
    let a_wire = arena.push(ab, bit.clone())?;
    let b_wire = arena.push(ac, bit)?;
    let a_lift = arena.push(abc, Op::Lift { child: a_wire })?;
    let b_lift = arena.push(abc, Op::Lift { child: b_wire })?;
    let root = arena.push(
        abc,
        Op::BlockSum {
            terms: vec![
                BlockTerm {
                    child: a_lift,
                    copies: NonZeroU128::new(2).unwrap(),
                },
                BlockTerm {
                    child: b_lift,
                    copies: NonZeroU128::new(3).unwrap(),
                },
            ],
        },
    )?;
    Ok((arena, root))
}

fn main() -> Result<(), Box<dyn Error>> {
    let (source, root) = triangle(4.)?;
    let (target, moved_root) = triangle(8.)?;
    let source_plan = source.plan(&[root])?;
    let target_plan = target.plan(&[moved_root])?;
    let reference = source_plan.sensitivity()?;
    let moved = target_plan.sensitivity()?;
    let adjoints = reference.scalar_adjoints(root)?;
    let moved_policy = reference.retarget(root, &moved, moved_root)?;
    let frozen = moved_policy
        .frozen_height
        .estimate()
        .ok_or(SensitivityError::Unrepresentable(moved_root))?;
    let regret = moved_policy
        .regret
        .estimate()
        .ok_or(SensitivityError::Unrepresentable(moved_root))?;

    println!(
        "original height:      {:.12}",
        reference.height(root).unwrap()
    );
    println!("target optimum:       {:.12}", moved_policy.target_height);
    println!("target frozen height: {frozen:.12}");
    println!("target policy regret: {regret:.12}");
    println!(
        "scalar block-scale derivative: {:.12}",
        adjoints.block_scale(root).unwrap().estimate().unwrap()
    );
    assert!(regret > 0.);
    assert!((moved_policy.target_height - (frozen + regret)).abs() < 1e-12);
    Ok(())
}
