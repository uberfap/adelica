use tensor_geometry::Point;
use tensor_geometry::expression::{Arena, BlockTerm, Op};
use std::num::NonZeroU128;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let points = [0.0, 1.0, 3.0].map(|x| Point::new(x, 0.0).unwrap());
    let mut arena = Arena::new(points.to_vec())?;
    let (a, b, c) = (arena.site(0)?, arena.site(1)?, arena.site(2)?);
    let left = arena.placement(&[a, b])?;
    let right = arena.placement(&[b, c])?;
    let all = arena.placement(&[a, b, c])?;

    let mut binary_label = |sites| {
        let unit = arena.push(sites, Op::Unit)?;
        arena.push(
            sites,
            Op::BlockSum {
                terms: vec![BlockTerm {
                    child: unit,
                    copies: NonZeroU128::new(2).unwrap(),
                }],
            },
        )
    };
    let l = binary_label(left)?;
    let r = binary_label(right)?;
    let both = arena.push(
        all,
        Op::Product {
            children: vec![l, r],
        },
    )?;
    let plan = arena.plan(&[l, r, both])?;
    let costs = plan.evaluate()?;
    assert_eq!(costs, [1.0, 2.0, 3.0]);
    let cost = costs[2];
    assert!((cost - 3.0).abs() <= 4.0 * f64::EPSILON);
    println!("Overlapping subplacement products cost {cost}");
    Ok(())
}
