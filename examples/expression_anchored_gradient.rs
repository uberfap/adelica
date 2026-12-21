use std::error::Error;
use std::num::{NonZeroU32, NonZeroU128};
use tensor_geometry::Point;
use tensor_geometry::expression::{Arena, BlockTerm, NodeId, Op};

const LENGTH: f64 = 8.;
const LOWER: f64 = LENGTH / 4.;
const UPPER: f64 = 3. * LOWER;

fn arena_at(x: f64) -> Result<(Arena, NodeId), Box<dyn Error>> {
    assert!((LOWER..=UPPER).contains(&x));
    let mut arena = Arena::new([0., x, LENGTH].map(|x| Point::new(x, 0.).unwrap()).to_vec())?;
    let (a, b, c) = (arena.site(0)?, arena.site(1)?, arena.site(2)?);
    let ab = arena.placement(&[a, b])?;
    let bc = arena.placement(&[b, c])?;
    let all = arena.placement(&[a, b, c])?;
    let bit = Op::Diagonal {
        cardinality: NonZeroU32::new(2).unwrap(),
    };
    let ab = arena.push(ab, bit.clone())?;
    let bc = arena.push(bc, bit)?;
    let ab = arena.push(all, Op::Lift { child: ab })?;
    let bc = arena.push(all, Op::Lift { child: bc })?;
    let root = arena.push(
        all,
        Op::BlockSum {
            terms: [ab, bc]
                .map(|child| BlockTerm {
                    child,
                    copies: NonZeroU128::MIN,
                })
                .to_vec(),
        },
    )?;
    Ok((arena, root))
}

fn evaluate(x: f64) -> Result<(f64, f64), Box<dyn Error>> {
    let (arena, root) = arena_at(x)?;
    let plan = arena.plan(&[root])?;
    let snapshot = plan.sensitivity()?;
    let gradient = snapshot.coordinate_gradient(root)?;
    Ok((snapshot.height(root).unwrap(), gradient.components()[1].0))
}

fn main() -> Result<(), Box<dyn Error>> {
    // One named point slides within a fixed collision-free interval.
    // The full scale stays LENGTH; child heights are x and LENGTH-x.
    // The exact objective is symmetric and strictly convex in this interval.
    // This bounded loop is just a fixture, not a general optimizer.
    let mut x = LOWER;
    let (start, _) = evaluate(x)?;
    for _ in 0..24 {
        let (_, dx) = evaluate(x)?;
        x = (x - LENGTH * dx).clamp(LOWER, UPPER);
    }
    let (end, dx) = evaluate(x)?;
    let exact_x = LENGTH / 2.;
    let exact_height = 1.5 * LENGTH;
    println!("anchored move: x={LOWER:.12} to x={x:.12}");
    println!("height: {start:.12} to {end:.12}, derivative {dx:.3e}");
    println!("analytic interval minimizer: x={exact_x:.12}, height={exact_height:.12}");
    assert!(end < start);
    assert!((x - exact_x).abs() < 1e-10);
    assert!((end - exact_height).abs() < 1e-12);
    Ok(())
}
