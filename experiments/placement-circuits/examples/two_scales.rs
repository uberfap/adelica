use adelica::Point;
use adelica_placement_circuits_experiment::{Node, Op, evaluate_circuit};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let points = [0.0, 1.0, 3.0].map(|x| Point::new(x, 0.0).unwrap());
    let placements: [&[usize]; 3] = [&[0, 1], &[1, 2], &[0, 1, 2]];
    let nodes = [
        Node {
            placement: 0,
            op: Op::Unit,
        },
        Node {
            placement: 0,
            op: Op::BlockSum { children: &[0, 0] },
        },
        Node {
            placement: 1,
            op: Op::Unit,
        },
        Node {
            placement: 1,
            op: Op::BlockSum { children: &[2, 2] },
        },
        Node {
            placement: 2,
            op: Op::Product { children: &[1, 3] },
        },
    ];
    let cost = evaluate_circuit(&points, &placements, &nodes)?;
    assert!((cost - 3.0).abs() <= 4.0 * f64::EPSILON);
    println!("Overlapping subplacement products cost {cost}");
    Ok(())
}
