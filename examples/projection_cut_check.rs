//! Run with cargo run --example projection_cut_check.
use tensor_geometry::{Direction, Point, TensorProduct};

fn main() -> Result<(), tensor_geometry::TensorError> {
    let sites = [(0., 0.), (3., 0.), (0., 4.)].map(|(x, y)| Point::new(x, y).unwrap());
    let mut t = TensorProduct::new(sites);
    t.add_index(&[0, 1, 2], 2)?;
    t.add_index(&[0, 1], 4)?;

    for (x, y, expected) in [(1., 0., 9.), (0., 1., 4.), (1., 1., 10. / 2_f64.sqrt())] {
        let d = Direction::new(x, y).unwrap();
        let direct = t.directional_cost(d).unwrap();
        let swept = t.swept_cost(d).unwrap();
        println!("direction ({x}, {y})   direct {direct:.8}   swept {swept:.8}");
        for gap in t.projection_gaps(d) {
            println!(
                "  sites {:?}   width {:.8}   rank {}   cost {:.8}",
                gap.endpoints,
                gap.width.unwrap(),
                gap.rank.checked_value().unwrap(),
                gap.contribution().unwrap()
            );
        }
        assert!((direct - expected).abs() < 1e-12 && (swept - expected).abs() < 1e-12);
    }
    let reference = t.geometric_cost().unwrap();
    assert_eq!(reference, 12.);
    println!("hull cost {reference}");
    for steps in [8, 64, 512, 4096] {
        let estimate = t.midpoint_cost(steps).unwrap();
        println!(
            "{steps:4} angles   estimate {estimate:.10}   absolute error {:.3e}",
            (estimate - reference).abs()
        );
    }
    Ok(())
}
