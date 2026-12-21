//! Copy to a clean adelica consumer's src/main.rs. Run in release mode.
//! Reports process-hot medians for this one triangle; no general speed claim.

use tensor_geometry::Point;
use tensor_geometry::certified_costs::evaluate;
use tensor_geometry::expression::{Arena, BlockTerm, CertifiedGapLimits, Op, certified_two_term_gap};
use std::hint::black_box;
use std::num::{NonZeroU32, NonZeroU128};
use std::time::Instant;

fn median_ns<T>(repetitions: usize, mut run: impl FnMut() -> T) -> f64 {
    for _ in 0..3 {
        black_box(run());
    }
    let mut samples = [0.; 9];
    for sample in &mut samples {
        let start = Instant::now();
        for _ in 0..repetitions {
            black_box(run());
        }
        *sample = start.elapsed().as_secs_f64() * 1e9 / repetitions as f64;
    }
    samples.sort_by(f64::total_cmp);
    samples[4]
}

fn main() {
    let points = [(0., 0.), (3., 0.), (0., 4.)].map(|(x, y)| Point::new(x, y).unwrap());
    let mut arena = Arena::new(points.to_vec()).unwrap();
    let [a, b, c] = [
        arena.site(0).unwrap(),
        arena.site(1).unwrap(),
        arena.site(2).unwrap(),
    ];
    let full = arena.placement(&[a, b, c]).unwrap();
    let ab = arena.placement(&[a, b]).unwrap();
    let ac = arena.placement(&[a, c]).unwrap();
    let bit = Op::Diagonal {
        cardinality: NonZeroU32::new(2).unwrap(),
    };
    let ab = arena.push(ab, bit.clone()).unwrap();
    let ac = arena.push(ac, bit).unwrap();
    let ab = arena.push(full, Op::Lift { child: ab }).unwrap();
    let ac = arena.push(full, Op::Lift { child: ac }).unwrap();
    let root = arena
        .push(
            full,
            Op::BlockSum {
                terms: vec![
                    BlockTerm {
                        child: ab,
                        copies: NonZeroU128::MIN,
                    },
                    BlockTerm {
                        child: ac,
                        copies: NonZeroU128::MIN,
                    },
                ],
            },
        )
        .unwrap();
    let plan = arena.plan(&[root]).unwrap();
    let limits = CertifiedGapLimits::default();
    println!(
        "point estimate, reused plan: {:.1} ns",
        median_ns(500, || plan.evaluate().unwrap())
    );
    println!(
        "certified cost, reused plan: {:.1} ns",
        median_ns(50, || evaluate(&plan).unwrap())
    );
    println!(
        "certified gap, includes plan: {:.1} ns",
        median_ns(50, || certified_two_term_gap(&arena, root, limits).unwrap())
    );
}
