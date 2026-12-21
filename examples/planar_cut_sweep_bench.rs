//! Reproducible, generated benchmark. Timings are local, not CI assertions.

use std::hint::black_box;
use std::time::{Duration, Instant};

use tensor_geometry::Point;
use tensor_geometry::planar_cuts::{
    PlanarCut, PlanarCutBudget, PlanarCutSeparation, planar_cut_measure, planar_cuts,
};

const REPEATS: usize = 5;

fn point(x: f64, y: f64) -> Point {
    Point::new(x, y).unwrap()
}

fn cloud(n: usize) -> Vec<Point> {
    let mut state = 39173_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        ((state >> 44) as u32) as f64
    };
    (0..n).map(|_| point(next(), next())).collect()
}

fn grid(side: usize) -> Vec<Point> {
    (0..side)
        .flat_map(|x| (0..side).map(move |y| point(x as f64, y as f64)))
        .collect()
}

fn line(n: usize) -> Vec<Point> {
    (0..n).map(|i| point(i as f64, i as f64)).collect()
}

fn sweep(points: &[Point]) -> Vec<PlanarCut> {
    let n = points.len();
    let pairs = n * (n - 1) / 2;
    planar_cuts(
        points,
        PlanarCutBudget {
            max_pairs: pairs,
            max_mask_entries: n * (n - 1 + pairs),
        },
    )
    .unwrap()
}

fn exhaustive(points: &[Point]) -> Vec<PlanarCut> {
    let n = points.len();
    let mut cuts = Vec::new();
    for mask in 1..1 << (n - 1) {
        let side: Vec<_> = (0..n)
            .map(|i| i > 0 && mask & (1 << (i - 1)) != 0)
            .collect();
        let measure = planar_cut_measure(points, &side, n * n).unwrap();
        if measure.separation == PlanarCutSeparation::Strict {
            cuts.push(PlanarCut { side, measure });
        }
    }
    cuts.sort_unstable_by(|a, b| a.side.cmp(&b.side));
    cuts
}

fn assert_same(a: &[PlanarCut], b: &[PlanarCut]) {
    assert_eq!(a.len(), b.len());
    for (a, b) in a.iter().zip(b) {
        assert_eq!(a.side, b.side);
        let x = a.measure.estimated_mass.unwrap();
        let y = b.measure.estimated_mass.unwrap();
        assert!((x / y - 1.0).abs() <= 2e-12, "{x} vs {y}");
    }
}

fn timed(run: impl FnOnce() -> Vec<PlanarCut>) -> Duration {
    let start = Instant::now();
    let cuts = black_box(run());
    let elapsed = start.elapsed();
    drop(cuts);
    elapsed
}

fn median(samples: &mut [Duration]) -> f64 {
    samples.sort_unstable();
    samples[samples.len() / 2].as_secs_f64() * 1000.0
}

fn main() {
    println!("fixture,sites,cuts,sweep_ms,exhaustive_ms; medians of {REPEATS}");
    for (name, points, verify_exhaustive) in [
        ("cloud-tiny", cloud(2), true),
        ("cloud-small", cloud(8), true),
        ("cloud-medium", cloud(12), true),
        ("grid-small", grid(3), true),
        ("cloud-64", cloud(64), false),
        ("cloud-160", cloud(160), false),
        ("grid-144", grid(12), false),
        ("line-160", line(160), false),
    ] {
        let got = sweep(&points);
        if verify_exhaustive {
            assert_same(&got, &exhaustive(&points));
        }
        if name.starts_with("line") {
            assert_eq!(got.len(), points.len() - 1);
            for cut in &got {
                assert!((cut.measure.estimated_mass.unwrap() - 2.0_f64.sqrt()).abs() < 3e-15);
            }
        }
        let mut a = Vec::new();
        let mut b = Vec::new();
        for trial in 0..REPEATS {
            if verify_exhaustive && trial & 1 == 0 {
                b.push(timed(|| exhaustive(&points)));
            }
            a.push(timed(|| sweep(&points)));
            if verify_exhaustive && trial & 1 != 0 {
                b.push(timed(|| exhaustive(&points)));
            }
        }
        let sweep_ms = median(&mut a);
        let baseline = if b.is_empty() {
            String::from("-")
        } else {
            format!("{:.6}", median(&mut b))
        };
        println!(
            "{name},{},{},{sweep_ms:.6},{baseline}",
            points.len(),
            got.len()
        );
    }
}
