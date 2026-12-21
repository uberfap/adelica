//! Reproducible synthetic cycle scaling: cargo run --release --example min_cut_scale
use tensor_geometry::{MinCutLimits, Point, TensorProduct};
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

fn median(count: usize, mut run: impl FnMut()) -> Duration {
    run(); // Warm up outside the measured trials.
    let mut trials: Vec<_> = (0..count)
        .map(|_| {
            let start = Instant::now();
            run();
            start.elapsed()
        })
        .collect();
    trials.sort_unstable();
    trials[count / 2]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("sites  minimum_only_median_ms  exhaustive_both_median_ms");
    for n in [12, 16, 20, 32, 64, 128] {
        let mut tensor = TensorProduct::new(vec![Point::new(0.0, 0.0).unwrap(); n]);
        for i in 0..n {
            tensor.add_index(&[i, (i + 1) % n], if i < 2 { 2 } else { 3 + i as u32 % 3 })?;
        }
        let limits = MinCutLimits {
            max_work: 100_000_000,
            ..MinCutLimits::default()
        };
        let expected: Vec<_> = (0..n).map(|site| site == 1).collect();
        let cut = tensor.minimum_cut(limits)?.unwrap();
        assert_eq!(cut.side, expected);
        assert_eq!(cut.rank.checked_value(), Some(4));
        let fast = median(7, || {
            black_box(tensor.minimum_cut(limits).unwrap().unwrap());
        });
        if n <= 20 {
            let count = tensor.cut_count().unwrap();
            let exhaustive = tensor.cut_extrema(count)?.unwrap();
            assert_eq!(exhaustive.minimum.side, expected);
            assert_eq!(exhaustive.minimum.rank.factors(), cut.rank.factors());
            let slow = median(7, || {
                black_box(tensor.cut_extrema(count).unwrap().unwrap());
            });
            println!(
                "{n:>5} {:>23.3} {:>25.3}",
                fast.as_secs_f64() * 1000.,
                slow.as_secs_f64() * 1000.
            );
        } else {
            println!(
                "{n:>5} {:>23.3} {:>25}",
                fast.as_secs_f64() * 1000.,
                "not run"
            );
        }
    }
    Ok(())
}
