use adelica::explicit::{Field, Limits, SparseMatrix, SparseTensor};
use adelica_scalable_exact_rank_experiment::{LimitsForAnalysis, Strategy, rank};
use std::fmt::Debug;
use std::hint::black_box;
use std::time::{Duration, Instant};

fn matrix(rows: usize, columns: usize, values: &[([usize; 2], i64)]) -> SparseMatrix {
    let limits = Limits::default();
    SparseTensor::new(&[rows, columns], values, limits)
        .unwrap()
        .flatten(&[true, false], limits)
        .unwrap()
}

fn blocked(n: usize, width: usize) -> SparseMatrix {
    let entries: Vec<_> = (0..n)
        .flat_map(|k| {
            (0..width).flat_map(move |a| {
                (0..width).map(move |b| {
                    let r = a * n + k;
                    let c = b * n + k;
                    let v = if a == b { width as i64 + 2 } else { 1 };
                    ([2 * r, 3 * c], v)
                })
            })
        })
        .collect();
    matrix(2 * n * width, 3 * n * width, &entries)
}

fn band(n: usize, cycle: bool) -> SparseMatrix {
    let mut entries = Vec::new();
    for i in 0..n {
        entries.push(([i, i], 1));
        if cycle || i + 1 < n {
            entries.push(([i, (i + 1) % n], 1));
        }
    }
    matrix(n, n, &entries)
}

fn weighted_cycle(n: usize) -> SparseMatrix {
    let weights: Vec<_> = (0..n).map(|i| 101 + 2 * (i % 31) as i64).collect();
    let mut entries = Vec::new();
    for i in 0..n {
        entries.push(([i, i], weights[i]));
        entries.push(([i, (i + 1) % n], weights[n - 1 - i]));
    }
    matrix(n, n, &entries)
}

fn chorded_cycle(n: usize) -> SparseMatrix {
    let mut entries = Vec::new();
    for i in 0..n {
        for offset in [0, 1, 2] {
            entries.push(([i, (i + offset) % n], 1));
        }
    }
    matrix(n, n, &entries)
}

fn sample<T: Copy + Debug + Eq>(mut run: impl FnMut() -> T, expected: T, repeats: u32) -> Duration {
    let start = Instant::now();
    for _ in 0..repeats {
        assert_eq!(black_box(run()), expected);
    }
    start.elapsed() / repeats
}

fn bench(title: &str, m: &SparseMatrix, field: Field, repeats: u32, expected: Option<usize>) {
    let l = LimitsForAnalysis::default();
    let modes = [
        Strategy::Components,
        Strategy::PeelAndComponents,
        Strategy::PeelCyclesAndComponents,
    ];
    let alpha = || black_box(m).rank(field, l.backend);
    let alternative = |i| rank(black_box(m), field, modes[i], l);
    let a = alpha();
    let g = [alternative(0), alternative(1), alternative(2)];
    let mut times: [Vec<Duration>; 4] = std::array::from_fn(|_| Vec::new());
    // Take one sample of each mode per round, rotating order. All paths
    // are warmed equally and no mode monopolizes one wall-clock interval.
    for i in 0..15 {
        for step in 0..4 {
            let mode = (i + step) % 4;
            let elapsed = if mode == 0 {
                sample(alpha, a, repeats)
            } else {
                sample(|| alternative(mode - 1), g[mode - 1], repeats)
            };
            times[mode].push(elapsed);
        }
    }
    times.iter_mut().for_each(|samples| samples.sort_unstable());
    let medians = times.map(|samples| samples[samples.len() / 2]);
    if let Some(expected) = expected {
        assert_eq!(
            g[2].unwrap().rank,
            expected,
            "{title} must exercise the new exact path"
        );
    }
    let t = medians[0];
    println!("{title}: built-in {a:?}, {t:?}");
    for ((mode, g), elapsed) in modes.into_iter().zip(g).zip(medians[1..].iter().copied()) {
        if let (Ok(x), Ok(y)) = (a, g) {
            assert_eq!(x, y.rank);
        }
        if let (Some(x), Ok(y)) = (expected, g) {
            assert_eq!(x, y.rank);
        }
        if let Ok(r) = g {
            print!(
                "  {mode:?}: rank={}, {elapsed:?}; leaf={}, blocks={}, peak cells={}, total cells={}, analysis bytes={}, cycles={}, product bits={}",
                r.rank,
                r.leaf_pivots,
                r.residual_components,
                r.peak_block_cells,
                r.total_block_cells,
                r.analysis_bytes,
                r.cycle_components,
                r.peak_product_bits,
            );
            if a.is_ok() {
                print!(
                    ", {:.2}x vs built-in",
                    t.as_secs_f64() / elapsed.as_secs_f64()
                );
            }
            println!();
        } else {
            println!("  {mode:?}: {g:?}, {elapsed:?}");
        }
    }
}

fn main() {
    bench(
        "64 interleaved 8x8 blocks over Q",
        &blocked(64, 8),
        Field::Rational,
        4,
        Some(512),
    );
    bench(
        "512 interleaved 8x8 blocks over Q",
        &blocked(512, 8),
        Field::Rational,
        2,
        Some(4096),
    );
    bench(
        "512-vertex-per-side open chain over Q",
        &band(512, false),
        Field::Rational,
        4,
        Some(512),
    );
    bench(
        "16,384-vertex-per-side open chain over Q",
        &band(16_384, false),
        Field::Rational,
        2,
        Some(16_384),
    );
    bench(
        "512-vertex-per-side cycle over F2",
        &band(512, true),
        Field::F2,
        4,
        Some(511),
    );
    bench(
        "16,384-vertex-per-side cycle over F2",
        &band(16_384, true),
        Field::F2,
        2,
        Some(16_383),
    );
    bench(
        "16,384-vertex-per-side cycle over Q, aligned weights",
        &band(16_384, true),
        Field::Rational,
        2,
        Some(16_383),
    );
    bench(
        "512-vertex-per-side cycle over Q, permuted odd weights",
        &weighted_cycle(512),
        Field::Rational,
        4,
        Some(511),
    );
    bench(
        "512-vertex-per-side chorded cycle over F2 (not a simple cycle)",
        &chorded_cycle(512),
        Field::F2,
        4,
        None,
    );
}
