//! Synthetic, deterministic microbenchmarks for explicit rank.
//!
//! Build and run from the repository root:
//! cargo build --locked --release --lib
//! rustc --edition 2024 -O tools/bench_explicit_rank.rs --extern tensor_geometry=target/release/libtensor_geometry.rlib -o target/explicit-rank-bench
//! ./target/explicit-rank-bench
use tensor_geometry::explicit::{DenseTensor, Field, Limits, SparseTensor};
use std::hint::black_box;
use std::time::{Duration, Instant};

fn sample(state: &mut u64) -> u64 {
    // SplitMix64's nonlinear output avoids the rank-64 artifact of filling
    // the matrix with successive low bits of a linear xorshift generator.
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

// Conventional one-byte-per-entry GF(2) reference. The benchmark includes
// conversion from the same existing i64 matrix in both paths.
fn byte_binary(a: &[i64], cols: usize) -> usize {
    let rows = a.len() / cols;
    let mut a: Vec<_> = a.iter().map(|value| (value & 1) as u8).collect();
    let mut rank = 0;
    for c in 0..cols {
        let Some(p) = (rank..rows).find(|&r| a[r * cols + c] != 0) else {
            continue;
        };
        if p != rank {
            for j in c..cols {
                a.swap(p * cols + j, rank * cols + j);
            }
        }
        let (_, active) = a.split_at_mut(rank * cols);
        let (pivot, below) = active.split_at_mut(cols);
        for row in below.chunks_exact_mut(cols) {
            if row[c] != 0 {
                for (x, &y) in row[c..].iter_mut().zip(&pivot[c..]) {
                    *x ^= y;
                }
            }
        }
        rank += 1;
        if rank == rows {
            break;
        }
    }
    rank
}

fn median(mut f: impl FnMut() -> usize, expected: usize, repeats: u32) -> Duration {
    assert_eq!(f(), expected);
    let mut times = Vec::new();
    for _ in 0..15 {
        let start = Instant::now();
        for _ in 0..repeats {
            assert_eq!(black_box(f()), expected);
        }
        times.push(start.elapsed() / repeats);
    }
    times.sort_unstable();
    times[times.len() / 2]
}

fn main() {
    let limits = Limits {
        max_work: 500_000_000,
        ..Limits::default()
    };
    let n = 384;
    let mut seed = 0x6327_c0db_ae86_d615;
    for distinct_rows in [n, 24] {
        let source: Vec<i64> = (0..n * distinct_rows)
            .map(|_| sample(&mut seed) as i64)
            .collect();
        let data: Vec<_> = (0..n)
            .flat_map(|r| source[(r % distinct_rows) * n..][..n].iter().copied())
            .collect();
        let matrix = DenseTensor::new(&[n, n], &data, limits)
            .unwrap()
            .flatten(&[true, false], limits)
            .unwrap();
        let expected = byte_binary(matrix.entries(), n);
        let scalar = median(|| byte_binary(black_box(matrix.entries()), n), expected, 3);
        let packed = median(
            || black_box(&matrix).rank(Field::F2, limits).unwrap(),
            expected,
            3,
        );
        let packed_bytes = n * n.div_ceil(64) * size_of::<u64>();
        println!(
            "F2 {n}x{n}, {distinct_rows} generated source rows, rank {expected}: packed {packed:?}, byte reference {scalar:?}, {:.2}x; scratch {packed_bytes} vs {} bytes",
            scalar.as_secs_f64() / packed.as_secs_f64(),
            n * n
        );
    }

    let n = 128;
    let entries: Vec<_> = (0..n).map(|i| ([97 * i, 73 * i], 1)).collect();
    let sparse = SparseTensor::new(&[20_000, 20_000], &entries, limits)
        .unwrap()
        .flatten(&[true, false], limits)
        .unwrap();
    let time = median(
        || black_box(&sparse).rank(Field::Rational, limits).unwrap(),
        n,
        200,
    );
    println!(
        "Q sparse 20000x20000, {n} disjoint entries: {time:?}, no elimination cells, at most {} bytes in two compact axis buffers",
        2 * n * size_of::<usize>()
    );

    let n = 96;
    let ternary: Vec<i64> = (0..n * n).map(|_| (sample(&mut seed) % 3) as i64).collect();
    let matrix = DenseTensor::new(&[n, n], &ternary, limits)
        .unwrap()
        .flatten(&[true, false], limits)
        .unwrap();
    let r = matrix.rank(Field::F3, limits).unwrap();
    println!(
        "F3 dense {n}x{n}, rank {r}: {:?}, {} bytes of elimination scratch",
        median(
            || black_box(&matrix).rank(Field::F3, limits).unwrap(),
            r,
            15
        ),
        n * n
    );

    let m = i64::MAX;
    let growth = [
        m,
        m - 1,
        m - 2,
        -(m - 4),
        m - 8,
        m - 14,
        m - 18,
        -(m - 24),
        m - 30,
    ];
    let matrix = DenseTensor::new(&[3, 3], &growth, limits)
        .unwrap()
        .flatten(&[true, false], limits)
        .unwrap();
    println!(
        "Q adversarial growth: {:?} (F2 on the same input: {:?})",
        matrix.rank(Field::Rational, limits),
        matrix.rank(Field::F2, limits)
    );
}
