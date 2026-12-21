//! Reproduce a small cut-scan benchmark with analytically known extrema.
//!
//! Run with `cargo run --release --example cut_scan`. Timing includes the
//! scan and witness construction but excludes graph creation and validation.
use std::time::{Duration, Instant};
use tensor_geometry::{Point, TensorProduct};

fn cycle(n: usize, copies: usize) -> TensorProduct {
    let sites: Vec<_> = (0..n).map(|i| Point::new(i as f64, 0.).unwrap()).collect();
    let mut tensor = TensorProduct::new(sites);
    for i in 0..n {
        for _ in 0..copies {
            tensor.add_index(&[i, (i + 1) % n], 2).unwrap();
        }
    }
    tensor
}

fn main() {
    for (n, copies) in [(12, 1), (16, 1), (20, 1), (12, 64)] {
        let tensor = cycle(n, copies);
        let mut times = [Duration::ZERO; 5];
        for elapsed in &mut times {
            let start = Instant::now();
            let result = tensor.cut_extrema(524_287).unwrap().unwrap();
            *elapsed = start.elapsed();

            // Every nontrivial cut crosses at least two cycle edges.
            // Alternating the sites crosses all n edges of an even cycle.
            for (cut, edges) in [(result.minimum, 2), (result.maximum, n)] {
                assert_eq!(cut.rank.factors(), vec![2; copies * edges]);
                let rank = tensor.cut_rank(&cut.side).unwrap();
                assert_eq!(rank.factors(), cut.rank.factors());
            }
        }
        times.sort();
        println!(
            "{n} sites, {copies} copies, {} cuts, median {:?}",
            tensor.cut_count().unwrap(),
            times[2]
        );
    }
}
