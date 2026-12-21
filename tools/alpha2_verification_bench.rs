//! Run as the main target of a consumer pinned to the exact alpha.2 candidate.
//! Usage: cargo run --release --locked -- 9
//! Deterministic heterogeneous-support minimum search and geometric sweep.

use tensor_geometry::{
    MinCutLimits, Point, TensorProduct,
    planar_cuts::{PlanarCutBudget, planar_cuts},
};
use std::hint::black_box;
use std::time::Instant;

fn median_ns(samples: usize, mut run: impl FnMut()) -> u128 {
    for _ in 0..2 {
        run();
    }
    let mut values: Vec<_> = (0..samples)
        .map(|_| {
            let start = Instant::now();
            run();
            start.elapsed().as_nanos()
        })
        .collect();
    values.sort_unstable();
    values[samples / 2]
}

fn hypergraph(n: usize) -> TensorProduct {
    let point = Point::new(0.0, 0.0).unwrap();
    let mut tensor = TensorProduct::new(vec![point; n]);
    for i in 0..n {
        tensor
            .add_index(&[i, (i + 1) % n], 2 + (i as u32 % 7))
            .unwrap();
        tensor
            .add_index(&[i, (i + 2) % n, (i + 5) % n], 2 + (i as u32 % 11))
            .unwrap();
        tensor
            .add_index(
                &[i, (i + 3) % n, (i + 8) % n, (i + 13) % n],
                3 + (i as u32 % 13),
            )
            .unwrap();
    }
    tensor
}

fn point_set(distinct: usize, repetitions: usize) -> Vec<Point> {
    (0..repetitions)
        .flat_map(|_| {
            (0..distinct).map(|i| {
                let x = i as f64;
                let y = ((i * i * i + 7919 * i) % 2003) as f64;
                Point::new(x, y).unwrap()
            })
        })
        .collect()
}

fn main() {
    let samples = std::env::args().nth(1).map_or(9, |s| s.parse().unwrap());
    assert!((3..=99).contains(&samples));
    let limits = MinCutLimits {
        max_work: 100_000_000,
        ..MinCutLimits::default()
    };
    println!("minimum: sites,supports,minimum_only_ns,exhaustive_both_ns");
    for n in [15, 18, 40] {
        let t = hypergraph(n);
        let got = t.minimum_cut(limits).unwrap().unwrap();
        let fast = median_ns(samples, || {
            black_box(t.minimum_cut(limits).unwrap());
        });
        if n <= 18 {
            let max = t.cut_count().unwrap();
            let want = t.cut_extrema(max).unwrap().unwrap();
            assert_eq!(got.side, want.minimum.side);
            assert_eq!(got.rank.factors(), want.minimum.rank.factors());
            let exhaustive = median_ns(samples, || {
                black_box(t.cut_extrema(max).unwrap());
            });
            println!("{n},{},{fast},{exhaustive}", 3 * n);
        } else {
            assert_eq!(got.rank.factors(), t.cut_rank(&got.side).unwrap().factors());
            println!("{n},{},{fast},not-run", 3 * n);
        }
    }

    println!("planar: sites,distinct,strict_cuts,sweep_ns");
    for (distinct, repetitions) in [(16, 1), (32, 1), (64, 1), (8, 8)] {
        let sites = point_set(distinct, repetitions);
        let budget = PlanarCutBudget {
            max_pairs: 4_096,
            max_mask_entries: 262_144,
        };
        let cuts = planar_cuts(&sites, budget).unwrap();
        assert!(cuts.iter().all(|row| row.measure.estimated_mass.is_some()));
        if repetitions > 1 {
            assert!(cuts.iter().all(|row| {
                row.side
                    .chunks(distinct)
                    .all(|chunk| chunk == &row.side[..distinct])
            }));
        }
        let elapsed = median_ns(samples, || {
            black_box(planar_cuts(&sites, budget).unwrap());
        });
        println!("{},{distinct},{},{elapsed}", sites.len(), cuts.len());
    }
}
