//! Focused projection-gap output benchmark. Run with `cargo run --release
//! --example projection_gap_perf -- 9` (argument = number of samples).

use tensor_geometry::{Direction, Point, TensorProduct};
use std::{hint::black_box, time::Instant};

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    sites: usize,
    indices: usize,
    max_support: usize,
    group: usize,
}

const CASES: [Case; 10] = [
    Case {
        name: "small-sparse",
        sites: 16,
        indices: 32,
        max_support: 4,
        group: 1,
    },
    Case {
        name: "small-dense",
        sites: 16,
        indices: 64,
        max_support: 15,
        group: 1,
    },
    Case {
        name: "medium-sparse",
        sites: 64,
        indices: 256,
        max_support: 4,
        group: 1,
    },
    Case {
        name: "medium-dense",
        sites: 64,
        indices: 256,
        max_support: 60,
        group: 1,
    },
    Case {
        name: "large-sparse",
        sites: 512,
        indices: 2_048,
        max_support: 4,
        group: 1,
    },
    Case {
        name: "large-dense",
        sites: 512,
        indices: 768,
        max_support: 480,
        group: 1,
    },
    Case {
        name: "large-tied",
        sites: 512,
        indices: 2_048,
        max_support: 4,
        group: 64,
    },
    Case {
        name: "large-tie-tail",
        sites: 512,
        indices: 2_048,
        max_support: 4,
        group: 32,
    },
    Case {
        name: "large-few",
        sites: 512,
        indices: 4,
        max_support: 2,
        group: 1,
    },
    Case {
        name: "large-empty",
        sites: 512,
        indices: 0,
        max_support: 2,
        group: 1,
    },
];

fn tensor(c: Case) -> TensorProduct {
    let n = c.sites;
    let mut at_position = vec![0; n];
    let mut t = TensorProduct::new(
        (0..n)
            .map(|id| {
                let pos = id.wrapping_mul(197) % n; // bijection for these power-of-two sizes
                at_position[pos] = id;
                Point::new((pos / c.group) as f64, (id % 17) as f64).unwrap()
            })
            .collect::<Vec<_>>(),
    );
    let mut rng = 43u64;
    let mut next = || {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (rng >> 32) as usize
    };
    for index in 0..c.indices {
        let start = next() % n;
        let size = 2 + next() % (c.max_support - 1);
        let ids = (0..size)
            .map(|offset| at_position[(start + offset) % n])
            .collect::<Vec<_>>();
        let cardinality = 1 + (index % 17) as u32;
        t.add_index(&ids, cardinality).unwrap();
    }
    t
}

fn mix(value: &mut u64, x: u64) {
    *value = value.rotate_left(11).wrapping_mul(1_000_003) ^ x;
}

fn output(t: &TensorProduct, d: Direction, limit: usize) -> (usize, usize, u64) {
    let mut count = 0;
    let mut factors = 0;
    let mut digest = 1;
    for gap in t.projection_gaps(d).take(limit) {
        count += 1;
        factors += gap.rank.factors().len();
        for x in [
            gap.endpoints.0 as u64,
            gap.endpoints.1 as u64,
            gap.left_count as u64,
            gap.width.map_or(u64::MAX, f64::to_bits),
            gap.rank.factors().len() as u64,
        ] {
            mix(&mut digest, x);
        }
        for &factor in gap.rank.factors() {
            mix(&mut digest, u64::from(factor));
        }
    }
    (count, factors, digest)
}

fn main() {
    let arg = std::env::args().nth(1);
    let samples = arg.as_deref().map_or(9, |s| s.parse::<usize>().unwrap());
    assert!(samples >= 3);
    let direction = Direction::new(1.0, 0.0).unwrap();
    println!("case,mode,gaps,factors,digest,median_ns");
    for c in CASES {
        let t = tensor(c);
        for (mode, limit) in [
            ("first", 1),
            ("prefix8", 8),
            ("prefix9", 9),
            ("all", usize::MAX),
        ] {
            let (gaps, factors, digest) = output(&t, direction, limit);
            let reps = if mode == "all" && c.sites > 128 {
                6
            } else {
                64
            };
            let mut timings = Vec::with_capacity(samples);
            for _ in 0..samples {
                let start = Instant::now();
                for _ in 0..reps {
                    for gap in black_box(&t)
                        .projection_gaps(black_box(direction))
                        .take(limit)
                    {
                        black_box(gap);
                    }
                }
                timings.push(start.elapsed().as_nanos() / reps);
            }
            timings.sort_unstable();
            println!(
                "{},{mode},{gaps},{factors},{digest:016x},{}",
                c.name,
                timings[samples / 2]
            );
        }
    }
}
