use std::hint::black_box;
use std::num::NonZeroU128;
use std::time::Instant;
use tensor_geometry::{
    Point, TensorProduct, spectral_counted_direct_sum_cost, spectral_direct_sum_cost,
};

fn sample(batch_size: usize, mut run: impl FnMut() -> f64) -> f64 {
    let start = Instant::now();
    for _ in 0..batch_size {
        black_box(run());
    }
    start.elapsed().as_secs_f64() * 1e9 / batch_size as f64
}

fn main() {
    let sites = [Point::new(0., 0.).unwrap(), Point::new(3., 0.).unwrap()];
    let mut left = TensorProduct::new(sites);
    let mut right = TensorProduct::new(sites);
    left.add_index(&[0, 1], 2).unwrap();
    right.add_index(&[0, 1], 7).unwrap();

    let copies = 4096;
    let expanded: Vec<_> = std::iter::repeat_n(left.clone(), copies)
        .chain(std::iter::repeat_n(right.clone(), copies))
        .collect();
    let count = NonZeroU128::new(copies as u128).unwrap();
    let condensed = [(&left, count), (&right, count)];
    let explicit = || spectral_direct_sum_cost(black_box(&expanded)).unwrap();
    let counted = || spectral_counted_direct_sum_cost(black_box(&condensed)).unwrap();
    let expected = 3. * ((copies * 9) as f64).log2();
    assert!((explicit() - expected).abs() <= 2. * f64::EPSILON * expected);
    assert!((counted() - expected).abs() <= 2. * f64::EPSILON * expected);

    let mut explicit_time = Vec::new();
    let mut counted_time = Vec::new();
    for trial in 0..9 {
        if trial % 2 == 0 {
            explicit_time.push(sample(40, explicit));
            counted_time.push(sample(20_000, counted));
        } else {
            counted_time.push(sample(20_000, counted));
            explicit_time.push(sample(40, explicit));
        }
    }
    explicit_time.sort_by(f64::total_cmp);
    counted_time.sort_by(f64::total_cmp);
    println!(
        "{} full blocks, two distinct summands; construction untimed; 9 alternating trials",
        expanded.len()
    );
    println!("explicit median: {:.1} ns / evaluation", explicit_time[4]);
    println!("counted median:  {:.1} ns / evaluation", counted_time[4]);
}
