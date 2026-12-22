//! Time both complete κ analyzers on a deterministic, synthetic point cloud.
use std::{
    hint::black_box,
    time::{Duration, Instant},
};
use tensor_geometry::planar_kappa::{
    KappaMstLimits, KappaReferenceLimits, planar_kappa_mst, planar_kappa_reference,
};

fn median(mut f: impl FnMut()) -> Duration {
    f(); // warm-up
    let mut times = [Duration::ZERO; 7];
    for time in &mut times {
        let start = Instant::now();
        f();
        *time = start.elapsed();
    }
    times.sort_unstable();
    times[3]
}

fn main() {
    let mut state = 0x5028_u32;
    let mut draw = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state % 20_001) as i32 - 10_000
    };
    let cloud: Vec<_> = (0..64).map(|_| (draw(), draw())).collect();
    let reference_limits = KappaReferenceLimits {
        max_sites: 32,
        max_cells: 512,
        max_work: 20_000_000,
    };
    for n in [8, 16, 24, 32, 48, 64] {
        let points = &cloud[..n];
        let mst_limits = KappaMstLimits::default();
        let same = planar_kappa_mst(points, mst_limits).unwrap();
        let ms = median(|| {
            black_box(planar_kappa_mst(black_box(points), mst_limits).unwrap());
        });
        if n <= reference_limits.max_sites {
            assert_eq!(
                same,
                planar_kappa_reference(points, reference_limits).unwrap()
            );
            let reference = median(|| {
                black_box(planar_kappa_reference(black_box(points), reference_limits).unwrap());
            });
            println!(
                "n={n:2}: {:5} cuts; reference {reference:?}, sweep {ms:?}, {:.2}x",
                same.cuts.len(),
                reference.as_secs_f64() / ms.as_secs_f64()
            );
        } else {
            println!(
                "n={n:2}: {:5} cuts; sweep {ms:?}; beyond reference cap",
                same.cuts.len()
            );
        }
    }
}
