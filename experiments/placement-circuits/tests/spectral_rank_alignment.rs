use adelica::Point;
use adelica_placement_circuits_experiment::{
    Arena, BlockTerm, InvariantLimits, Op, expression_cut_rank,
};
use std::num::{NonZeroU32, NonZeroU128};

#[test]
fn triangle_cut_integral_distinguishes_proportional_and_mixed_profiles() {
    // At three distinct non-collinear sites, every proper projected cut
    // separates exactly one of the sites from the other two. Its integrated
    // weight w_i satisfies d_ij = w_i + w_j by measuring the two-site wire.
    // Derive the weights directly here, without the production projection
    // sweep or the numerical spectrum recurrence.
    let points = [(0., 0.), (3., 4.), (7., 2.)].map(|(x, y)| Point::new(x, y).unwrap());
    let dist = |i: usize, j: usize| {
        let (x, y) = points[i].coordinates();
        let (u, v) = points[j].coordinates();
        (x - u).hypot(y - v)
    };
    let weights: [f64; 3] = std::array::from_fn(|i| {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        (dist(i, j) + dist(i, k) - dist(j, k)) / 2.0
    });
    let mut arena = Arena::new(points.to_vec()).unwrap();
    let a = arena.site(0).unwrap();
    let b = arena.site(1).unwrap();
    let c = arena.site(2).unwrap();
    let ab = arena.placement(&[a, b]).unwrap();
    let bc = arena.placement(&[b, c]).unwrap();
    let all = arena.placement(&[a, b, c]).unwrap();
    let bit = || Op::Diagonal {
        cardinality: NonZeroU32::new(2).unwrap(),
    };
    let left = arena.push(ab, bit()).unwrap();
    let right = arena.push(bc, bit()).unwrap();
    let left = arena.push(all, Op::Lift { child: left }).unwrap();
    let right = arena.push(all, Op::Lift { child: right }).unwrap();
    let term = |child, q| BlockTerm {
        child,
        copies: NonZeroU128::new(q).unwrap(),
    };
    let proportional = arena
        .push(
            all,
            Op::BlockSum {
                terms: vec![term(left, 2)],
            },
        )
        .unwrap();
    let mixed = arena
        .push(
            all,
            Op::BlockSum {
                terms: vec![term(left, 1), term(right, 1)],
            },
        )
        .unwrap();
    let profile = |id| {
        std::array::from_fn(|i| {
            let mut flags = [false; 3];
            flags[i] = true;
            expression_cut_rank(&arena, id, &flags, InvariantLimits::default())
                .unwrap()
                .checked_value()
                .unwrap()
        })
    };
    let integral = |ranks: [u128; 3]| {
        weights
            .into_iter()
            .zip(ranks)
            .map(|(w, r)| w * (r as f64).log2())
            .sum::<f64>()
    };
    let same_profile = profile(proportional);
    let mixed_profile = profile(mixed);
    assert_eq!(same_profile, [4, 4, 2]);
    assert_eq!(mixed_profile, [3, 4, 3]);
    let exact = arena.evaluate(proportional).unwrap();
    assert!((integral(same_profile) - exact).abs() <= 1e-13);
    // The independently audited upper bound is strict when two child
    // rank profiles are not proportional on positive-weight cuts.
    assert!(integral(mixed_profile) - arena.evaluate(mixed).unwrap() > 0.01);
}
