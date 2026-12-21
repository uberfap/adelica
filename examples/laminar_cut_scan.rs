//! Synthetic public-API comparison, not a general-expression benchmark.
use std::{
    hint::black_box,
    num::NonZeroU32,
    time::{Duration, Instant},
};
use tensor_geometry::{
    Point,
    expression::{
        Arena, ExactInvariant, InvariantLimits, LaminarMinRankLimits, NodeId, Op,
        expression_cut_rank, expression_minimum_rank_laminar,
    },
};

fn cluster(arena: &mut Arena, sites: &[usize]) -> NodeId {
    let ids = sites
        .iter()
        .map(|&i| arena.site(i).unwrap())
        .collect::<Vec<_>>();
    let placement = arena.placement(&ids).unwrap();
    let diagonal = arena
        .push(
            placement,
            Op::Diagonal {
                cardinality: NonZeroU32::new(2).unwrap(),
            },
        )
        .unwrap();
    if sites.len() == 1 {
        return diagonal;
    }
    let middle = sites.len() / 2;
    let left = cluster(arena, &sites[..middle]);
    let right = cluster(arena, &sites[middle..]);
    arena
        .push(
            placement,
            Op::Product {
                children: vec![diagonal, left, right],
            },
        )
        .unwrap()
}

fn median(samples: &mut [Duration]) -> Duration {
    samples.sort_unstable();
    samples[samples.len() / 2]
}

fn run(n: usize) {
    let mut arena =
        Arena::new((0..n).map(|i| Point::new(i as f64, 0.0).unwrap()).collect()).unwrap();
    let root = cluster(&mut arena, &(0..n).collect::<Vec<_>>());
    let plan = arena.plan(&[root]).unwrap();
    let mut laminar_times = [Duration::ZERO; 7];
    let mut exhaustive_times = [Duration::ZERO; 3];
    let exact = || {
        expression_minimum_rank_laminar(&plan, LaminarMinRankLimits::default())
            .unwrap()
            .unwrap()
    };
    let expected = exact();
    for elapsed in &mut laminar_times {
        let start = Instant::now();
        black_box(exact());
        *elapsed = start.elapsed();
    }
    let mut side = vec![false; n];
    for elapsed in &mut exhaustive_times {
        let start = Instant::now();
        let mut best: Option<(ExactInvariant, usize)> = None;
        for mask in 1..(1usize << (n - 1)) {
            for (i, flag) in side[1..].iter_mut().enumerate() {
                *flag = (mask >> i) & 1 == 1;
            }
            let rank =
                expression_cut_rank(&arena, root, &side, InvariantLimits::default()).unwrap();
            if best.as_ref().is_none_or(|(old, _)| rank < *old) {
                best = Some((rank, mask));
            }
        }
        let (rank, mask) = black_box(best.unwrap());
        *elapsed = start.elapsed();
        assert_eq!(rank, expected.rank);
        for (i, &flag) in expected.side[1..].iter().enumerate() {
            assert_eq!(flag, (mask >> i) & 1 == 1);
        }
    }
    println!(
        "{n:>2} sites: {:>2} laminar cuts / {:>6} exhaustive cuts; medians {:?} / {:?}",
        expected.candidates_evaluated,
        (1usize << (n - 1)) - 1,
        median(&mut laminar_times),
        median(&mut exhaustive_times)
    );
}

fn main() {
    for n in [12, 16, 18] {
        run(n);
    }
}
