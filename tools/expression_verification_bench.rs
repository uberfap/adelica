//! Copy to src/main.rs of a consumer pinned to the candidate package.
//! Run: cargo run --release --locked -- 9
//! Timings are process-hot whole API calls using the named workloads.

use tensor_geometry::{
    Point,
    expression::{
        Arena, BlockTerm, InvariantError, InvariantLimits, NodeId, Op, expression_cut_rank,
    },
};
use std::{
    hint::black_box,
    num::{NonZeroU32, NonZeroU128},
    time::Instant,
};

type Case = (&'static str, Arena, Vec<NodeId>, usize, f64, bool);

fn make_arena() -> (Arena, tensor_geometry::expression::PlacementId) {
    let a = Point::new(0.0, 0.0).unwrap();
    let b = Point::new(3.0, 4.0).unwrap();
    let mut arena = Arena::new(vec![a, b]).unwrap();
    let placement = arena
        .placement(&[arena.site(0).unwrap(), arena.site(1).unwrap()])
        .unwrap();
    (arena, placement)
}

fn binary() -> Op {
    Op::Diagonal {
        cardinality: NonZeroU32::new(2).unwrap(),
    }
}

fn copies(n: u128) -> NonZeroU128 {
    NonZeroU128::new(n).unwrap()
}

fn deep() -> Case {
    let (mut arena, p) = make_arena();
    let mut root = arena.push(p, binary()).unwrap();
    for _ in 0..8_192 {
        root = arena.push(p, Op::Lift { child: root }).unwrap();
    }
    ("deep-lifts", arena, vec![root], 8_193, 5., false)
}

fn wide() -> Case {
    let (mut arena, p) = make_arena();
    let terms = (0..4096)
        .map(|_| BlockTerm {
            child: arena.push(p, binary()).unwrap(),
            copies: copies(1),
        })
        .collect();
    let root = arena.push(p, Op::BlockSum { terms }).unwrap();
    ("wide-blocks", arena, vec![root], 4_097, 65., false)
}

fn sparse() -> Case {
    let (mut arena, p) = make_arena();
    for _ in 0..16_384 {
        arena.push(p, Op::Unit).unwrap();
    }
    let a = arena.push(p, binary()).unwrap();
    let b = arena.push(p, Op::Lift { child: a }).unwrap();
    for _ in 0..16_384 {
        arena.push(p, Op::Unit).unwrap();
    }
    ("sparse-multi-root", arena, vec![b, a, b], 2, 5., false)
}

fn power() -> Case {
    let (mut arena, p) = make_arena();
    let leaf = arena.push(p, binary()).unwrap();
    let exponent = (1_u128 << 99) + 3;
    let root = arena
        .push(
            p,
            Op::Power {
                child: leaf,
                copies: copies(exponent),
            },
        )
        .unwrap();
    (
        "compressed-power-over-exact-budget",
        arena,
        vec![root],
        2,
        5. * exponent as f64,
        true,
    )
}

fn time(samples: usize, mut run: impl FnMut()) -> u128 {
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

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .map_or(9, |s| s.parse().expect("number of samples"));
    assert!(n >= 3);
    println!(
        "case,total_nodes,reachable_nodes,roots,plan_ns,cached_eval_ns,exact_rank_ns,first_value_bits,exact_budget_rejects"
    );
    for (name, arena, roots, expected_visits, expected_value, exact_budget_rejects) in
        [deep(), wide(), sparse(), power()]
    {
        let plan = arena.plan(&roots).unwrap();
        assert_eq!(plan.roots(), roots);
        assert_eq!(plan.node_ids().len(), expected_visits);
        let numeric = plan.evaluate().unwrap();
        for x in &numeric {
            assert!((*x - expected_value).abs() <= 2e-14 * expected_value);
        }
        let limits = InvariantLimits::default();
        let rank = expression_cut_rank(&arena, roots[0], &[true, false], limits);
        if exact_budget_rejects {
            assert!(matches!(
                rank,
                Err(InvariantError::LimbLimit | InvariantError::WorkLimit)
            ));
        } else {
            assert_eq!(
                rank.unwrap().checked_value(),
                Some(if name == "wide-blocks" { 8192 } else { 2 })
            );
        }
        let planning = time(n, || {
            black_box(arena.plan(black_box(&roots)).unwrap());
        });
        let evaluated = time(n, || {
            black_box(plan.evaluate().unwrap());
        });
        let exact = time(n, || {
            let _ = black_box(expression_cut_rank(
                &arena,
                roots[0],
                &[true, false],
                limits,
            ));
        });
        println!(
            "{name},{},{expected_visits},{},{planning},{evaluated},{exact},{:016x},{exact_budget_rejects}",
            arena.node_ids().len(),
            roots.len(),
            numeric[0].to_bits(),
        );
    }
}
