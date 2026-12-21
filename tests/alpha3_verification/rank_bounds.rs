use super::{ADVERSARY, Dense, PAIRS, XY, bit, cut_flags, other_component, sum_of_wire_products};
use tensor_geometry::{
    Point,
    expression::{
        Arena, BlockTerm, InvariantError, InvariantLimits, MinRankBounds, MinRankBoundsError,
        MinRankBoundsLimits, NodeId, Op, SiteId, expression_minimum_rank_bounds,
    },
};
use std::num::{NonZeroU32, NonZeroU128, NonZeroUsize};

#[derive(Clone)]
enum Form {
    Unit,
    Diagonal(usize),
    Lift(Box<Model>),
    Product(Vec<Model>),
    Power(Box<Model>, usize),
    Sum(Vec<(Model, usize)>),
}
#[derive(Clone)]
struct Model {
    place: usize,
    form: Form,
}

impl Model {
    fn push(&self, arena: &mut Arena, sites: &[SiteId]) -> NodeId {
        let local: Vec<_> = (0..sites.len())
            .filter(|&i| bit(self.place, i))
            .map(|i| sites[i])
            .rev()
            .collect();
        let placement = arena.placement(&local).unwrap();
        let operation = match &self.form {
            Form::Unit => Op::Unit,
            Form::Diagonal(d) => Op::Diagonal {
                cardinality: NonZeroU32::new(*d as u32).unwrap(),
            },
            Form::Lift(child) => Op::Lift {
                child: child.push(arena, sites),
            },
            Form::Product(children) => Op::Product {
                children: children.iter().map(|x| x.push(arena, sites)).collect(),
            },
            Form::Power(child, copies) => Op::Power {
                child: child.push(arena, sites),
                copies: NonZeroU128::new(*copies as u128).unwrap(),
            },
            Form::Sum(children) => Op::BlockSum {
                terms: children
                    .iter()
                    .map(|(x, n)| BlockTerm {
                        child: x.push(arena, sites),
                        copies: NonZeroU128::new(*n as u128).unwrap(),
                    })
                    .collect(),
            },
        };
        arena.push(placement, operation).unwrap()
    }

    /// Build basis entries, not ranks. The optional two-endpoint projection
    /// makes every subtree missing either endpoint the explicit 1x1 unit.
    /// Then the output matrix rank uses the same independent elimination as
    /// the fully expanded tensor. No production pair or rank visitor is used.
    fn tensor(&self, n: usize, projection: Option<(usize, usize)>) -> Dense {
        let size = if projection.is_some() { 2 } else { n };
        let indices: Vec<_> = if let Some((a, b)) = projection {
            if !bit(self.place, a) || !bit(self.place, b) {
                return Dense::unit(size);
            }
            vec![0, 1]
        } else {
            (0..size).filter(|&i| bit(self.place, i)).collect()
        };
        let build = |model: &Model| model.tensor(n, projection);
        match &self.form {
            Form::Unit => Dense::unit(size),
            Form::Diagonal(d) => Dense::diagonal(size, &indices, *d),
            Form::Lift(inner) => build(inner),
            Form::Product(terms) => terms
                .iter()
                .map(build)
                .fold(Dense::unit(size), |a, b| a.product(&b)),
            Form::Power(inner, copies) => {
                let t = build(inner);
                (0..*copies).fold(Dense::unit(size), |a, _| a.product(&t))
            }
            Form::Sum(terms) => {
                let expanded: Vec<_> = terms.iter().map(|(x, m)| (build(x), *m)).collect();
                let refs: Vec<_> = expanded.iter().map(|(d, m)| (d, *m)).collect();
                Dense::blocks(size, &indices, &refs)
            }
        }
    }
}

fn leaf(place: usize, d: usize) -> Model {
    Model {
        place,
        form: Form::Diagonal(d),
    }
}
fn lift(place: usize, x: Model) -> Model {
    Model {
        place,
        form: Form::Lift(Box::new(x)),
    }
}
fn unit(place: usize) -> Model {
    Model {
        place,
        form: Form::Unit,
    }
}

fn benchmark_model(case: usize, seed: &mut u64) -> Model {
    let n = 4;
    let full = (1 << n) - 1;
    let mut draw = |m| {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*seed >> 32) as usize) % m
    };
    if case % 3 == 1 {
        let branches = (0..2)
            .map(|_| {
                let start = draw(6);
                let wires = (0..3)
                    .map(|offset| {
                        let (i, j) = PAIRS[(start + offset) % 6];
                        leaf((1 << i) | (1 << j), 2 + draw(2))
                    })
                    .collect();
                (
                    Model {
                        place: full,
                        form: Form::Product(wires),
                    },
                    1,
                )
            })
            .collect();
        return Model {
            place: full,
            form: Form::Sum(branches),
        };
    }
    let excluded = draw(n);
    let partial = full ^ (1 << excluded);
    let pos: Vec<_> = (0..4).filter(|&i| i != excluded).collect();
    let inside = partial ^ (1 << pos[draw(3)]);
    let cross = (1 << excluded) | (1 << pos[draw(3)]);
    let inner = Model {
        place: partial,
        form: Form::Sum(vec![
            (lift(partial, leaf(inside, 2 + draw(2))), 1),
            (unit(partial), 1 + draw(2)),
        ]),
    };
    let product = Model {
        place: full,
        form: Form::Product(vec![inner, leaf(cross, 2)]),
    };
    let power = Model {
        place: cross,
        form: Form::Power(Box::new(leaf(cross, 2)), 1 + draw(2)),
    };
    let first = if case & 3 == 0 { unit(full) } else { product };
    let second = if case & 7 == 0 {
        unit(full)
    } else {
        lift(full, power)
    };
    Model {
        place: full,
        form: Form::Sum(vec![(first, 1 + draw(2)), (second, 1)]),
    }
}

fn as_mask(side: &[bool]) -> usize {
    side.iter()
        .enumerate()
        .fold(0, |bits, (i, x)| bits | (usize::from(*x) << i))
}

fn assess(bounds: &MinRankBounds, ranks: [usize; 8], pairs: [usize; 6]) -> (usize, usize, usize) {
    let exact = *ranks[1..].iter().min().unwrap();
    let (want_lower, possible_trees) = super::exhaustive_tree_witnesses(pairs, &ranks);
    let reported_lower = bounds.lower_bound().checked_value().unwrap() as usize;
    let reported_upper = bounds.upper_witness().rank.checked_value().unwrap() as usize;
    assert_eq!(reported_lower, want_lower);
    let mut edges = 0;
    for edge in bounds.tree() {
        let (a, b) = (edge.parent.min(edge.child), edge.parent.max(edge.child));
        let j = PAIRS.iter().position(|&x| x == (a, b)).unwrap();
        assert_eq!(edge.pair_lower.checked_value(), Some(pairs[j] as u128));
        assert_eq!(edges & (1 << j), 0);
        edges |= 1 << j;
    }
    assert!(possible_trees.contains(&(edges, reported_upper)));
    let chosen = as_mask(&bounds.upper_witness().side);
    assert!((1..16).contains(&chosen) && chosen & 1 == 0);
    assert_eq!(ranks[chosen >> 1], reported_upper);
    assert!((0..6).any(|i| bit(edges, i) && other_component(edges ^ (1 << i)) == chosen));
    assert!(reported_lower <= exact && exact <= reported_upper);
    assert_eq!(
        bounds.certified_value().and_then(|v| v.checked_value()),
        (reported_lower == reported_upper).then_some(exact as u128)
    );
    (reported_lower, exact, reported_upper)
}

#[test]
fn nested_counted_pair_projection_matches_materialized_tensors() {
    let mut seed = 0x16e9_d0e3_c41c_6efa;
    let n = 4;
    let mut observed = [0, 0, 0];
    let mut max_abs = [0_usize; 2];
    let mut max_rel = [0_f64; 2];
    let mut measured = std::time::Duration::ZERO;
    for case in 0..96 {
        let m = benchmark_model(case, &mut seed);
        let xy = XY.map(|(x, y)| Point::new(x, y).unwrap()).to_vec();
        let mut a = Arena::new(xy).unwrap();
        let sites: Vec<_> = (0..n).map(|i| a.site(i).unwrap()).collect();
        let root = m.push(&mut a, &sites);
        let plan = a.plan(&[root]).unwrap();
        let start = std::time::Instant::now();
        let bounds = expression_minimum_rank_bounds(&plan, MinRankBoundsLimits::default())
            .unwrap()
            .unwrap();
        measured += start.elapsed();
        let materialized = m.tensor(n, None);
        assert!(materialized.ambient() <= 200_000);
        let dense_ranks = std::array::from_fn(|i| materialized.rank(i << 1));
        let pair_oracle = PAIRS.map(|pair| m.tensor(n, Some(pair)).rank(1));
        let (lower, exact, upper) = assess(&bounds, dense_ranks, pair_oracle);
        observed[0] += usize::from(lower == exact);
        observed[1] += usize::from(upper == exact);
        observed[2] += usize::from(lower == upper);
        for (i, discrepancy) in [exact - lower, upper - exact].into_iter().enumerate() {
            max_abs[i] = max_abs[i].max(discrepancy);
            max_rel[i] = max_rel[i].max(discrepancy as f64 / exact as f64);
        }
    }
    // Broad coverage, not a population-statistics promise or a reproduction
    // of someone else's sample. Require examples both with and without closure.
    assert!(observed[2] > 0 && observed[2] < 96);
    eprintln!(
        "96 seeded bounded nested tensors: lower={}, upper={}, closed={}",
        observed[0], observed[1], observed[2]
    );
    eprintln!(
        "max absolute gaps: {max_abs:?}; max relative gaps: {max_rel:?}; query total {measured:?}"
    );
}

#[test]
fn exact_tree_counterexample_and_separate_rank_query_budgets() {
    let (arena, root) = sum_of_wire_products(4, &ADVERSARY);
    let plan = arena.plan(&[root]).unwrap();
    let limits = MinRankBoundsLimits::default();
    let result = expression_minimum_rank_bounds(&plan, limits)
        .unwrap()
        .unwrap();
    assert_eq!(
        assess(&result, [1, 6, 8, 8, 11, 9, 21, 7], [2, 3, 4, 4, 4, 3]),
        (4, 6, 7)
    );
    assert_ne!(result.upper_witness().side, cut_flags(4, 0b0010));
    let repeated = arena.plan(&[root, root]).unwrap();
    assert!(matches!(
        expression_minimum_rank_bounds(&repeated, limits),
        Err(MinRankBoundsError::RootCount { actual: 2 })
    ));
    let no_memory = MinRankBoundsLimits {
        max_scratch_bytes: 0,
        ..limits
    };
    assert!(matches!(
        expression_minimum_rank_bounds(&plan, no_memory),
        Err(MinRankBoundsError::ScratchLimit)
    ));
    let no_work = MinRankBoundsLimits {
        exact: InvariantLimits {
            max_work: 0,
            ..limits.exact
        },
        ..limits
    };
    assert!(matches!(
        expression_minimum_rank_bounds(&plan, no_work),
        Err(MinRankBoundsError::Exact(InvariantError::WorkLimit))
    ));

    let stars = [
        [(0, 1, u32::MAX), (0, 2, u32::MAX)],
        [(0, 1, u32::MAX), (1, 2, u32::MAX)],
        [(0, 2, u32::MAX), (1, 2, u32::MAX)],
    ];
    let refs: Vec<&[super::Wire]> = stars.iter().map(|w| w.as_slice()).collect();
    let (arena, root) = sum_of_wire_products(3, &refs);
    let plan = arena.plan(&[root]).unwrap();
    let no_limb = MinRankBoundsLimits {
        exact: InvariantLimits {
            max_limbs: NonZeroUsize::MIN,
            ..limits.exact
        },
        ..limits
    };
    assert!(matches!(
        expression_minimum_rank_bounds(&plan, no_limb),
        Err(MinRankBoundsError::Exact(InvariantError::LimbLimit))
    ));
    let checked = expression_minimum_rank_bounds(&plan, limits)
        .unwrap()
        .unwrap();
    assert_eq!(
        checked.lower_bound().checked_value(),
        Some(2 * u128::from(u32::MAX) + 1)
    );
    assert_eq!(
        checked.upper_witness().rank.checked_value(),
        Some(u128::from(u64::MAX))
    );
}
