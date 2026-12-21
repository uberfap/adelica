use std::num::{NonZeroU32, NonZeroU128, NonZeroUsize};
use tensor_geometry::{
    Point,
    expression::{
        Arena, BlockTerm, CircuitError, InvariantError, MinRankBounds, MinRankBoundsError,
        MinRankBoundsLimits, NodeId, Op, expression_cut_rank, expression_minimum_rank_bounds,
    },
};

#[derive(Clone, Debug)]
struct Form {
    sites: u16,
    op: FormOp,
}

#[derive(Clone, Debug)]
enum FormOp {
    Unit,
    Diagonal(u32),
    Lift(Box<Form>),
    Product(Vec<Form>),
    BlockSum(Vec<(u128, Form)>),
    Power(Box<Form>, u128),
}

impl Form {
    fn new(sites: u16, op: FormOp) -> Self {
        Self { sites, op }
    }

    fn diagonal(sites: u16, d: u32) -> Self {
        Self::new(sites, FormOp::Diagonal(d))
    }

    fn compile(&self, arena: &mut Arena) -> NodeId {
        let sites: Vec<_> = (0..16)
            .filter(|&i| self.sites & (1 << i) != 0)
            .map(|i| arena.site(i).unwrap())
            .collect();
        let placement = arena.placement(&sites).unwrap();
        let op = match &self.op {
            FormOp::Unit => Op::Unit,
            FormOp::Diagonal(d) => Op::Diagonal {
                cardinality: NonZeroU32::new(*d).unwrap(),
            },
            FormOp::Lift(child) => Op::Lift {
                child: child.compile(arena),
            },
            FormOp::Product(children) => Op::Product {
                children: children.iter().map(|child| child.compile(arena)).collect(),
            },
            FormOp::BlockSum(terms) => Op::BlockSum {
                terms: terms
                    .iter()
                    .map(|(m, child)| BlockTerm {
                        child: child.compile(arena),
                        copies: NonZeroU128::new(*m).unwrap(),
                    })
                    .collect(),
            },
            FormOp::Power(child, count) => Op::Power {
                child: child.compile(arena),
                copies: NonZeroU128::new(*count).unwrap(),
            },
        };
        arena.push(placement, op).unwrap()
    }

    fn eval(&self, active: impl Copy + Fn(u16) -> bool) -> u128 {
        if !active(self.sites) {
            return 1;
        }
        match &self.op {
            FormOp::Unit => 1,
            FormOp::Diagonal(d) => u128::from(*d),
            FormOp::Lift(child) => child.eval(active),
            FormOp::Product(children) => children.iter().map(|child| child.eval(active)).product(),
            FormOp::BlockSum(terms) => terms.iter().map(|(m, child)| m * child.eval(active)).sum(),
            FormOp::Power(child, count) => child.eval(active).pow(*count as u32),
        }
    }

    fn pair(&self, u: usize, v: usize) -> u128 {
        let pair = (1 << u) | (1 << v);
        self.eval(|sites| sites & pair == pair)
    }

    fn rank(&self, side: u16) -> u128 {
        self.eval(|sites| side & sites != 0 && side & sites != sites)
    }
}

fn arena(n: usize) -> Arena {
    Arena::new((0..n).map(|i| Point::new(i as f64, 0.).unwrap()).collect()).unwrap()
}

fn run(form: &Form, n: usize) -> (Arena, NodeId, MinRankBounds) {
    let mut arena = arena(n);
    let root = form.compile(&mut arena);
    let bounds = expression_minimum_rank_bounds(
        &arena.plan(&[root]).unwrap(),
        MinRankBoundsLimits::default(),
    )
    .unwrap()
    .unwrap();
    (arena, root, bounds)
}

fn mask(side: &[bool]) -> u16 {
    side.iter()
        .enumerate()
        .fold(0, |acc, (i, &f)| acc | (u16::from(f) << i))
}

fn exhaustive(form: &Form, n: usize) -> (u128, u16) {
    (2..1 << n)
        .step_by(2)
        .map(|side| (form.rank(side), side))
        .min()
        .unwrap()
}

fn kruskal_bottleneck(form: &Form, n: usize) -> u128 {
    let mut edges = Vec::new();
    for u in 0..n {
        for v in u + 1..n {
            edges.push((form.pair(u, v), u, v));
        }
    }
    edges.sort_unstable_by(|a, b| b.cmp(a));
    let mut comp: Vec<_> = (0..n).collect();
    let mut weakest = u128::MAX;
    let mut added = 0;
    for (weight, a, b) in edges {
        let (from, to) = (comp[a], comp[b]);
        if from != to {
            for c in &mut comp {
                if *c == from {
                    *c = to;
                }
            }
            weakest = weakest.min(weight);
            added += 1;
        }
    }
    assert_eq!(added, n - 1);
    weakest
}

fn independent_tree_upper(form: &Form, bounds: &MinRankBounds) -> (u128, u16) {
    let tree = bounds.tree();
    tree.iter()
        .enumerate()
        .map(|(removed, edge)| {
            let mut side = 0;
            let mut unvisited = vec![edge.child];
            while let Some(here) = unvisited.pop() {
                if side & (1 << here) == 0 {
                    side |= 1 << here;
                    for (i, edge) in tree.iter().enumerate() {
                        if i != removed {
                            if edge.parent == here {
                                unvisited.push(edge.child);
                            }
                            if edge.child == here {
                                unvisited.push(edge.parent);
                            }
                        }
                    }
                }
            }
            assert_eq!(side & 1, 0);
            (form.rank(side), side)
        })
        .min()
        .unwrap()
}

fn verify(form: &Form, n: usize) {
    let (arena, root, bounds) = run(form, n);
    let (opt, _) = exhaustive(form, n);
    let low = bounds.lower_bound().checked_value().unwrap();
    let witness = bounds.upper_witness();
    let up = witness.rank.checked_value().unwrap();
    assert_eq!(low, kruskal_bottleneck(form, n));
    assert_eq!(
        (up, mask(&witness.side)),
        independent_tree_upper(form, &bounds)
    );
    assert_eq!(
        expression_cut_rank(&arena, root, &witness.side, Default::default()).unwrap(),
        witness.rank,
    );
    assert!(low <= opt && opt <= up);
    assert_eq!(bounds.certified_value().is_some(), low == opt && opt == up);
    for edge in bounds.tree() {
        let w = edge.pair_lower.checked_value().unwrap();
        assert_eq!(w, form.pair(edge.parent, edge.child));
        for s in (2..1 << n).step_by(2) {
            if ((s >> edge.parent) ^ (s >> edge.child)) & 1 != 0 {
                assert!(w <= form.rank(s));
            }
        }
    }
}

fn next(state: &mut u64) -> usize {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 32) as usize
}

fn subset(sites: u16, state: &mut u64) -> u16 {
    let pick = sites & next(state) as u16;
    if pick != 0 {
        pick
    } else {
        1 << sites.trailing_zeros()
    }
}

fn fixture(sites: u16, depth: u8, state: &mut u64) -> Form {
    let choice = next(state) % if depth == 0 { 2 } else { 6 };
    let op = match choice {
        0 => FormOp::Unit,
        1 => FormOp::Diagonal((next(state) % 4 + 1) as u32),
        2 => FormOp::Lift(Box::new(fixture(subset(sites, state), depth - 1, state))),
        3 => FormOp::Product(
            (0..next(state) % 4)
                .map(|_| fixture(subset(sites, state), depth - 1, state))
                .collect(),
        ),
        4 => FormOp::BlockSum(
            (0..(2 + next(state) % 2))
                .map(|_| {
                    (
                        (next(state) % 3 + 1) as u128,
                        fixture(sites, depth - 1, state),
                    )
                })
                .collect(),
        ),
        _ => FormOp::Power(
            Box::new(fixture(sites, depth - 1, state)),
            (next(state) % 2 + 1) as u128,
        ),
    };
    Form::new(sites, op)
}

#[test]
fn seeded_mixed_dags_match_exhaustive_enumeration_and_independent_kruskal() {
    let mut state = 0xd4e7_dbd7_8c7b_631e;
    for _ in 0..240 {
        let n = 2 + next(&mut state) % 6;
        verify(&fixture((1 << n) - 1, 3, &mut state), n);
    }
}

#[test]
fn guarded_products_certify_the_true_optimum() {
    for k in 1..=8 {
        let n = k + 3;
        let sites = (1 << n) - 1;
        let guards: Vec<_> = (3..n)
            .map(|i| {
                Form::new(
                    2 | (1 << i),
                    FormOp::Power(Box::new(Form::diagonal(2 | (1 << i), 2)), (k + 1) as u128),
                )
            })
            .collect();
        let terms = [3u16, 6u16]
            .into_iter()
            .map(|base| {
                let triangles = (3..n).map(|i| Form::diagonal(base | (1 << i), 2));
                (
                    1,
                    Form::new(
                        sites,
                        FormOp::Product(guards.iter().cloned().chain(triangles).collect()),
                    ),
                )
            })
            .collect();
        let form = Form::new(sites, FormOp::BlockSum(terms));
        let (_, _, bounds) = run(&form, n);
        let optimum = (1 << k) + 1;
        assert_eq!(
            bounds.certified_value().unwrap().checked_value(),
            Some(optimum)
        );
        assert_eq!(exhaustive(&form, n).0, optimum);
        verify(&form, n);
    }
}

#[test]
fn three_stars_have_a_strict_pair_tree_gap() {
    for d in [2, 3, 11, u32::MAX] {
        let center_stars = [[3, 5], [3, 6], [5, 6]];
        let terms = center_stars
            .into_iter()
            .map(|edges| {
                (
                    1,
                    Form::new(
                        7,
                        FormOp::Product(edges.map(|sites| Form::diagonal(sites, d)).to_vec()),
                    ),
                )
            })
            .collect();
        let form = Form::new(7, FormOp::BlockSum(terms));
        let (_, _, bounds) = run(&form, 3);
        let d = u128::from(d);
        assert_eq!(bounds.lower_bound().checked_value(), Some(2 * d + 1));
        assert_eq!(
            bounds.upper_witness().rank.checked_value(),
            Some(d * d + 2 * d)
        );
        assert!(bounds.certified_value().is_none());
        verify(&form, 3);
    }
}

#[test]
fn equality_certifies_value_but_not_first_mask() {
    let form = Form::new(
        31,
        FormOp::Product(vec![Form::diagonal(30, 3), Form::diagonal(5, 6)]),
    );
    let (_, _, bounds) = run(&form, 5);
    assert_eq!(bounds.certified_value().unwrap().checked_value(), Some(3));
    assert_eq!(mask(&bounds.upper_witness().side), 8);
    assert_eq!(exhaustive(&form, 5), (3, 2));
}

#[test]
fn charged_limits_and_exact_rank_beyond_u128() {
    let form = Form::new(3, FormOp::Power(Box::new(Form::diagonal(3, 2)), 130));
    let mut arena = arena(2);
    let root = form.compile(&mut arena);
    let plan = arena.plan(&[root]).unwrap();
    let base = MinRankBoundsLimits::default();
    assert!(matches!(
        expression_minimum_rank_bounds(
            &plan,
            MinRankBoundsLimits {
                max_scratch_bytes: 0,
                ..base
            }
        ),
        Err(MinRankBoundsError::ScratchLimit)
    ));
    assert!(matches!(
        expression_minimum_rank_bounds(
            &plan,
            MinRankBoundsLimits {
                exact: tensor_geometry::expression::InvariantLimits {
                    max_work: 0,
                    ..base.exact
                },
                ..base
            }
        ),
        Err(MinRankBoundsError::Exact(InvariantError::WorkLimit))
    ));
    assert!(matches!(
        expression_minimum_rank_bounds(
            &plan,
            MinRankBoundsLimits {
                exact: tensor_geometry::expression::InvariantLimits {
                    max_limbs: NonZeroUsize::new(4).unwrap(),
                    ..base.exact
                },
                ..base
            }
        ),
        Err(MinRankBoundsError::Exact(InvariantError::LimbLimit))
    ));
    let bounds = expression_minimum_rank_bounds(&plan, base)
        .unwrap()
        .unwrap();
    let value = bounds.certified_value().unwrap();
    assert_eq!(value.checked_value(), None);
    assert_eq!(value.limbs_le(), [0, 0, 0, 0, 4]);
}

#[test]
fn typed_plan_and_degenerate_cut_results() {
    assert!(matches!(Arena::new(vec![]), Err(CircuitError::EmptySites)));
    let mut arena = arena(1);
    let root = Form::new(1, FormOp::Unit).compile(&mut arena);
    let limits = MinRankBoundsLimits {
        max_scratch_bytes: 0,
        ..Default::default()
    };
    assert!(
        expression_minimum_rank_bounds(&arena.plan(&[root]).unwrap(), limits)
            .unwrap()
            .is_none()
    );
    assert!(matches!(
        expression_minimum_rank_bounds(&arena.plan(&[]).unwrap(), limits),
        Err(MinRankBoundsError::RootCount { actual: 0 })
    ));
    assert!(matches!(
        expression_minimum_rank_bounds(&arena.plan(&[root, root]).unwrap(), limits),
        Err(MinRankBoundsError::RootCount { actual: 2 })
    ));
}

#[test]
fn fundamental_tree_cuts_can_miss_the_optimum_value() {
    // A single independent product already suffices. The exact product-only
    // minimum_cut API remains preferable when that model is the input.
    let form = Form::new(
        15,
        FormOp::Product(vec![
            Form::diagonal(5, 24),
            Form::diagonal(14, 25),
            Form::diagonal(9, 2),
        ]),
    );
    let (_, _, bounds) = run(&form, 4);
    assert_eq!(bounds.lower_bound().checked_value(), Some(24));
    assert_eq!(exhaustive(&form, 4), (25, 2));
    assert_eq!(bounds.upper_witness().rank.checked_value(), Some(48));
    assert!(bounds.certified_value().is_none());
    verify(&form, 4);
}

// Bounded, exhaustive reference only, checking the interaction of separate
// inequalities. It is not part of the production polynomial rank query.
#[derive(Clone, Copy)]
struct Summand<'a> {
    copies: u128,
    edges: &'a [(u16, u32)],
}

fn compare_linear_bounds(n: usize, terms: &[Summand<'_>]) -> (u128, u128, u128, u128) {
    use std::collections::BTreeMap;
    assert!((2..=11).contains(&n));
    let sites = (1 << n) - 1;
    let summary = terms
        .iter()
        .map(|term| {
            let mut group = BTreeMap::new();
            for &(support, d) in term.edges {
                *group.entry(support).or_insert(1_u128) *= u128::from(d);
            }
            let ranks: Vec<_> = (2..1 << n)
                .step_by(2)
                .map(|side| {
                    let split = |edge| 0 < (side & edge) && (side & edge) < edge;
                    let rank = term
                        .edges
                        .iter()
                        .filter(|&&(e, _)| split(e))
                        .map(|&(_, d)| u128::from(d))
                        .product::<u128>();
                    let linear = 1 + group
                        .iter()
                        .filter(|&(&e, _)| split(e))
                        .map(|(_, d)| d - 1)
                        .sum::<u128>();
                    (rank, linear)
                })
                .collect();
            (term.copies, ranks)
        })
        .collect::<Vec<_>>();
    let l1: u128 = summary
        .iter()
        .map(|(m, values)| m * values.iter().map(|v| v.0).min().unwrap())
        .sum();
    let l2 = (0..summary[0].1.len())
        .map(|i| {
            summary
                .iter()
                .map(|(m, values)| m * values[i].1)
                .sum::<u128>()
        })
        .min()
        .unwrap();
    let form = Form::new(
        sites,
        FormOp::BlockSum(
            terms
                .iter()
                .map(|term| {
                    (
                        term.copies,
                        Form::new(
                            sites,
                            FormOp::Product(
                                term.edges
                                    .iter()
                                    .map(|&(s, d)| Form::diagonal(s, d))
                                    .collect(),
                            ),
                        ),
                    )
                })
                .collect(),
        ),
    );
    let (_, _, bounds) = run(&form, n);
    let l3 = bounds.lower_bound().checked_value().unwrap();
    let optimum = exhaustive(&form, n).0;
    assert!(l1.max(l2).max(l3) <= optimum);
    (l1, l2, l3, optimum)
}

#[test]
fn complementary_lower_bounds_match_small_closed_form_families() {
    let ab_bc = [
        Summand {
            copies: 1,
            edges: &[(3, 2)],
        },
        Summand {
            copies: 1,
            edges: &[(6, 2)],
        },
    ];
    assert_eq!(compare_linear_bounds(3, &ab_bc), (2, 3, 3, 3));

    let ab_bc_twice = [
        Summand {
            copies: 1,
            edges: &[(3, 2), (3, 2)],
        },
        Summand {
            copies: 1,
            edges: &[(6, 2), (6, 2)],
        },
    ];
    assert_eq!(compare_linear_bounds(3, &ab_bc_twice), (2, 5, 5, 5));

    let three_stars = [[3, 5], [3, 6], [5, 6]];
    for d in [2_u32, 3, 17] {
        let edges = three_stars.map(|supports| supports.map(|s| (s, d)));
        let terms = edges
            .iter()
            .map(|edges| Summand { copies: 1, edges })
            .collect::<Vec<_>>();
        let d = u128::from(d);
        assert_eq!(
            compare_linear_bounds(3, &terms),
            (3 * d, 4 * d - 1, 2 * d + 1, d * d + 2 * d)
        );
    }

    for k in 1..=5 {
        let n = k + 3;
        let guards = (3..n).flat_map(|i| std::iter::repeat_n((2 | (1 << i), 2), k + 1));
        let product_a = guards
            .clone()
            .chain((3..n).map(|i| (3 | (1 << i), 2)))
            .collect::<Vec<_>>();
        let product_c = guards
            .chain((3..n).map(|i| (6 | (1 << i), 2)))
            .collect::<Vec<_>>();
        let terms = [
            Summand {
                copies: 1,
                edges: &product_a,
            },
            Summand {
                copies: 1,
                edges: &product_c,
            },
        ];
        assert_eq!(
            compare_linear_bounds(n, &terms),
            (2, k as u128 + 2, (1 << k) + 1, (1 << k) + 1)
        );
    }
}
