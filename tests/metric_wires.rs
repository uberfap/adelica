use tensor_geometry::metric_wires::{
    FiniteMetric, MetricWire, MetricWireError as Error, MetricWireLimits as Limits,
    MetricWireNetwork, MetricWireResource as Resource,
};

const fn wire(from: usize, to: usize, bits: u64) -> MetricWire {
    MetricWire {
        sites: [from, to],
        bits,
    }
}

fn metric(n: usize, d: &[u64]) -> FiniteMetric<'_> {
    FiniteMetric::from_row_major(n, d, Limits::default()).unwrap()
}

fn network(n: usize, w: &[MetricWire]) -> MetricWireNetwork<'_> {
    MetricWireNetwork::new(n, w, Limits::default()).unwrap()
}

#[test]
fn star_metrics_have_exact_cost_comparison_and_cut_witness() {
    let a = metric(4, &[0, 1, 1, 1, 1, 0, 2, 2, 1, 2, 0, 2, 1, 2, 2, 0]);
    let b = metric(4, &[0, 1, 2, 2, 1, 0, 1, 1, 2, 1, 0, 2, 2, 1, 2, 0]);
    let w = [wire(0, 1, 2), wire(1, 2, 3), wire(0, 3, 1)];
    let net = network(4, &w);
    let summary = net.analyze(&a).unwrap();
    assert_eq!(summary.total_bit_ticks, 9);
    assert_eq!(summary.largest_wire.unwrap().wire_index, 1);
    assert_eq!(a.site_count(), 4);
    assert_eq!(a.distance(1, 2), Some(2));
    assert_eq!(a.distance(4, 1), None);
    assert_eq!(
        net.wire_costs(&a)
            .unwrap()
            .map(|w| w.cost_bit_ticks)
            .collect::<Vec<_>>(),
        [2, 6, 1]
    );
    let comparison = net.compare(&a, &b).unwrap();
    assert_eq!(
        (comparison.before_bit_ticks, comparison.after_bit_ticks),
        (9, 7)
    );
    assert_eq!(
        (
            comparison.increases_bit_ticks,
            comparison.decreases_bit_ticks
        ),
        (1, 3)
    );
    let cut = net.cut(&a, &[false, true, false, false]).unwrap();
    assert_eq!(cut.nearest_pair.sites, [0, 1]);
    assert_eq!(cut.nearest_pair.distance_ticks, 1);
    assert_eq!(cut.rank_bits, 5);
    assert_eq!(cut.checked_rank(), Some(32));
    assert_eq!(cut.cost_lower_bound_bit_ticks(), Some(5));
    assert_eq!(net.cut(&a, &[true, false, true, true]).unwrap(), cut);

    let ties = [wire(1, 0, 2), wire(0, 1, 2), wire(1, 2, 1)];
    let ties = network(4, &ties);
    assert_eq!(
        ties.analyze(&a).unwrap().largest_wire.unwrap().wire_index,
        0
    );
    assert_eq!(ties.analyze(&a).unwrap().total_bit_ticks, 6);
    assert_eq!(
        ties.cut(&a, &[true, false, false, false])
            .unwrap()
            .rank_bits,
        4
    );
    let isolated = ties.cut(&a, &[false, false, false, true]).unwrap();
    assert_eq!(isolated.checked_rank(), Some(1));
    assert_eq!(isolated.cost_lower_bound_bit_ticks(), Some(0));
    assert_eq!(isolated.nearest_pair.sites, [0, 3]);
}

#[test]
fn invalid_metrics_and_work_limits_are_typed() {
    let check = |n, d: &[u64]| FiniteMetric::from_row_major(n, d, Limits::default()).unwrap_err();
    assert_eq!(
        check(3, &[0, 1, 1, 0]),
        Error::WrongDistanceCount {
            expected: 9,
            actual: 4
        }
    );
    assert_eq!(check(1, &[1]), Error::NonzeroDiagonal { site: 0 });
    assert_eq!(
        check(2, &[0, 0, 0, 0]),
        Error::ZeroDistance { pair: [0, 1] }
    );
    assert_eq!(
        check(2, &[0, 3, 2, 0]),
        Error::AsymmetricDistance { pair: [0, 1] }
    );
    for sides in [[8, 3, 4], [3, 8, 4], [3, 4, 8]] {
        let [a, b, c] = sides;
        assert_eq!(
            check(3, &[0, a, b, a, 0, c, b, c, 0]),
            Error::TriangleViolation { triple: [0, 1, 2] }
        );
    }
    let table = [0, 5, 2, 5, 0, 3, 2, 3, 0];
    assert_eq!(
        FiniteMetric::from_row_major(
            3,
            &table,
            Limits {
                max_sites: 2,
                ..Limits::default()
            }
        )
        .unwrap_err(),
        Error::BudgetExceeded(Resource::Sites)
    );
    assert_eq!(
        FiniteMetric::from_row_major(
            3,
            &table,
            Limits {
                max_triangle_checks: 0,
                ..Limits::default()
            }
        )
        .unwrap_err(),
        Error::BudgetExceeded(Resource::TriangleChecks)
    );
    assert!(
        FiniteMetric::from_row_major(
            3,
            &table,
            Limits {
                max_triangle_checks: 1,
                ..Limits::default()
            }
        )
        .is_ok()
    );
    assert_eq!(
        FiniteMetric::from_row_major(
            usize::MAX,
            &[],
            Limits {
                max_sites: usize::MAX,
                ..Limits::default()
            }
        )
        .unwrap_err(),
        Error::Overflow
    );
}

#[test]
fn invalid_wires_alignment_and_empty_cases() {
    let w = [wire(0, 1, 1)];
    assert_eq!(
        MetricWireNetwork::new(
            2,
            &w,
            Limits {
                max_wires: 0,
                ..Limits::default()
            }
        )
        .unwrap_err(),
        Error::BudgetExceeded(Resource::Wires)
    );
    assert_eq!(
        MetricWireNetwork::new(2, &[wire(0, 2, 1)], Limits::default()).unwrap_err(),
        Error::WireSiteOutOfRange { wire: 0, site: 2 }
    );
    assert_eq!(
        MetricWireNetwork::new(2, &[wire(1, 1, 1)], Limits::default()).unwrap_err(),
        Error::SelfWire { wire: 0 }
    );
    assert_eq!(
        MetricWireNetwork::new(2, &[wire(0, 1, 0)], Limits::default()).unwrap_err(),
        Error::ZeroBitWire { wire: 0 }
    );
    let one = metric(1, &[0]);
    let two = metric(2, &[0, 1, 1, 0]);
    let net = network(2, &w);
    let wrong = Error::WrongSiteCount {
        expected: 2,
        actual: 1,
    };
    assert_eq!(net.analyze(&one).unwrap_err(), wrong);
    assert_eq!(net.compare(&two, &one).unwrap_err(), wrong);
    assert_eq!(net.cut(&two, &[false]).unwrap_err(), wrong);
    assert_eq!(net.cut(&two, &[true, true]).unwrap_err(), Error::TrivialCut);
    assert_eq!(
        net.cut(&two, &[false, false]).unwrap_err(),
        Error::TrivialCut
    );
    let empty = metric(0, &[]);
    for space in [empty, one] {
        let net = network(space.site_count(), &[]);
        let a = net.analyze(&space).unwrap();
        assert_eq!(a.total_bit_ticks, 0);
        assert!(a.largest_wire.is_none());
        assert_eq!(net.compare(&space, &space).unwrap().after_bit_ticks, 0);
    }
}

#[test]
fn huge_costs_never_wrap_and_changes_need_no_signed_narrowing() {
    let m = u64::MAX;
    let a = [0, m, 1, m, 0, m, 1, m, 0];
    let b = [0, 1, m, 1, 0, m, m, m, 0];
    let (a, b) = (metric(3, &a), metric(3, &b));
    let w = [wire(0, 1, m), wire(0, 2, m)];
    let c = network(3, &w).compare(&a, &b).unwrap();
    let m128 = u128::from(m);
    let exact = m128 * (m128 + 1);
    let swing = m128 * (m128 - 1);
    assert_eq!((c.before_bit_ticks, c.after_bit_ticks), (exact, exact));
    assert_eq!(
        (c.increases_bit_ticks, c.decreases_bit_ticks),
        (swing, swing)
    );
    assert!(swing.checked_add(swing).is_none());
    let table = [0, m, m, 0];
    let table = metric(2, &table);
    let doubled = [wire(0, 1, m), wire(1, 0, m)];
    let net = network(2, &doubled);
    assert_eq!(net.analyze(&table).unwrap_err(), Error::Overflow);
    assert_eq!(net.compare(&table, &table).unwrap_err(), Error::Overflow);
    let cut = net.cut(&table, &[false, true]).unwrap();
    assert_eq!(cut.rank_bits, 2 * m128);
    assert_eq!(cut.cost_lower_bound_bit_ticks(), None);
    assert_eq!(cut.checked_rank(), None);
    for (bits, expected) in [(127, Some(1u128 << 127)), (128, None)] {
        let w = [wire(0, 1, bits)];
        assert_eq!(
            network(2, &w)
                .cut(&table, &[false, true])
                .unwrap()
                .checked_rank(),
            expected
        );
    }
}

// Build the tensor coefficients from shared index assignments, flatten the
// resulting dense tensor, and eliminate over F₂. Does not count crossing wires.
fn dense_rank(wires: &[MetricWire], side: &[bool; 4]) -> usize {
    let mut shape = [1; 4];
    let mut dimension = 1;
    for w in wires {
        let dim = 1usize << w.bits;
        dimension *= dim;
        for i in w.sites {
            shape[i] *= dim;
        }
    }
    let rows = (0..4).filter(|&i| side[i]).map(|i| shape[i]).product();
    let cols = (0..4).filter(|&i| !side[i]).map(|i| shape[i]).product();
    let mut matrix = vec![vec![0u8; cols]; rows];
    for key in 0..dimension {
        let mut assignment = key;
        let mut coordinates = [0; 4];
        for w in wires {
            let dim = 1usize << w.bits;
            let value = assignment % dim;
            assignment /= dim;
            for i in w.sites {
                coordinates[i] = coordinates[i] * dim + value;
            }
        }
        let mut row = 0;
        let mut col = 0;
        for i in 0..4 {
            if side[i] {
                row = row * shape[i] + coordinates[i];
            } else {
                col = col * shape[i] + coordinates[i];
            }
        }
        matrix[row][col] = 1;
    }
    let mut rank = 0;
    for col in 0..cols {
        let Some(p) = (rank..rows).find(|&r| matrix[r][col] == 1) else {
            continue;
        };
        matrix.swap(rank, p);
        for r in rank + 1..rows {
            if matrix[r][col] == 1 {
                for j in col..cols {
                    matrix[r][j] ^= matrix[rank][j];
                }
            }
        }
        rank += 1;
    }
    rank
}

#[test]
fn generated_metric_and_network_oracles() {
    let mut seed = 12u64;
    let mut next = || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        seed >> 32
    };
    for _ in 0..24 {
        let mut d = [0; 16];
        for i in 0..4 {
            for j in i + 1..4 {
                let v = 1 + next() % 30;
                d[4 * i + j] = v;
                d[4 * j + i] = v;
            }
        }
        // Shortest-path distances form a valid finite metric by construction.
        for k in 0..4 {
            for i in 0..4 {
                for j in 0..4 {
                    d[4 * i + j] = d[4 * i + j].min(d[4 * i + k] + d[4 * k + j]);
                }
            }
        }
        let w = [
            wire(0, 1 + (next() % 3) as usize, 2),
            wire(1 + (next() % 3) as usize, 0, 1),
            wire(2, 3, 1),
        ];
        let net = network(4, &w);
        let metric = metric(4, &d);
        let cost = net.analyze(&metric).unwrap().total_bit_ticks;
        assert_eq!(
            cost,
            u128::from(2 * d[w[0].sites[1]] + d[w[1].sites[0]] + d[11])
        );
        for mask in 1..15 {
            let side = std::array::from_fn(|i| mask & (1 << i) != 0);
            let cut = net.cut(&metric, &side).unwrap();
            assert_eq!(cut.checked_rank(), Some(dense_rank(&w, &side) as u128));
            let (distance, sites) = (0..4)
                .filter(|&i| side[i])
                .flat_map(|i| {
                    (0..4).filter_map(move |j| {
                        (!side[j]).then_some((d[i * 4 + j], [i.min(j), i.max(j)]))
                    })
                })
                .min()
                .unwrap();
            assert_eq!(
                (cut.nearest_pair.distance_ticks, cut.nearest_pair.sites),
                (distance, sites)
            );
            assert!(cut.cost_lower_bound_bit_ticks().unwrap() <= cost);
        }
    }
}
