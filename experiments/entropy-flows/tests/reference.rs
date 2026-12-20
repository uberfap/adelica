use adelica_entropy_flows_experiment::{Edge, Error, Node, Topology};
use std::num::NonZeroU128;

fn e(child: usize, n: u128) -> Edge {
    Edge {
        child,
        copies: NonZeroU128::new(n).unwrap(),
    }
}

fn close(got: f64, expected: f64, relative: f64) {
    assert!(
        (got - expected).abs() <= relative * expected.abs(),
        "got {got:.17e}, expected {expected:.17e}"
    );
}

#[test]
fn grouped_entropy_and_adjoints_match_the_hand_fixture() {
    // At t=1, counts (2,1) and heights (0,1) give three individual
    // probabilities (1/4,1/4,1/2), not three equiprobable copies.
    let edges = [e(0, 2), e(1, 1)];
    let op = [Node::Terminal, Node::Terminal, Node::Block(&edges)];
    let graph = Topology::new(&op, 2).unwrap();
    let state = graph.evaluate(&[0., 1., 0.], &[0., 0., 1.]).unwrap();
    assert_eq!(state.root_height(), 2.);
    assert_eq!(state.group_log_probabilities(2), Some(&[-1., -1.][..]));
    close(
        state.block_entropy(2).unwrap().checked_value().unwrap(),
        1.5,
        1e-14,
    );
    let adj = state.scalar_adjoints().unwrap();
    assert_eq!(adj.terminal_height(0).unwrap().checked_value(), Some(0.5));
    assert_eq!(adj.terminal_height(1).unwrap().checked_value(), Some(0.5));
    close(
        adj.block_scale(2).unwrap().checked_value().unwrap(),
        1.5,
        1e-14,
    );
}

#[test]
fn repeated_groups_and_shared_product_occurrences_accumulate() {
    let repeated = [e(0, 3), e(1, 1), e(0, 2)];
    let product = [e(2, 4), e(0, 3)];
    let op = [
        Node::Terminal,
        Node::Terminal,
        Node::Block(&repeated),
        Node::Linear(&product),
    ];
    let graph = Topology::new(&op, 3).unwrap();
    let values = [1., 0.5, 0., 0.];
    let scales = [0., 0., 2., 0.];
    let state = graph.evaluate(&values, &scales).unwrap();
    let adj = state.scalar_adjoints().unwrap();
    let total = 5. * 2_f64.sqrt() + 2_f64.powf(0.25);
    let p0 = 5. * 2_f64.sqrt() / total;
    close(
        adj.terminal_height(0).unwrap().checked_value().unwrap(),
        3. + 4. * p0,
        2e-14,
    );
    close(
        adj.terminal_height(1).unwrap().checked_value().unwrap(),
        4. * (1. - p0),
        2e-14,
    );
    // Compare the shared-DAG scalar derivative with a centered difference.
    let epsilon = 1e-5;
    let high = graph
        .evaluate(&values, &[0., 0., 2. + epsilon, 0.])
        .unwrap()
        .root_height();
    let low = graph
        .evaluate(&values, &[0., 0., 2. - epsilon, 0.])
        .unwrap()
        .root_height();
    close(
        adj.block_scale(2).unwrap().checked_value().unwrap(),
        (high - low) / (2. * epsilon),
        1e-9,
    );
    let same = state.retarget(&state).unwrap();
    assert_eq!(same.regret.checked_value(), Some(0.));
    close(
        same.frozen_height.checked_value().unwrap(),
        state.root_height(),
        2e-14,
    );
}

#[test]
fn log_reach_recovers_a_probability_whose_value_underflows() {
    let b = [e(0, 1), e(1, 1)];
    let powers: Vec<_> = (2..12).map(|child| [e(child, 1_u128 << 127)]).collect();
    let mut op = vec![Node::Terminal, Node::Terminal, Node::Block(&b)];
    op.extend(powers.iter().map(|edge| Node::Linear(edge)));
    let graph = Topology::new(&op, op.len() - 1).unwrap();
    let mut heights = vec![0.; op.len()];
    let mut scales = vec![0.; op.len()];
    scales[2] = 2_f64.powi(-710);
    heights[0] = 1200. * scales[2];
    let state = graph.evaluate(&heights, &scales).unwrap();
    let logs = state.group_log_probabilities(2).unwrap();
    assert_eq!(logs[1], -1200.);
    assert_eq!(logs[1].exp2(), 0.);
    assert_eq!(
        state
            .scalar_adjoints()
            .unwrap()
            .terminal_height(1)
            .unwrap()
            .log2(),
        70.
    );
}

#[test]
fn nearly_identical_policy_regret_is_not_a_rounded_height_difference() {
    let e = [e(0, 1), e(1, 1)];
    let op = [Node::Terminal, Node::Terminal, Node::Block(&e)];
    let graph = Topology::new(&op, 2).unwrap();
    let delta = 2_f64.powi(-30);
    let s = [0., 0., 1.];
    let old = graph.evaluate(&[0., 0., 0.], &s).unwrap();
    let new = graph.evaluate(&[0., delta, 0.], &s).unwrap();
    let regret = old.retarget(&new).unwrap().regret.checked_value().unwrap();
    // Independently computed at 100 decimal digits by reference_oracle.py;
    // the leading term is ln(2) δ²/8.
    close(regret, 7.515_116_790_152_949e-20, 1e-6);
    assert_eq!(new.root_height() - (1. + delta / 2.), 0.);
}

#[test]
fn scaled_kl_can_recover_an_underflowed_local_probability() {
    let e = [e(0, 1), e(1, 1)];
    let op = [Node::Terminal, Node::Terminal, Node::Block(&e)];
    let graph = Topology::new(&op, 2).unwrap();
    let t = 2_f64.powi(500);
    let old = graph.evaluate(&[1200. * t, 0., 0.], &[0., 0., t]).unwrap();
    let new = graph.evaluate(&[1201. * t, 0., 0.], &[0., 0., t]).unwrap();
    assert_eq!(old.group_log_probabilities(2).unwrap()[1].exp2(), 0.);
    let regret = old.retarget(&new).unwrap().regret.checked_value().unwrap();
    // Normalize by 2^-700; neglected normalizer correction is O(2^-1200).
    close(
        regret / 2_f64.powi(-700),
        1. - 0.5 * std::f64::consts::LOG2_E,
        1e-12,
    );
}

#[test]
fn overflow_in_normalized_target_gap_does_not_destroy_finite_slack() {
    let e = [e(0, 1), e(1, 1)];
    let op = [Node::Terminal, Node::Terminal, Node::Block(&e)];
    let graph = Topology::new(&op, 2).unwrap();
    let old = graph.evaluate(&[0., 0., 0.], &[0., 0., 1.]).unwrap();
    let new = graph
        .evaluate(&[10., 0., 0.], &[0., 0., f64::MIN_POSITIVE])
        .unwrap();
    assert_eq!(
        new.group_log_probabilities(2).unwrap()[1],
        f64::NEG_INFINITY
    );
    let out = old.retarget(&new).unwrap();
    close(out.regret.checked_value().unwrap(), 5., 1e-14);
    close(out.frozen_height.checked_value().unwrap(), 5., 1e-14);
}

#[test]
fn counts_do_not_need_a_fixed_width_sum() {
    let e = [e(0, u128::MAX), e(0, u128::MAX)];
    let op = [Node::Terminal, Node::Block(&e)];
    let graph = Topology::new(&op, 1).unwrap();
    let state = graph.evaluate(&[0., 0.], &[0., 1.]).unwrap();
    assert_eq!(state.root_height(), 129.);
    close(
        state.block_entropy(1).unwrap().checked_value().unwrap(),
        129.,
        1e-14,
    );
    close(
        state
            .scalar_adjoints()
            .unwrap()
            .terminal_height(0)
            .unwrap()
            .checked_value()
            .unwrap(),
        1.,
        1e-14,
    );
}

#[test]
fn zero_scale_ties_use_copy_weights_and_do_not_claim_two_sided_sensitivity() {
    let e = [e(0, 1), e(1, 3), e(2, 9)];
    let op = [
        Node::Terminal,
        Node::Terminal,
        Node::Terminal,
        Node::Block(&e),
    ];
    let graph = Topology::new(&op, 3).unwrap();
    let old = graph.evaluate(&[5., 5., 1., 0.], &[0.; 4]).unwrap();
    let new = graph.evaluate(&[2., 3., 7., 0.], &[0.; 4]).unwrap();
    assert_eq!(old.root_height(), 5.);
    assert_eq!(
        old.group_log_probabilities(3).unwrap()[2],
        f64::NEG_INFINITY
    );
    assert!(matches!(
        old.scalar_adjoints(),
        Err(Error::ZeroScaleSensitivity { node: 3 })
    ));
    let out = old.retarget(&new).unwrap();
    close(out.frozen_height.checked_value().unwrap(), 2.75, 1e-14);
    close(out.regret.checked_value().unwrap(), 4.25, 1e-14);
    assert_eq!(out.reach(2).unwrap().checked_value(), Some(0.));

    let identity = [Edge {
        child: 0,
        copies: NonZeroU128::MIN,
    }];
    let op = [Node::Terminal, Node::Block(&identity)];
    let id = Topology::new(&op, 1).unwrap();
    let a = id.evaluate(&[4., 0.], &[0., 0.]).unwrap();
    assert_eq!(
        a.scalar_adjoints()
            .unwrap()
            .block_scale(1)
            .unwrap()
            .checked_value(),
        Some(0.)
    );
}

#[test]
fn retargeted_shared_loss_matches_integer_weighted_log_oracle() {
    let groups = [e(0, 1), e(1, 1)];
    let power = [e(2, 7)];
    let op = [
        Node::Terminal,
        Node::Terminal,
        Node::Block(&groups),
        Node::Linear(&power),
    ];
    let graph = Topology::new(&op, 3).unwrap();
    let scales = [0., 0., 1., 0.];
    let old = graph.evaluate(&[0., 2., 0., 0.], &scales).unwrap();
    let new = graph.evaluate(&[0., 3., 0., 0.], &scales).unwrap();
    let retargeted = old.retarget(&new).unwrap();
    let local = (9_f64 / 5.).log2() - 4. / 5.;
    close(
        retargeted.local_slack(2).unwrap().checked_value().unwrap(),
        local,
        1e-12,
    );
    close(
        retargeted.regret.checked_value().unwrap(),
        7. * local,
        1e-12,
    );
    close(
        retargeted.reach(2).unwrap().checked_value().unwrap(),
        7.,
        1e-14,
    );
    close(
        retargeted.frozen_height.checked_value().unwrap(),
        7. * (5_f64.log2() + 4. / 5.),
        1e-14,
    );
}

#[test]
fn rejects_bad_structure_and_ignores_unreachable_numeric_inputs() {
    assert!(matches!(Topology::new(&[], 0), Err(Error::UnknownRoot)));
    assert!(matches!(
        Topology::new(&[Node::Block(&[])], 0),
        Err(Error::EmptyBlock { node: 0 })
    ));
    assert!(matches!(
        Topology::new(&[Node::Linear(&[e(0, 1)])], 0),
        Err(Error::NonPriorChild { node: 0, child: 0 })
    ));

    let e = [e(0, 1)];
    let op = [Node::Terminal, Node::Block(&e), Node::Terminal];
    let graph = Topology::new(&op, 1).unwrap();
    let other = Topology::new(&op, 1).unwrap();
    assert!(matches!(graph.evaluate(&[], &[]), Err(Error::InputLength)));
    assert!(matches!(
        graph.evaluate(&[-1., 0., 0.], &[0.; 3]),
        Err(Error::InvalidHeight { node: 0 })
    ));
    assert!(matches!(
        graph.evaluate(&[0.; 3], &[0., -1., 0.]),
        Err(Error::InvalidScale { node: 1 })
    ));
    let a = graph
        .evaluate(&[2., f64::NAN, f64::NAN], &[f64::NAN, 1., f64::NAN])
        .unwrap();
    let b = other.evaluate(&[2., 0., 0.], &[0., 1., 0.]).unwrap();
    assert_eq!(a.height(2), None);
    assert!(matches!(a.retarget(&b), Err(Error::IncompatibleTopology)));
}

#[test]
fn shared_multiscale_retarget_matches_independent_decimal_oracle() {
    // Decimal script uses unshifted exponentials and independent
    // bottom-up frozen recursion, then subtracts 100-digit heights.
    let g3 = [e(0, 2), e(1, 3), e(0, 5), e(2, 9)];
    let g4 = [e(3, 4), e(1, 2)];
    let g5 = [e(3, 3), e(4, 1), e(2, 7)];
    let op = [
        Node::Terminal,
        Node::Terminal,
        Node::Terminal,
        Node::Block(&g3),
        Node::Linear(&g4),
        Node::Block(&g5),
    ];
    let graph = Topology::new(&op, 5).unwrap();
    let reference = graph
        .evaluate(&[0.125, 1.3, 2.7, 0., 0., 0.], &[0., 0., 0., 0.7, 0., 1.25])
        .unwrap();
    let target = graph
        .evaluate(&[0.8, 2.1, 1.2, 0., 0., 0.], &[0., 0., 0., 1.1, 0., 1.9])
        .unwrap();
    let result = reference.retarget(&target).unwrap();
    let adj = reference.scalar_adjoints().unwrap();
    close(reference.root_height(), 22.819_968_111_422_09, 2e-13);
    close(target.root_height(), 27.933_998_553_098_398, 2e-13);
    close(
        result.frozen_height.checked_value().unwrap(),
        25.482_102_407_928_854,
        2e-13,
    );
    close(
        result.regret.checked_value().unwrap(),
        2.451_896_145_169_544,
        2e-13,
    );
    close(
        result.reach(3).unwrap().checked_value().unwrap(),
        3.999_126_029_167_098_4,
        2e-13,
    );
    close(
        adj.terminal_height(0).unwrap().checked_value().unwrap(),
        0.212_327_053_999_257_1,
        2e-13,
    );
    close(
        adj.block_scale(3).unwrap().checked_value().unwrap(),
        14.817_137_076_805_31,
        2e-13,
    );
    close(
        adj.block_scale(5).unwrap().checked_value().unwrap(),
        0.004_227_329_829_196_925,
        2e-13,
    );
}
