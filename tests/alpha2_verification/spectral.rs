use super::{Dense, decimal};
use tensor_geometry::{
    Point,
    expression::{
        Arena, BlockTerm, NodeId, Op, SensitivityError, SpectralGapEquality, SpectralGapError,
        SpectralGapLimits, spectral_gap_diagnostics,
    },
};
use std::num::{NonZeroU32, NonZeroU128};

#[derive(Clone, Copy)]
enum Side {
    Ac,
    Ab,
    Full,
}

fn fixture(
    xy: [(f64, f64); 3],
    second: Side,
    counts: [u128; 2],
    reorder: bool,
    expand: bool,
) -> (Arena, NodeId, [NodeId; 2]) {
    let points = xy.map(|(x, y)| Point::new(x, y).unwrap()).to_vec();
    let mut arena = Arena::new(points).unwrap();
    let [a, b, c] = std::array::from_fn(|i| arena.site(i).unwrap());
    let p = arena.placement(&[c, a, b]).unwrap();
    let ab = arena.placement(&[a, b]).unwrap();
    let other = match second {
        Side::Ac => arena.placement(&[c, a]).unwrap(),
        Side::Ab => ab,
        Side::Full => p,
    };
    let binary = Op::Diagonal {
        cardinality: NonZeroU32::new(2).unwrap(),
    };
    let first = arena.push(ab, binary.clone()).unwrap();
    let second = arena.push(other, binary).unwrap();
    let x = arena.push(p, Op::Lift { child: first }).unwrap();
    let y = arena.push(p, Op::Lift { child: second }).unwrap();
    let mut terms: Vec<_> = [x, y]
        .into_iter()
        .zip(counts)
        .flat_map(|(child, count)| {
            let term = BlockTerm {
                child,
                copies: NonZeroU128::new(if expand { 1 } else { count }).unwrap(),
            };
            std::iter::repeat_n(
                term,
                if expand {
                    usize::try_from(count).unwrap()
                } else {
                    1
                },
            )
        })
        .collect();
    if reorder {
        terms.reverse();
    }
    let root = arena.push(p, Op::BlockSum { terms }).unwrap();
    (arena, root, [first, second])
}

fn p(label: &str, name: &str) -> f64 {
    decimal(&format!("profile.triangle_{label}.{name}"))
}

fn close(got: f64, expected: f64) {
    let tolerance = 8e-13 * expected.abs();
    assert!(
        (got - expected).abs() <= tolerance,
        "wanted {expected:.16e}, got {got:.16e}"
    );
}

const TRIANGLE: [(f64, f64); 3] = [(0., 0.), (3., 0.), (0., 4.)];

#[test]
fn counted_weighted_policy_matches_independent_probabilities_and_entropy() {
    for (label, counts) in [
        ("mixed", [1, 1]),
        ("weighted", [3, 7]),
        ("huge", [1, 1 << 127]),
    ] {
        let (mut arena, root, nodes) = fixture(TRIANGLE, Side::Ac, counts, false, false);
        let full = arena.node(root).unwrap().placement;
        let twice = arena
            .push(
                full,
                Op::Product {
                    children: vec![root, root],
                },
            )
            .unwrap();
        let plan = arena.plan(&[root, twice, root]).unwrap();
        let policy = plan.sensitivity().unwrap();
        let prob = p(label, "prob_first");
        let entropy = p(label, "per_copy_entropy");
        close(policy.height(root).unwrap(), p(label, "spectral"));
        close(
            policy.group_log_probabilities(root).unwrap()[0].exp2(),
            prob,
        );
        close(
            policy.block_entropy(root).unwrap().estimate().unwrap(),
            entropy,
        );
        let adjoints = policy.scalar_adjoints(twice).unwrap();
        close(
            adjoints.block_scale(root).unwrap().estimate().unwrap(),
            2. * entropy,
        );
        close(
            adjoints.height(nodes[0]).unwrap().estimate().unwrap(),
            2. * prob,
        );
        close(
            adjoints.height(nodes[1]).unwrap().estimate().unwrap(),
            2. * (1. - prob),
        );

        let (reverse_arena, reverse, _) = fixture(TRIANGLE, Side::Ac, counts, true, false);
        let reverse_plan = reverse_arena.plan(&[reverse]).unwrap();
        let reverse_policy = reverse_plan.sensitivity().unwrap();
        close(
            reverse_policy.height(reverse).unwrap(),
            policy.height(root).unwrap(),
        );
        close(
            reverse_policy.group_log_probabilities(reverse).unwrap()[1].exp2(),
            prob,
        );
        close(
            reverse_policy
                .block_entropy(reverse)
                .unwrap()
                .estimate()
                .unwrap(),
            entropy,
        );

        if label == "weighted" {
            let (full_arena, full, _) = fixture(TRIANGLE, Side::Ac, counts, false, true);
            let plan = full_arena.plan(&[full]).unwrap();
            let expanded = plan.sensitivity().unwrap();
            close(expanded.height(full).unwrap(), policy.height(root).unwrap());
            close(
                expanded.block_entropy(full).unwrap().estimate().unwrap(),
                entropy,
            );
            let group = expanded.group_log_probabilities(full).unwrap();
            close(group[..3].iter().map(|x| x.exp2()).sum(), prob);
        }
    }
}

#[test]
fn frozen_policy_and_zero_scale_follow_the_separate_contracts() {
    let (a, root, _) = fixture(TRIANGLE, Side::Ac, [1, 1], false, false);
    let swapped = [(0., 0.), (4., 0.), (0., 3.)];
    let (b, moved, _) = fixture(swapped, Side::Ac, [1, 1], false, false);
    let a_plan = a.plan(&[root]).unwrap();
    let b_plan = b.plan(&[moved]).unwrap();
    let a_sens = a_plan.sensitivity().unwrap();
    let b_sens = b_plan.sensitivity().unwrap();
    let retargeted = a_sens.retarget(root, &b_sens, moved).unwrap();
    let prob = p("mixed", "prob_first");
    let source_entropy = p("mixed", "per_copy_entropy");
    close(retargeted.target_height, p("mixed", "spectral"));
    close(
        retargeted.frozen_height.estimate().unwrap(),
        4. * prob + 3. * (1. - prob) + 6. * source_entropy,
    );
    close(retargeted.regret.estimate().unwrap(), 1. - 2. * prob);

    let (scaled, id, _) = fixture(
        TRIANGLE.map(|(x, y)| (7. - 8. * y, 3. + 8. * x)),
        Side::Ac,
        [1, 1],
        false,
        false,
    );
    let scale_plan = scaled.plan(&[id]).unwrap();
    let ss = scale_plan.sensitivity().unwrap();
    let transfer = a_sens.retarget(root, &ss, id).unwrap();
    close(transfer.target_height, 8. * retargeted.target_height);
    close(
        transfer.frozen_height.estimate().unwrap(),
        8. * retargeted.target_height,
    );
    assert!(transfer.regret.estimate().unwrap() < 1e-24);

    let mut arena = Arena::new(vec![Point::new(0., 0.).unwrap()]).unwrap();
    let site = arena.site(0).unwrap();
    let place = arena.placement(&[site]).unwrap();
    let unit = arena.push(place, Op::Unit).unwrap();
    let block = arena
        .push(
            place,
            Op::BlockSum {
                terms: [1, 3]
                    .map(|count| BlockTerm {
                        child: unit,
                        copies: NonZeroU128::new(count).unwrap(),
                    })
                    .to_vec(),
            },
        )
        .unwrap();
    let plan = arena.plan(&[block]).unwrap();
    let sensitivity = plan.sensitivity().unwrap();
    assert_eq!(sensitivity.height(block), Some(0.));
    close(
        sensitivity
            .block_entropy(block)
            .unwrap()
            .estimate()
            .unwrap(),
        2.,
    );
    close(
        sensitivity.group_log_probabilities(block).unwrap()[0].exp2(),
        0.25,
    );
    assert!(
        matches!(sensitivity.scalar_adjoints(block),Err(SensitivityError::ZeroScaleBlock(id)) if id == block)
    );
}

#[test]
fn spectral_gap_triangle_reports_exact_ranks_and_refinement() {
    for (label, side, count) in [
        ("mixed", Side::Ac, 1_u128),
        ("equal", Side::Ab, 1),
        ("huge", Side::Ac, 1 << 127),
    ] {
        let (arena, root, _) = fixture(TRIANGLE, side, [1, count], false, false);
        let l = SpectralGapLimits::default();
        let output = spectral_gap_diagnostics(&arena, root, l, Some(&[10, 8, 7])).unwrap();
        close(output.spectral_cost.unwrap(), p(label, "spectral"));
        close(output.integrated_cut_cost.unwrap(), p(label, "integral"));
        close(output.explained_gap.unwrap(), p(label, "gap"));
        let order: Vec<_> = output.cuts.iter().map(|cut| cut.side.clone()).collect();
        assert_eq!(
            order,
            [
                vec![false, false, true],
                vec![false, true, false],
                vec![false, true, true],
            ]
        );
        if label == "huge" {
            // Difference of the separately rounded totals cannot resolve the
            // gap. Its exact witness and local positive KL can still see it.
            assert_eq!(output.spectral_cost, output.integrated_cut_cost);
        } else {
            let x = Dense::diagonal(3, &[0, 1], 2);
            let y = Dense::diagonal(3, if label == "equal" { &[0, 1] } else { &[0, 2] }, 2);
            let d = Dense::blocks(3, &[0, 1, 2], &[(&x, 1), (&y, 1)]);
            for (row, m) in output.cuts.iter().zip([4, 2, 6]) {
                assert_eq!(row.rank.checked_value(), Some(d.rank(m) as u128));
            }
        }
        assert_eq!(
            matches!(output.equality, SpectralGapEquality::Equal),
            label == "equal"
        );
        let complete = output.refinement.unwrap();
        close(complete.score.unwrap(), p(label, "integral"));
        close(complete.gain_from_coarse.unwrap(), p(label, "gap"));
        assert_eq!(
            complete
                .cells
                .iter()
                .map(|cell| cell.label)
                .collect::<Vec<_>>(),
            [7, 8, 10]
        );
        assert!(
            complete
                .cells
                .iter()
                .all(|cell| cell.equality_to_cut_integral == SpectralGapEquality::Equal)
        );
        let bad = spectral_gap_diagnostics(&arena, root, l, Some(&[0]));
        assert!(matches!(
            bad,
            Err(SpectralGapError::PartitionLength {
                expected: 3,
                actual: 1
            })
        ));
    }
}

#[test]
fn rare_unrounded_cut_can_be_the_only_exact_inequality_witness() {
    let h = 2_f64.powi(-600);
    let (narrow, root, _) = fixture(
        [(-1., 0.), (1., 0.), (0., h)],
        Side::Full,
        [1, 1],
        false,
        false,
    );
    let l = SpectralGapLimits::default();
    let out = spectral_gap_diagnostics(&narrow, root, l, None).unwrap();
    assert_eq!(out.integrated_cut_cost, None);
    assert_eq!(out.explained_gap, None);
    let SpectralGapEquality::Strict(witness) = out.equality else {
        panic!("strict despite underflow")
    };
    assert_eq!(witness.node, root);
    assert!(
        [witness.reference_cut, witness.other_cut]
            .into_iter()
            .any(|i| {
                let cut = &out.cuts[i];
                cut.side == [false, false, true]
                    && cut.estimated_mass.is_none()
                    && cut.rank.checked_value() == Some(3)
            })
    );

    let (flat, root, _) = fixture(
        [(-1., 0.), (1., 0.), (0., 0.)],
        Side::Full,
        [1, 1],
        false,
        false,
    );
    let out = spectral_gap_diagnostics(&flat, root, l, None).unwrap();
    assert_eq!(out.equality, SpectralGapEquality::Equal);
    assert_eq!(out.cuts.len(), 2);
    assert_eq!(out.explained_gap, Some(0.));
}
