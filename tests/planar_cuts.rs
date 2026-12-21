use tensor_geometry::planar_cuts::{
    PlanarCut, PlanarCutBudget, PlanarCutError, PlanarCutMeasure, PlanarCutSeparation,
    planar_cut_measure, planar_cuts,
};
use tensor_geometry::{Point, semiperimeter};

const BIG: PlanarCutBudget = PlanarCutBudget {
    max_pairs: 1024,
    max_mask_entries: 65_536,
};

fn p(x: f64, y: f64) -> Point {
    Point::new(x, y).unwrap()
}

fn find<'a>(cuts: &'a [PlanarCut], side: &[bool]) -> &'a PlanarCutMeasure {
    &cuts.iter().find(|c| c.side == side).unwrap().measure
}

fn close(got: f64, expected: f64) {
    let relative = (got / expected - 1.0).abs();
    assert!(
        relative <= 2e-13,
        "{got:e} vs {expected:e}, relative {relative:e}"
    );
}

#[test]
fn vertical_boundary_signed_zero_and_distinct_labels() {
    // At directions 0 and pi all four projections tie, but the open interval
    // has three strictly ordered coordinate groups. Input order is not y order.
    let sites = [p(0.0, 3.0), p(-0.0, 2.0), p(0.0, 2.0), p(0.0, -4.0)];
    let cuts = planar_cuts(&sites, BIG).unwrap();
    assert_eq!(
        cuts.iter().map(|c| c.side.clone()).collect::<Vec<_>>(),
        [
            vec![false, false, false, true],
            vec![false, true, true, true]
        ]
    );
    assert_eq!(cuts[0].measure.estimated_mass, Some(6.0));
    assert_eq!(cuts[1].measure.estimated_mass, Some(1.0));
    assert_eq!(
        planar_cut_measure(&sites, &[false, false, true, true], 4)
            .unwrap()
            .separation,
        PlanarCutSeparation::ZeroBoundary
    );
}

#[test]
fn simultaneous_ties_are_atomic_and_flank_contributes_once() {
    let sites = [p(0.0, 0.0), p(3.0, 0.0), p(3.0, 4.0), p(0.0, 4.0)];
    let cuts = planar_cuts(&sites, BIG).unwrap();
    // Event pi/2 reverses two independent tied blocks. Neither intermediate
    // alternating prefix is a cut. The shared flank has the unchanged cut.
    assert_eq!(cuts.len(), 6);
    assert!(!cuts.iter().any(|c| c.side == [false, true, false, true]));
    close(
        find(&cuts, &[false, false, true, true])
            .estimated_mass
            .unwrap(),
        2.0,
    );
    for cut in cuts {
        let direct = planar_cut_measure(&sites, &cut.side, 4).unwrap();
        assert_eq!(direct.separation, PlanarCutSeparation::Strict);
        close(
            cut.measure.estimated_mass.unwrap(),
            direct.estimated_mass.unwrap(),
        );
    }
}

#[test]
fn half_turn_and_almost_antipodal_arc_estimates() {
    for h in [f64::from_bits(1), 1.0, 1e307] {
        let sites = [p(0.0, 0.0), p(0.0, h)];
        assert_eq!(
            planar_cuts(&sites, BIG).unwrap()[0].measure.estimated_mass,
            Some(h)
        );
    }
    // The active gap between the first two sites covers an arc of width
    // pi-2*atan(delta). Endpoint depths are near delta, but tan(width/2)
    // is larger than f64::MAX. Their product is still of ordinary size.
    let delta = f64::from_bits(1);
    let sites = [p(0.0, 0.0), p(0.0, 1.0), p(delta, 2.0), p(-delta, 2.0)];
    let cut = [false, true, true, true];
    let direct = planar_cut_measure(&sites, &cut, 3).unwrap();
    let cuts = planar_cuts(&sites, BIG).unwrap();
    close(find(&cuts, &cut).estimated_mass.unwrap(), 1.0);
    close(direct.estimated_mass.unwrap(), 1.0);
}

#[test]
fn narrow_arc_underflow_and_coordinate_overflow_never_change_support() {
    let tiny = f64::from_bits(1);
    let group = [false, true, true];
    let points = [p(0.0, 0.0), p(tiny, -1.0), p(tiny, 1.0)];
    let cuts = planar_cuts(&points, BIG).unwrap();
    assert_eq!(
        *find(&cuts, &group),
        PlanarCutMeasure {
            separation: PlanarCutSeparation::Strict,
            estimated_mass: None
        }
    );
    // The exact mass is tiny²/(sqrt(1+tiny²)+1), positive but below tiny/2.
    let touching = [p(0.0, 0.0), p(0.0, -1.0), p(0.0, 1.0)];
    assert!(
        !planar_cuts(&touching, BIG)
            .unwrap()
            .iter()
            .any(|c| c.side == group)
    );
    assert_eq!(
        planar_cut_measure(&touching, &group, 2).unwrap(),
        PlanarCutMeasure {
            separation: PlanarCutSeparation::ZeroBoundary,
            estimated_mass: Some(0.0)
        }
    );

    let width = 1e154;
    let h = f64::MAX;
    let points = [p(0.0, -h), p(0.0, h), p(width, -h), p(width, h)];
    let cuts = planar_cuts(&points, BIG).unwrap();
    let mass = find(&cuts, &[false, false, true, true])
        .estimated_mass
        .unwrap();
    // Rationalized sqrt((2h)^2+width²)−2h; no intermediate 2h needed.
    close(mass, 0.25 * (width / h) * width);

    let points = [p(-h, 0.0), p(h, 0.0)];
    assert_eq!(
        *find(&planar_cuts(&points, BIG).unwrap(), &[false, true]),
        PlanarCutMeasure {
            separation: PlanarCutSeparation::Strict,
            estimated_mass: None
        }
    );

    let n = 2.0_f64.powi(51);
    // Difference vectors with an exact determinant of one, even when rounded
    // products would appear equal. This wedge must neither disappear nor merge.
    let points = [p(0.0, 0.0), p(2.0 * n, 2.0 * (n - 1.0)), p(n + 1.0, n)];
    let side = [false, false, true];
    let cuts = planar_cuts(&points, BIG).unwrap();
    let a = find(&cuts, &side).estimated_mass.unwrap();
    let h = n.hypot(n - 1.0);
    close(a, 0.5 / h / h / h);
}

#[test]
fn pair_work_and_retained_masks_are_separate_and_checked() {
    let sites = [
        p(0.0, 0.0),
        p(3.0, 0.0),
        p(3.0, 4.0),
        p(0.0, 4.0),
        p(0.0, 4.0),
    ];
    assert_eq!(
        planar_cuts(
            &sites,
            PlanarCutBudget {
                max_pairs: 5,
                max_mask_entries: 100
            }
        ),
        Err(PlanarCutError::PairBudget)
    );
    assert_eq!(
        planar_cuts(
            &sites,
            PlanarCutBudget {
                max_pairs: 6,
                max_mask_entries: 29
            }
        ),
        Err(PlanarCutError::MaskBudget)
    );
    assert_eq!(
        planar_cuts(
            &sites,
            PlanarCutBudget {
                max_pairs: 6,
                max_mask_entries: 30
            }
        )
        .unwrap()
        .len(),
        6
    );
    let zero = PlanarCutBudget {
        max_pairs: 0,
        max_mask_entries: 0,
    };
    assert!(planar_cuts(&[], zero).unwrap().is_empty());
    assert!(planar_cuts(&[p(0.0, 0.0); 4], zero).unwrap().is_empty());
}

type IPoint = (i128, i128);

fn cross(a: IPoint, b: IPoint) -> i128 {
    a.0 * b.1 - a.1 * b.0
}

// By planar Carathéodory, intersecting sides admit a certificate involving
// at most three pair differences. No orientation sorting, projected sweep,
// or difference hull from the implementation is used here.
fn strict_integer_oracle(sites: &[IPoint], side: &[bool]) -> bool {
    let mut differences = Vec::new();
    for (&a, &which) in sites.iter().zip(side) {
        if which {
            continue;
        }
        for (&b, &which) in sites.iter().zip(side) {
            if which {
                differences.push((a.0 - b.0, a.1 - b.1));
            }
        }
    }
    if differences.contains(&(0, 0)) {
        return false;
    }
    for (i, &a) in differences.iter().enumerate() {
        for (j, &b) in differences.iter().enumerate().skip(i + 1) {
            let ab = cross(a, b);
            if ab == 0 && a.0 * b.0 + a.1 * b.1 < 0 {
                return false;
            }
            for &c in &differences[j + 1..] {
                let (bc, ca) = (cross(b, c), cross(c, a));
                if (ab > 0 && bc > 0 && ca > 0) || (ab < 0 && bc < 0 && ca < 0) {
                    return false;
                }
            }
        }
    }
    true
}

#[test]
fn independently_exhaustive_realizable_masks_and_different_mass_formulations() {
    let mut state = 391_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        i128::from((state >> 60) as u8) % 7 - 3
    };
    for trial in 0..192 {
        let n = 2 + trial % 7;
        let sites: Vec<_> = (0..n).map(|_| (next(), next())).collect();
        let points: Vec<_> = sites.iter().map(|&(x, y)| p(x as f64, y as f64)).collect();
        let mut expected = Vec::new();
        for mask in 1..(1 << (sites.len() - 1)) {
            let mut side = vec![false];
            side.extend((0..sites.len() - 1).map(|j| mask & (1 << j) != 0));
            let exact = planar_cut_measure(&points, &side, 64).unwrap();
            let strict = strict_integer_oracle(&sites, &side);
            assert_eq!(
                strict,
                exact.separation == PlanarCutSeparation::Strict,
                "{sites:?} {side:?}"
            );
            if strict {
                expected.push(PlanarCut {
                    side,
                    measure: exact,
                });
            }
        }
        expected.sort_unstable_by(|a, b| a.side.cmp(&b.side));
        let swept = planar_cuts(&points, BIG).unwrap();
        assert_eq!(swept.len(), expected.len(), "{sites:?}");
        if !swept.is_empty() {
            let mass_sum = swept
                .iter()
                .map(|cut| cut.measure.estimated_mass.unwrap())
                .sum();
            close(mass_sum, semiperimeter(&points).unwrap());
        }
        for (got, want) in swept.into_iter().zip(expected) {
            assert_eq!(got.side, want.side, "{sites:?}");
            assert_eq!(got.measure.separation, PlanarCutSeparation::Strict);
            close(
                got.measure.estimated_mass.unwrap(),
                want.measure.estimated_mass.unwrap(),
            );
        }
    }
}

#[test]
fn binary_similarities_and_rotation_preserve_masks_and_scale_masses() {
    let source = [
        (1., 1.),
        (1., 3.),
        (0., -3.),
        (-3., 1.),
        (5., -4.),
        (1., 1.),
        (3., 2.),
    ];
    let base: Vec<_> = source.iter().map(|&(x, y)| p(x, y)).collect();
    let expected = planar_cuts(&base, BIG).unwrap();
    for power in [-1022, -500, 500, 1018] {
        let scale = 2.0_f64.powi(power);
        let points: Vec<_> = source
            .iter()
            .map(|&(x, y)| p((-y + 2.) * scale, (x - 1.) * scale))
            .collect();
        let got = planar_cuts(&points, BIG).unwrap();
        assert_eq!(got.len(), expected.len());
        for (a, b) in got.iter().zip(&expected) {
            assert_eq!(a.side, b.side);
            close(
                a.measure.estimated_mass.unwrap() / scale,
                b.measure.estimated_mass.unwrap(),
            );
        }
    }
}

#[test]
fn prescribed_cut_rejects_malformed_partitions_and_pair_budget() {
    let points = [p(0.0, 0.0), p(1.0, 0.0), p(1.0, 1.0)];
    assert_eq!(
        planar_cut_measure(&points, &[false, true], 3),
        Err(PlanarCutError::PartitionLength {
            expected: 3,
            actual: 2
        })
    );
    assert_eq!(
        planar_cut_measure(&points, &[false; 3], 3),
        Err(PlanarCutError::TrivialPartition)
    );
    assert_eq!(
        planar_cut_measure(&points, &[false, true, true], 1),
        Err(PlanarCutError::DifferenceBudget)
    );
}
