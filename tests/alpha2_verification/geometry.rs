use super::{angular_masses, canonical, decimal, flags};
use tensor_geometry::{
    Point,
    planar_cuts::{
        PlanarCutBudget, PlanarCutError, PlanarCutSeparation, planar_cut_measure, planar_cuts,
    },
};

use std::collections::BTreeMap;

const LARGE: PlanarCutBudget = PlanarCutBudget {
    max_pairs: 128,
    max_mask_entries: 4_096,
};

fn points(xy: &[(f64, f64)]) -> Vec<Point> {
    xy.iter().map(|&(x, y)| Point::new(x, y).unwrap()).collect()
}

fn mask(side: &[bool]) -> usize {
    side.iter()
        .enumerate()
        .fold(0, |acc, (i, yes)| acc | (usize::from(*yes) << i))
}

fn close(got: f64, expected: f64, atol: f64) {
    assert!(
        (got - expected).abs() <= atol.max(2e-14 * expected.abs()),
        "expected {expected:.16e}, observed {got:.16e}"
    );
}

#[test]
fn narrow_strict_support_survives_rounding_and_is_distinct_from_touching() {
    let eps = 2_f64.powi(-52);
    let tiny = 2_f64.powi(-600);
    type Case<'a> = (&'a [(f64, f64)], usize, PlanarCutSeparation, Option<f64>);
    let cases: [Case<'_>; 6] = [
        (
            &[(-2., 0.), (2., 0.), (-1., eps), (1., eps)],
            0b1100,
            PlanarCutSeparation::Strict,
            Some(decimal("mass.near_touch.12")),
        ),
        (
            &[(-2., 0.), (2., 0.), (-1., 0.), (1., 0.)],
            0b1100,
            PlanarCutSeparation::ZeroBoundary,
            Some(0.),
        ),
        (
            &[(-2., 0.), (2., 0.), (0., -1.), (0., 1.)],
            0b1100,
            PlanarCutSeparation::ZeroInterior,
            Some(0.),
        ),
        (
            &[(-1., 0.), (1., 0.), (0., tiny)],
            0b0100,
            PlanarCutSeparation::Strict,
            None,
        ),
        (
            &[(-f64::MAX, 0.), (f64::MAX, 0.)],
            0b0010,
            PlanarCutSeparation::Strict,
            None,
        ),
        (
            &[(0., 0.), (-0., 0.), (1., 0.)],
            0b0010,
            PlanarCutSeparation::ZeroBoundary,
            Some(0.),
        ),
    ];
    for (xy, cut, separation, estimated) in cases {
        let p = points(xy);
        let side: Vec<_> = (0..p.len()).map(|i| (cut & (1 << i)) != 0).collect();
        let other: Vec<_> = side.iter().map(|x| !x).collect();
        let actual = planar_cut_measure(&p, &side, 32).unwrap();
        let complement = planar_cut_measure(&p, &other, 32).unwrap();
        assert_eq!(actual.separation, separation, "coordinates={xy:?}");
        assert_eq!(complement.separation, separation);
        let all = planar_cuts(&p, LARGE).unwrap();
        let row = all.iter().find(|row| row.side == side);
        if separation == PlanarCutSeparation::Strict {
            assert_eq!(row.map(|row| row.measure.separation), Some(separation));
        } else {
            assert!(row.is_none());
        }
        let estimates = [
            actual.estimated_mass,
            complement.estimated_mass,
            row.map_or(Some(0.), |row| row.measure.estimated_mass),
        ];
        for got in estimates {
            match (got, estimated) {
                (Some(got), Some(want)) => close(got, want, 0.),
                (None, None) => {}
                _ => panic!("mass estimate status differs for {xy:?}: {got:?} / {estimated:?}"),
            }
        }
    }

    assert!(matches!(
        planar_cut_measure(&points(&super::SQUARE), &flags::<4>(0b1100), 3),
        Err(PlanarCutError::DifferenceBudget)
    ));
    assert!(matches!(
        planar_cuts(
            &points(&super::SQUARE),
            PlanarCutBudget {
                max_pairs: 5,
                ..LARGE
            }
        ),
        Err(PlanarCutError::PairBudget)
    ));
    assert!(matches!(
        planar_cuts(
            &points(&super::SQUARE),
            PlanarCutBudget {
                max_mask_entries: 23,
                ..LARGE
            }
        ),
        Err(PlanarCutError::MaskBudget)
    ));
    let no_budget = PlanarCutBudget {
        max_pairs: 0,
        max_mask_entries: 0,
    };
    assert!(
        planar_cuts(&points(&[(1., 1.), (1., 1.)]), no_budget)
            .unwrap()
            .is_empty()
    );
}

fn draw(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*seed >> 32) % 13) as f64 - 6.
}

#[test]
fn independent_small_grid_cut_profiles_and_permutation_invariance() {
    let mut seed = 0x3dea_20a6_b4c8_3015;
    for run in 0..96 {
        let n = 2 + run % 5;
        let mut xy: Vec<_> = (0..n).map(|_| (draw(&mut seed), draw(&mut seed))).collect();
        if run % 4 == 0 {
            xy[n - 1] = xy[0];
        }
        if run % 5 == 0 {
            for (x, y) in &mut xy {
                *y = 2. * *x - 3.;
            }
        }
        let p = points(&xy);
        let actual = planar_cuts(&p, LARGE).unwrap();
        assert!(actual.windows(2).all(|pair| pair[0].side < pair[1].side));
        let want = angular_masses(&xy);
        let tab: BTreeMap<_, _> = actual
            .iter()
            .map(|row| {
                assert!(!row.side[0]);
                assert_eq!(row.measure.separation, PlanarCutSeparation::Strict);
                (mask(&row.side), row.measure.estimated_mass.unwrap())
            })
            .collect();
        assert_eq!(
            tab.keys().collect::<Vec<_>>(),
            want.keys().collect::<Vec<_>>(),
            "{xy:?}"
        );
        for (m, &weight) in &want {
            close(tab[m], weight, 5e-14);
        }
        for m in (1..1 << (n - 1)).map(|k| k << 1) {
            let side: Vec<_> = (0..n).map(|i| (m & (1 << i)) != 0).collect();
            let given = planar_cut_measure(&p, &side, 100).unwrap();
            if let Some(&weight) = want.get(&m) {
                assert_eq!(given.separation, PlanarCutSeparation::Strict);
                close(given.estimated_mass.unwrap(), weight, 5e-14);
            } else {
                assert_ne!(given.separation, PlanarCutSeparation::Strict);
                assert_eq!(given.estimated_mass, Some(0.));
            }
        }
        xy.reverse();
        for row in planar_cuts(&points(&xy), LARGE).unwrap() {
            let reverse: Vec<_> = row.side.iter().rev().copied().collect();
            let original = canonical(mask(&reverse), n);
            close(row.measure.estimated_mass.unwrap(), want[&original], 5e-14);
        }
    }
}
