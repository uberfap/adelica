use std::collections::BTreeSet;
use tensor_geometry::planar_kappa::{
    KAPPA_INTERVAL_DENOMINATOR as Q, KappaMstLimits, KappaReferenceError, KappaReferenceLimits,
    MAX_KAPPA_MST_SITES, planar_kappa_mst, planar_kappa_reference,
};

const REFERENCE: KappaReferenceLimits = KappaReferenceLimits {
    max_sites: 32,
    max_cells: 512,
    max_work: 20_000_000,
};

fn parity(points: &[(i32, i32)]) {
    let reference = planar_kappa_reference(points, REFERENCE).unwrap();
    let sweep = planar_kappa_mst(points, KappaMstLimits::default()).unwrap();
    assert_eq!(
        sweep, reference,
        "full interval/witness parity for {points:?}"
    );
}

fn seeded(n: usize, mut state: u32) -> Vec<(i32, i32)> {
    let mut draw = move || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state % 20_001) as i32 - 10_000
    };
    (0..n).map(|_| (draw(), draw())).collect()
}

#[test]
fn sweep_agrees_on_every_nontrivial_subset_of_a_tied_grid() {
    let grid: Vec<_> = (0..3).flat_map(|x| (0..3).map(move |y| (x, y))).collect();
    for mask in 1_u32..1 << grid.len() {
        if mask.count_ones() < 2 {
            continue;
        }
        let mut points: Vec<_> = grid
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| (mask & (1 << i) != 0).then_some(p))
            .collect();
        parity(&points);
        points.reverse();
        parity(&points);
    }
}

#[test]
fn sweep_agrees_at_the_antipodal_seam_extremes_and_seeded_clouds() {
    parity(&[(0, 0), (0, 7)]);
    parity(&[(0, 0), (3, 0), (0, 4)]);
    parity(&[
        (i32::MIN, i32::MIN),
        (i32::MIN, i32::MAX),
        (i32::MAX, i32::MAX),
        (i32::MAX, i32::MIN),
        (0, 0),
        (1, 0),
    ]);
    for n in [2, 4, 8, 16, 24, 32] {
        for seed in [2, 231, 8827, 0x5028] {
            parity(&seeded(n, seed));
        }
    }
}

#[test]
fn sixty_four_site_masks_and_witnesses_are_checked_independently() {
    let limits = KappaMstLimits::default();
    let line: Vec<_> = (0..64).map(|i| (0, i)).collect();
    let result = planar_kappa_mst(&line, limits).unwrap();
    assert_eq!(result.angular_cells, 1);
    assert_eq!(result.cuts.len(), 63);
    assert_eq!(
        (result.kappa.lower_units, result.kappa.upper_units),
        (63 * Q, 63 * Q)
    );
    assert_eq!(result.cuts.last().unwrap().side_mask, u64::MAX >> 1);
    assert_eq!(result.cuts.last().unwrap().crossing_pair, (62, 63));

    let mut points = seeded(64, 0x5028);
    points[0] = (i32::MIN, i32::MIN);
    points[63] = (i32::MAX, i32::MAX);
    assert_eq!(
        points.iter().collect::<BTreeSet<_>>().len(),
        MAX_KAPPA_MST_SITES
    );
    let result = planar_kappa_mst(&points, limits).unwrap();
    assert!(result.angular_cells > 1800);
    for cut in result.cuts {
        let mask = cut.side_mask;
        assert_eq!(mask & 1, 1);
        assert_ne!(mask, u64::MAX);
        let mut expected = (u128::MAX, usize::MAX, usize::MAX);
        for (i, &(x, y)) in points.iter().enumerate() {
            for (j, &(u, v)) in points.iter().enumerate().skip(i + 1) {
                if ((mask >> i) ^ (mask >> j)) & 1 != 0 {
                    let dx = i128::from(x) - i128::from(u);
                    let dy = i128::from(y) - i128::from(v);
                    expected = expected.min(((dx * dx + dy * dy) as u128, i, j));
                }
            }
        }
        assert_eq!(
            (
                cut.minimum_distance_squared,
                cut.crossing_pair.0,
                cut.crossing_pair.1
            ),
            expected
        );
    }
}

#[test]
fn sweep_budget_is_deterministic_and_does_not_return_partial_results() {
    let points = seeded(24, 13);
    let limits = KappaMstLimits::default();
    assert_eq!(
        planar_kappa_mst(&points[..1], limits),
        Err(KappaReferenceError::TooFewSites)
    );
    assert_eq!(
        planar_kappa_mst(&[points[0]; 2], limits),
        Err(KappaReferenceError::DuplicateSites {
            first: 0,
            second: 1
        })
    );
    assert_eq!(
        planar_kappa_mst(&[(0, 0); 65], limits),
        Err(KappaReferenceError::BudgetExhausted { stage: "sites" })
    );
    assert_eq!(
        planar_kappa_mst(
            &points,
            KappaMstLimits {
                max_cells: 0,
                ..limits
            }
        ),
        Err(KappaReferenceError::BudgetExhausted {
            stage: "angular cells"
        })
    );
    let (mut lo, mut hi) = (0, limits.max_work);
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if planar_kappa_mst(
            &points,
            KappaMstLimits {
                max_work: mid,
                ..limits
            },
        )
        .is_ok()
        {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let complete = planar_kappa_mst(
        &points,
        KappaMstLimits {
            max_work: hi,
            ..limits
        },
    )
    .unwrap();
    assert_eq!(complete, planar_kappa_mst(&points, limits).unwrap());
    assert_eq!(
        planar_kappa_mst(
            &points,
            KappaMstLimits {
                max_work: lo,
                ..limits
            }
        ),
        Err(KappaReferenceError::BudgetExhausted { stage: "report" })
    );
    assert!(
        planar_kappa_reference(
            &points,
            KappaReferenceLimits {
                max_work: hi,
                ..REFERENCE
            }
        )
        .is_err()
    );
}
