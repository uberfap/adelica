use std::num::{NonZeroU32, NonZeroU128, NonZeroUsize};

use tensor_geometry::Point;
use tensor_geometry::certified_costs::Enclosure;
use tensor_geometry::expression::{
    Arena, BlockTerm, CertifiedPlanarRankError, CertifiedPlanarRankLimits, CircuitError,
    ExpressionLimits, InvariantError, InvariantLimits, NodeId, Op, PlanResource,
    certified_planar_rank_integral, expression_cut_rank,
};
use tensor_geometry::planar_kappa::{KappaMstLimits, KappaReferenceError, planar_kappa_mst};

fn point(x: f64, y: f64) -> Point {
    Point::new(x, y).unwrap()
}

fn wires(
    points: Vec<Point>,
    included: &[usize],
    wire_specs: &[(usize, usize, u32)],
) -> (Arena, NodeId) {
    let mut arena = Arena::new(points).unwrap();
    let sites: Vec<_> = (0..arena.points().len())
        .map(|i| arena.site(i).unwrap())
        .collect();
    let placement = arena
        .placement(&included.iter().map(|&i| sites[i]).collect::<Vec<_>>())
        .unwrap();
    let mut children = Vec::new();
    for &(i, j, dimension) in wire_specs {
        let local = arena.placement(&[sites[i], sites[j]]).unwrap();
        children.push(
            arena
                .push(
                    local,
                    Op::Diagonal {
                        cardinality: NonZeroU32::new(dimension).unwrap(),
                    },
                )
                .unwrap(),
        );
    }
    let root = arena.push(placement, Op::Product { children }).unwrap();
    (arena, root)
}

fn encloses(interval: Enclosure, value: f64) {
    assert!(
        interval.lower() <= value && value <= interval.upper(),
        "{interval:?} misses {value}"
    );
}

#[test]
fn collinear_product_reports_independent_mass_rank_and_integral() {
    // The unusual label order and unused fractional point must not change
    // canonical masks. Between successive coordinates the masses are 2,3,4.
    let points = vec![
        point(9., 0.),
        point(0., 0.),
        point(5., 0.),
        point(2., 0.),
        point(0.5, 3.),
    ];
    let (arena, root) = wires(points, &[3, 0, 2, 1], &[(1, 2, 2), (3, 0, 4)]);
    let result = certified_planar_rank_integral(&arena, root, Default::default()).unwrap();
    assert_eq!(
        result
            .sites
            .iter()
            .map(|site| site.index())
            .collect::<Vec<_>>(),
        [0, 1, 2, 3]
    );
    let geometry = planar_kappa_mst(&[(9, 0), (0, 0), (5, 0), (2, 0)], Default::default()).unwrap();
    assert_eq!(result.kappa, geometry.kappa);
    assert_eq!(result.angular_cells, geometry.angular_cells);
    assert_eq!(result.cuts.len(), 3);
    for ((row, cut), (mask, rank, mass, term)) in
        result
            .cuts
            .iter()
            .zip(geometry.cuts)
            .zip([(1, 4, 4., 8.), (5, 8, 3., 9.), (13, 2, 2., 2.)])
    {
        assert_eq!(row.geometry, cut);
        assert_eq!(row.geometry.side_mask, mask);
        assert_eq!(row.rank.checked_value(), Some(rank));
        encloses(row.mass, mass);
        encloses(row.integrated_log_rank, term);
    }
    encloses(result.total_cut_mass, 9.0);
    encloses(result.integrated_log_cut_rank, 19.0);
    assert!(result.integrated_log_cut_rank.upper() - result.integrated_log_cut_rank.lower() < 1e-6);
}

#[test]
fn noncollinear_wire_cost_oracle_and_each_cut_rank_agree() {
    // An independent Crofton calibration: the mass of all lines separating
    // the endpoints of a wire is its length. Log ranks add for the product.
    let points = vec![
        point(0., 0.),
        point(3., 4.),
        point(3., 0.),
        point(6., 0.),
        point(11., 12.),
        point(6., 12.),
    ];
    let wire_specs = [(0, 1, 2), (2, 3, 4), (3, 5, 8)];
    let (arena, root) = wires(points, &[0, 1, 2, 3, 4, 5], &wire_specs);
    let result = certified_planar_rank_integral(&arena, root, Default::default()).unwrap();
    assert!(result.cuts.len() > 5);
    for row in &result.cuts {
        let bit = |i| (row.geometry.side_mask >> i) & 1;
        let expected = wire_specs
            .iter()
            .filter(|&&(i, j, _)| bit(i) != bit(j))
            .map(|&(_, _, dimension)| u128::from(dimension))
            .product::<u128>();
        assert_eq!(row.rank.checked_value(), Some(expected));
        let side: Vec<_> = (0..6).map(|i| bit(i) == 1).collect();
        assert_eq!(
            row.rank,
            expression_cut_rank(&arena, root, &side, InvariantLimits::default()).unwrap()
        );
    }
    // Lengths 5,3,12 times log2 dimensions 1,2,3.
    encloses(result.integrated_log_cut_rank, 47.0);
    assert!(result.integrated_log_cut_rank.upper() - result.integrated_log_cut_rank.lower() < 1e-5);
}

#[test]
fn counted_sum_of_wide_ranks_is_not_truncated_to_u128() {
    let mut arena = Arena::new((0..4).map(|i| point(f64::from(i), 0.0)).collect()).unwrap();
    let ids: Vec<_> = (0..4).map(|i| arena.site(i).unwrap()).collect();
    let placement = arena.placement(&ids).unwrap();
    let diagonal = arena
        .push(
            placement,
            Op::Diagonal {
                cardinality: NonZeroU32::new(3).unwrap(),
            },
        )
        .unwrap();
    let power = arena
        .push(
            placement,
            Op::Power {
                child: diagonal,
                copies: NonZeroU128::new(100).unwrap(),
            },
        )
        .unwrap();
    let root = arena
        .push(
            placement,
            Op::BlockSum {
                terms: vec![BlockTerm {
                    child: power,
                    copies: NonZeroU128::new(2).unwrap(),
                }],
            },
        )
        .unwrap();
    let result = certified_planar_rank_integral(&arena, root, Default::default()).unwrap();
    let reference = expression_cut_rank(
        &arena,
        root,
        &[true, false, false, false],
        Default::default(),
    )
    .unwrap();
    assert!(reference.checked_value().is_none());
    assert!(result.cuts.iter().all(|row| row.rank == reference));
    // Separately, 3^12 > 2^19 and 3^5 < 2^8 certify 19/12 < log2(3) < 8/5.
    let value = result.integrated_log_cut_rank;
    assert!(value.lower() > 3.0 + 300.0 * 19.0 / 12.0);
    assert!(value.upper() < 3.0 + 300.0 * 8.0 / 5.0);
    encloses(value, 3.0 + 300.0 * 3_f64.log2());
    assert!(value.upper() - value.lower() < 1e-6);

    let limits = CertifiedPlanarRankLimits {
        exact: InvariantLimits {
            max_limbs: NonZeroUsize::new(2).unwrap(),
            ..InvariantLimits::default()
        },
        ..CertifiedPlanarRankLimits::default()
    };
    assert!(matches!(
        certified_planar_rank_integral(&arena, root, limits),
        Err(CertifiedPlanarRankError::Exact(InvariantError::LimbLimit))
    ));
}

#[test]
fn resource_failures_are_typed_and_exact_budget_is_shared() {
    let points = (0..4).map(|x| point(f64::from(x), 0.0)).collect();
    let (arena, root) = wires(points, &[0, 1, 2, 3], &[(0, 3, 2)]);
    let limits = CertifiedPlanarRankLimits::default();
    assert!(matches!(
        certified_planar_rank_integral(
            &arena,
            root,
            CertifiedPlanarRankLimits {
                geometry: KappaMstLimits {
                    max_cells: 0,
                    ..limits.geometry
                },
                ..limits
            }
        ),
        Err(CertifiedPlanarRankError::Geometry(
            KappaReferenceError::BudgetExhausted {
                stage: "angular cells"
            }
        ))
    ));
    assert!(matches!(
        certified_planar_rank_integral(
            &arena,
            root,
            CertifiedPlanarRankLimits {
                plan: ExpressionLimits {
                    max_nodes: 0,
                    ..limits.plan
                },
                ..limits
            }
        ),
        Err(CertifiedPlanarRankError::Circuit(
            CircuitError::PlanLimitExceeded {
                resource: PlanResource::Nodes,
                limit: 0
            }
        ))
    ));
    let run = |max_work| {
        certified_planar_rank_integral(
            &arena,
            root,
            CertifiedPlanarRankLimits {
                exact: InvariantLimits {
                    max_work,
                    ..limits.exact
                },
                ..limits
            },
        )
    };
    let smallest = (0..256).find(|&work| run(work).is_ok()).unwrap();
    // Three identical passes: each charges 5 flags/report + 2 planned
    // nodes + (2 sites + 1 limb) for the wire + (4 sites + 1 edge
    // + 1 initial limb + 1 copied limb) for the product.
    assert_eq!(smallest, 3 * 17);
    assert!(matches!(
        run(smallest - 1),
        Err(CertifiedPlanarRankError::Exact(InvariantError::WorkLimit))
    ));
    encloses(run(smallest).unwrap().integrated_log_cut_rank, 3.0);

    for x in [0.5, 2_147_483_648.0] {
        let (arena, root) = wires(vec![point(0., 0.), point(x, 0.)], &[0, 1], &[]);
        let invalid = arena.site(1).unwrap();
        assert!(matches!(
            certified_planar_rank_integral(&arena, root, limits),
            Err(CertifiedPlanarRankError::NonIntegerSite { site }) if site == invalid
        ));
    }
}

#[test]
fn sixty_four_site_mask_at_extreme_coordinates_has_checked_mass_conversion() {
    let points = (0..63)
        .map(|i| point(f64::from(i32::MIN + i), 0.0))
        .chain([point(f64::from(i32::MAX), 0.0)])
        .collect();
    let full: Vec<_> = (0..64).collect();
    let (arena, root) = wires(points, &full, &[(0, 63, 2)]);
    let result = certified_planar_rank_integral(&arena, root, Default::default()).unwrap();
    assert_eq!(result.cuts.len(), 63);
    assert_eq!(result.sites.len(), 64);
    assert!(
        result
            .cuts
            .iter()
            .all(|row| row.rank.checked_value() == Some(2))
    );
    encloses(result.integrated_log_cut_rank, f64::from(u32::MAX));
}

#[test]
fn sixty_four_site_cloud_calibrates_mass_by_a_known_square_hull() {
    // All non-corner points are strictly inside this 100×100 square.
    let mut positions = vec![(0, 0), (0, 100), (100, 0), (100, 100)];
    let mut state = 0x5028_u32;
    let mut draw = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state % 99 + 1) as i32
    };
    while positions.len() < 64 {
        let p = (draw(), draw());
        if !positions.contains(&p) {
            positions.push(p);
        }
    }
    let mut arena = Arena::new(
        positions
            .into_iter()
            .map(|(x, y)| point(f64::from(x), f64::from(y)))
            .collect(),
    )
    .unwrap();
    let ids: Vec<_> = (0..64).map(|i| arena.site(i).unwrap()).collect();
    let placement = arena.placement(&ids).unwrap();
    let root = arena
        .push(
            placement,
            Op::Diagonal {
                cardinality: NonZeroU32::new(4).unwrap(),
            },
        )
        .unwrap();
    let report = certified_planar_rank_integral(&arena, root, Default::default()).unwrap();
    assert!(report.cuts.len() > 1000);
    assert!(
        report
            .cuts
            .iter()
            .all(|row| row.rank.checked_value() == Some(4))
    );
    // A line crossing the square separates some sites. Total cut mass is
    // the square's semiperimeter. Every proper cut of the shared label
    // has rank 4, so the integral is twice that mass.
    encloses(report.total_cut_mass, 200.);
    encloses(report.integrated_log_cut_rank, 400.);
    assert!(report.integrated_log_cut_rank.upper() - report.integrated_log_cut_rank.lower() < 0.1);
}
