//! Explain the strict spectral gap of the padded AB/AC binary-wire sum.

use tensor_geometry::Point;
use tensor_geometry::expression::{
    Arena, BlockTerm, Op, SpectralGapEquality, SpectralGapLimits, spectral_gap_diagnostics,
};
use std::error::Error;
use std::num::{NonZeroU32, NonZeroU128};

fn close(value: Option<f64>, expected: f64) {
    assert!((value.expect("finite estimate") - expected).abs() < 1e-12);
}

fn main() -> Result<(), Box<dyn Error>> {
    let points = [(0., 0.), (3., 0.), (0., 4.)].map(|(x, y)| Point::new(x, y).unwrap());
    let mut arena = Arena::new(points.to_vec())?;
    let [a, b, c] = [arena.site(0)?, arena.site(1)?, arena.site(2)?];
    let full = arena.placement(&[a, b, c])?;
    let ab = arena.placement(&[a, b])?;
    let ac = arena.placement(&[a, c])?;
    let diagonal = Op::Diagonal {
        cardinality: NonZeroU32::new(2).unwrap(),
    };
    let wire_ab = arena.push(ab, diagonal.clone())?;
    let wire_ac = arena.push(ac, diagonal)?;
    // Padding comes before blocking; otherwise the local tensor format differs.
    let wire_ab = arena.push(full, Op::Lift { child: wire_ab })?;
    let wire_ac = arena.push(full, Op::Lift { child: wire_ac })?;
    let root = arena.push(
        full,
        Op::BlockSum {
            terms: vec![
                BlockTerm {
                    child: wire_ab,
                    copies: NonZeroU128::MIN,
                },
                BlockTerm {
                    child: wire_ac,
                    copies: NonZeroU128::MIN,
                },
            ],
        },
    )?;
    let repeated = arena.push(
        full,
        Op::BlockSum {
            terms: vec![BlockTerm {
                child: wire_ab,
                copies: NonZeroU128::new(2).unwrap(),
            }],
        },
    )?;

    // The diagnostic's lexicographic canonical cuts are 001, 010, 011.
    // Labeling each cut separately reveals the full cut information.
    let limits = SpectralGapLimits::default();
    let report = spectral_gap_diagnostics(&arena, root, limits, Some(&[0, 1, 2]))?;
    for (cut, (site, rank, mass)) in
        report
            .cuts
            .iter()
            .zip([("C", 3, 3.0), ("B", 3, 2.0), ("A", 4, 1.0)])
    {
        assert_eq!(cut.rank.checked_value(), Some(rank));
        close(cut.estimated_mass, mass);
        println!("isolate {site}: exact rank {rank}, mass {mass}");
    }
    assert_eq!(report.cuts.len(), 3);
    close(report.spectral_cost, 9.514_432_543_290_734);
    close(report.integrated_cut_cost, 9.924_812_503_605_78);
    close(report.explained_gap, 0.410_379_960_315_047);
    println!(
        "spectral {:?}; integrated {:?}; gap {:?}",
        report.spectral_cost, report.integrated_cut_cost, report.explained_gap
    );
    match report.equality {
        SpectralGapEquality::Strict(witness) => println!(
            "strict: node {}, cuts {} and {} have different exact rank ratios",
            witness.node.index(),
            witness.reference_cut,
            witness.other_cut,
        ),
        _ => panic!("expected an exact mismatch witness"),
    }
    for term in &report.contributions {
        println!(
            "node {} cut {}: estimated contribution {:?}",
            term.node.index(),
            term.cut,
            term.weighted_gap
        );
    }
    let refinement = report.refinement.expect("requested a partition");
    close(refinement.score, 9.924_812_503_605_78);
    close(refinement.gain_from_coarse, 0.410_379_960_315_047);

    let equal = spectral_gap_diagnostics(&arena, repeated, limits, None)?;
    assert!(matches!(equal.equality, SpectralGapEquality::Equal));
    close(equal.spectral_cost, 9.0);
    close(equal.integrated_cut_cost, 9.0);
    close(equal.explained_gap, 0.0);
    println!("two identical AB blocks attain equality at 9");
    Ok(())
}
