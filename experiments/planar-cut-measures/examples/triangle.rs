use adelica::{Point, TensorProduct};
use adelica_planar_cut_measures::{
    ContrastSample, CutBudget, realizable_cuts, two_child_gap_estimates,
};

fn main() {
    let p = |x, y| Point::new(x, y).unwrap();
    let sites = [p(0.0, 0.0), p(3.0, 0.0), p(0.0, 4.0)];
    let mut a = TensorProduct::new(sites);
    let mut b = TensorProduct::new(sites);
    a.add_index(&[0, 1], 2).unwrap();
    b.add_index(&[0, 2], 2).unwrap();
    let cuts = realizable_cuts(
        &sites,
        CutBudget {
            max_candidates: 3,
            max_differences: 6,
        },
    )
    .unwrap();
    let profiles = |b: &TensorProduct| {
        cuts.iter()
            .map(|cut| {
                let ra = a.cut_rank(&cut.side).unwrap().checked_value().unwrap();
                let rb = b.cut_rank(&cut.side).unwrap().checked_value().unwrap();
                (ra, rb)
            })
            .collect::<Vec<_>>()
    };
    for (name, b) in [("distinct AB/AC wires", &b), ("identical AB wires", &a)] {
        let ranks = profiles(b);
        println!("{name}");
        let mut samples = Vec::new();
        for (cut, &(ra, rb)) in cuts.iter().zip(&ranks) {
            let mass = cut.measure.estimated_mass.unwrap();
            println!(
                "  side {:?}: mass estimate {:.10}, exact ranks {}, {} (sum {})",
                cut.side,
                mass,
                ra,
                rb,
                ra + rb
            );
            samples.push(ContrastSample {
                estimated_mass: mass,
                log2_odds: (ra as f64 / rb as f64).log2(),
            });
        }
        // All ranks in this small example fit, as do the exact cross-products.
        let proportional = ranks
            .iter()
            .all(|&(ra, rb)| ra * ranks[0].1 == rb * ranks[0].0);
        let estimates = two_child_gap_estimates(&samples, 3).unwrap();
        println!("  exact proportional profiles: {proportional}");
        println!(
            "  local gap bound estimates: {:?} .. {:?}",
            estimates.local_lower, estimates.local_upper
        );
    }
}
