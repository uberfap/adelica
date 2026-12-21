//! Independent gates for the 0.3 planar expression work. The initial
//! reference also calibrates against the existing 0.2.0 consumer surface.

use tensor_geometry::{Point, TensorProduct, spectral_direct_sum_cost};
#[path = "expression_verification/oracle.rs"]
mod oracle;
use oracle::{Dense, angular_masses, canonical, close, integrated_rank};

const XY: [(f64, f64); 3] = [(0., 0.), (3., 0.), (0., 4.)];

fn triangle() -> [Point; 3] {
    XY.map(|(x, y)| Point::new(x, y).unwrap())
}

#[test]
fn explicit_triangle_has_strict_and_equal_block_controls() {
    let masses = angular_masses(&XY);
    let full: f64 = masses.values().sum();
    close(full, 6., "full spectral scale");

    let ab = Dense::diagonal(3, &[0, 1], 2);
    let ac = Dense::diagonal(3, &[0, 2], 2);
    let product = ab.product(&ac);
    assert_eq!(product.dimensions, [4, 2, 2]);
    assert_eq!(product.ambient(), 16);
    assert_eq!(product.support.len(), 4);
    let mixed = Dense::blocks(3, &[0, 1, 2], &[(&ab, 1), (&ac, 1)]);
    let same = Dense::blocks(3, &[0, 1, 2], &[(&ab, 2)]);
    let mut mixed_ranks = Vec::new();
    let mut same_ranks = Vec::new();
    for site in 0..3 {
        let only = canonical(1_usize << site, 3);
        close(masses[&only], (site + 1) as f64, "singleton cut mass");
        mixed_ranks.push(mixed.rank(only));
        same_ranks.push(same.rank(only));
    }
    assert_eq!(mixed_ranks, [4, 3, 3]);
    assert_eq!(same_ranks, [4, 4, 2]);
    assert_eq!(mixed.rank(0), 1);
    assert_eq!(mixed.rank(7), 1);
    assert_eq!(mixed.ambient(), 36);
    assert_eq!(mixed.support.len(), 4);
    let strict_spectral = 6. * (2_f64.powf(0.5) + 2_f64.powf(2. / 3.)).log2();
    let equal_spectral = 9.;
    let strict_integral = integrated_rank(&mixed, &masses);
    close(
        strict_integral,
        2. + 5. * 3_f64.log2(),
        "strict profile integral",
    );
    close(
        integrated_rank(&same, &masses),
        equal_spectral,
        "equal profile integral",
    );
    assert!(strict_integral - strict_spectral > 0.4);

    let mut ab = TensorProduct::new(triangle());
    ab.add_index(&[0, 1], 2).unwrap();
    let mut ac = TensorProduct::new(triangle());
    ac.add_index(&[0, 2], 2).unwrap();
    close(
        spectral_direct_sum_cost(&[ab.clone(), ac]).unwrap(),
        strict_spectral,
        "0.2 mixed direct sum",
    );
    close(
        spectral_direct_sum_cost(&[ab.clone(), ab]).unwrap(),
        equal_spectral,
        "0.2 equal direct sum",
    );
}

#[test]
fn padding_after_blocks_is_not_blocking_after_padding() {
    let unit = Dense::unit(3);
    let inside = Dense::blocks(3, &[0, 1], &[(&unit, 2)]);
    let outside = Dense::blocks(3, &[0, 1, 2], &[(&unit, 2)]);
    assert_eq!(inside.dimensions, [2, 2, 1]);
    assert_eq!(outside.dimensions, [2, 2, 2]);
    assert_eq!(inside.rank(1 << 2), 1);
    assert_eq!(outside.rank(1 << 2), 2);
    let masses = angular_masses(&XY);
    close(
        integrated_rank(&inside, &masses),
        3.,
        "block on AB then lift",
    );
    close(
        integrated_rank(&outside, &masses),
        6.,
        "lift then block on ABC",
    );
}

#[test]
fn reverse_kl_mixture_identity_from_materialized_cut_profiles() {
    let masses = angular_masses(&XY);
    let premise = [
        Dense::diagonal(3, &[0, 1], 2),
        Dense::diagonal(3, &[0, 2], 2),
    ];
    let counts = [2., 3.];
    let h = premise
        .each_ref()
        .map(|model| integrated_rank(model, &masses));
    let unlogged = [
        counts[0] * 2_f64.powf(h[0] / 6.),
        counts[1] * 2_f64.powf(h[1] / 6.),
    ];
    let z = unlogged[0] + unlogged[1];
    let global = unlogged.map(|x| x / z);
    let modeled = Dense::blocks(3, &[0, 1, 2], &[(&premise[0], 2), (&premise[1], 3)]);
    let gap = integrated_rank(&modeled, &masses) - 6. * z.log2();
    let procedural: f64 = masses
        .into_iter()
        .map(|(cut, w)| {
            let dense_sum = modeled.rank(cut) as f64;
            let local = [
                counts[0] * premise[0].rank(cut) as f64 / dense_sum,
                counts[1] * premise[1].rank(cut) as f64 / dense_sum,
            ];
            close(local[0] + local[1], 1., "local probabilities");
            w * (global[0] * (global[0] / local[0]).log2()
                + global[1] * (global[1] / local[1]).log2())
        })
        .sum();
    close(gap, procedural, "independent reverse-KL identity");
    assert!(gap > 0.);
}

#[path = "expression_verification/production.rs"]
mod production;
