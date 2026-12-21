//! Independent controls for alpha.2, with no new production APIs required
//! by this test entry point until candidate adapters are enabled.

use tensor_geometry::{
    Point,
    expression::{Arena, BlockTerm, InvariantLimits, Op, expression_cut_rank},
};
use std::num::{NonZeroU32, NonZeroU128};

#[path = "expression_verification/oracle.rs"]
mod oracle;
use oracle::{Dense, angular_masses, canonical, close, integrated_rank};

const SQUARE: [(f64, f64); 4] = [(0., 0.), (2., 0.), (2., 2.), (0., 2.)];

fn flags<const N: usize>(mask: usize) -> [bool; N] {
    std::array::from_fn(|i| (mask & (1 << i)) != 0)
}

#[test]
fn positive_measure_block_sum_ranks_need_not_be_log_submodular() {
    // All four cuts in the failed inequality have strictly positive angular
    // mass. The diagonal partition, which has zero mass, is not used.
    let mut arena = Arena::new(SQUARE.map(|(x, y)| Point::new(x, y).unwrap()).to_vec()).unwrap();
    let [a, b, c, d] = std::array::from_fn(|i| arena.site(i).unwrap());
    let ab = arena.placement(&[a, b]).unwrap();
    let cd = arena.placement(&[c, d]).unwrap();
    let square = arena.placement(&[a, b, c, d]).unwrap();
    let binary = Op::Diagonal {
        cardinality: NonZeroU32::new(2).unwrap(),
    };
    let x = arena.push(ab, binary.clone()).unwrap();
    let y = arena.push(cd, binary).unwrap();
    let x = arena.push(square, Op::Lift { child: x }).unwrap();
    let y = arena.push(square, Op::Lift { child: y }).unwrap();
    let root = arena
        .push(
            square,
            Op::BlockSum {
                terms: vec![
                    BlockTerm {
                        child: x,
                        copies: NonZeroU128::MIN,
                    },
                    BlockTerm {
                        child: y,
                        copies: NonZeroU128::MIN,
                    },
                ],
            },
        )
        .unwrap();

    let a_b = Dense::diagonal(4, &[0, 1], 2);
    let c_d = Dense::diagonal(4, &[2, 3], 2);
    let dense = Dense::blocks(4, &[0, 1, 2, 3], &[(&a_b, 1), (&c_d, 1)]);
    assert_eq!(dense.dimensions, [3, 3, 3, 3]);
    assert_eq!(dense.ambient(), 81);
    assert_eq!(dense.support.len(), 4);
    let masses = angular_masses(&SQUARE);
    close(masses.values().sum(), 4., "square angular mass");
    assert!(!masses.contains_key(&canonical(0b0101, 4)));
    for mask in 0..16 {
        let rank = expression_cut_rank(&arena, root, &flags::<4>(mask), InvariantLimits::default())
            .unwrap();
        assert_eq!(rank.checked_value(), Some(dense.rank(mask) as u128));
    }

    let [s, t] = [0b0011, 0b1001]; // AB and AD
    let witnesses = [s, t, s & t, s | t];
    let actual = witnesses.map(|mask| {
        assert!(masses[&canonical(mask, 4)] > 0.);
        dense.rank(mask)
    });
    let [rs, rt, intersection, union] = actual;
    assert_eq!(actual, [2, 4, 3, 3]);
    assert!(rs * rt < intersection * union);
    // Taking logarithms is unnecessary for the strict inequality.
    // The test says nothing about tensor families other than this witness.
}

#[test]
fn analytic_square_measure_and_dense_product_controls() {
    let a_b = Dense::diagonal(4, &[0, 1], 2);
    let c_d = Dense::diagonal(4, &[2, 3], 2);
    let product = Dense::unit(4).product(&a_b).product(&c_d);
    let masses = angular_masses(&SQUARE);
    let [singleton, opposite_edge] = [2. - 2_f64.sqrt(), 2. * 2_f64.sqrt() - 2.];
    for mask in 1_usize..8 {
        let canonical = mask << 1;
        let size = canonical.count_ones();
        let actual = masses.get(&canonical).copied().unwrap_or_default();
        let expected = if size == 1 || size == 3 {
            singleton
        } else if canonical == 0b1010 {
            0.
        } else {
            opposite_edge
        };
        close(actual, expected, "specific square cut mass");
        if actual > 0. {
            close(
                actual,
                decimal(&format!("mass.square.{canonical}")),
                "150-digit square mass",
            );
        }
    }
    close(
        integrated_rank(&product, &masses),
        4.,
        "independent product integral",
    );

    let transformed = SQUARE.map(|(x, y)| (11. - 8. * y, 7. + 8. * x));
    let rescaled = angular_masses(&transformed);
    assert_eq!(
        masses.keys().collect::<Vec<_>>(),
        rescaled.keys().collect::<Vec<_>>()
    );
    for (mask, &weight) in &masses {
        close(rescaled[mask], 8. * weight, "rigid motion and scale");
    }
}

#[path = "alpha2_verification/bounds.rs"]
mod bounds;

fn decimal(key: &str) -> f64 {
    include_str!("alpha2_verification/decimal.tsv")
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once('\t').unwrap();
            (name == key).then(|| value.parse().unwrap())
        })
        .unwrap()
}

#[path = "alpha2_verification/geometry.rs"]
mod geometry;
#[path = "alpha2_verification/minimum.rs"]
mod minimum;
#[path = "alpha2_verification/spectral.rs"]
mod spectral;
