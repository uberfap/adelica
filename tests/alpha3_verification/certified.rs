use std::num::{NonZeroU32, NonZeroU128};
use tensor_geometry::{
    Point,
    certified_costs::{
        CertificationLimits, Enclosure, EnclosureError, distance, evaluate_with_limits,
        log2_integer,
    },
    expression::{
        Arena, BlockTerm, CertifiedGapError, CertifiedGapLimits, NodeId, Op, SpectralGapEquality,
        certified_small_cut_mass, certified_two_term_gap,
    },
    planar_cuts::PlanarCutSeparation,
};

fn enclose(contains: Enclosure, key: &str) {
    let line = include_str!("certified.tsv")
        .lines()
        .find(|line| line.split('\t').next() == Some(key))
        .unwrap();
    let bracket: Vec<_> = line
        .split('\t')
        .skip(1)
        .map(|x| f64::from_bits(u64::from_str_radix(x, 16).unwrap()))
        .collect();
    assert!(
        contains.lower() <= bracket[0] && bracket[1] <= contains.upper(),
        "{key}: {contains:?} did not cover independent adjacent bracket {bracket:?}"
    );
}

fn p(x: f64, y: f64) -> Point {
    Point::new(x, y).unwrap()
}
fn d(n: u32) -> Op {
    Op::Diagonal {
        cardinality: NonZeroU32::new(n).unwrap(),
    }
}
fn copies(x: u128) -> NonZeroU128 {
    NonZeroU128::new(x).unwrap()
}

fn triangle(tag: &str) -> (Arena, NodeId) {
    let mut a = Arena::new(vec![p(0., 0.), p(3., 0.), p(0., 4.)]).unwrap();
    let [aa, bb, cc] = std::array::from_fn(|i| a.site(i).unwrap());
    let place = a.placement(&[cc, aa, bb]).unwrap();
    let ab = a.placement(&[aa, bb]).unwrap();
    let ac = a.placement(&[aa, cc]).unwrap();
    let x = a.push(ab, d(2)).unwrap();
    let y = if tag == "equal" {
        x
    } else {
        a.push(ac, d(2)).unwrap()
    };
    let mut x = a.push(place, Op::Lift { child: x }).unwrap();
    let mut y = a.push(place, Op::Lift { child: y }).unwrap();
    if tag == "power" {
        x = a
            .push(
                place,
                Op::Power {
                    child: x,
                    copies: copies(5),
                },
            )
            .unwrap();
        y = a
            .push(
                place,
                Op::Power {
                    child: y,
                    copies: copies(7),
                },
            )
            .unwrap();
    }
    let counts = match tag {
        "power" => [2, 3],
        "weighted" => [3, 7],
        "huge" => [1, 1 << 127],
        _ => [1, 1],
    };
    let root = a
        .push(
            place,
            Op::BlockSum {
                terms: vec![
                    BlockTerm {
                        child: x,
                        copies: copies(counts[0]),
                    },
                    BlockTerm {
                        child: y,
                        copies: copies(counts[1]),
                    },
                ],
            },
        )
        .unwrap();
    (a, root)
}

#[test]
fn independent_dyadic_brackets_enclose_true_costs_and_gaps() {
    for tag in ["unit", "weighted", "huge", "power", "equal"] {
        let (a, root) = triangle(tag);
        let got = certified_two_term_gap(&a, root, CertifiedGapLimits::default()).unwrap();
        enclose(got.integrated_cut_cost.unwrap(), &format!("{tag}.i"));
        enclose(got.spectral_cost.unwrap(), &format!("{tag}.h"));
        enclose(got.gap.unwrap(), &format!("{tag}.g"));
        assert_eq!(
            matches!(got.equality, SpectralGapEquality::Equal),
            tag == "equal"
        );
        if tag == "equal" {
            let g = got.gap.unwrap();
            assert_eq!((g.lower(), g.upper()), (0., 0.));
        }
        let masses: Vec<_> = got
            .cuts
            .iter()
            .map(|row| {
                let e = row.mass.unwrap();
                (e.lower(), e.upper())
            })
            .collect();
        for ((lo, hi), expected) in masses.into_iter().zip([3., 2., 1.]) {
            assert!(lo <= expected && expected <= hi);
        }
        let expected = match tag {
            "huge" => [0; 3], // checked with non-fitting limbs below
            "power" => [2 + 3 * 128, 2 * 32 + 3, 2 * 32 + 3 * 128],
            "weighted" => [3 + 2 * 7, 2 * 3 + 7, 2 * 3 + 2 * 7],
            "equal" => [2, 4, 4],
            _ => [3, 3, 4],
        };
        if tag != "huge" {
            assert_eq!(
                got.cuts
                    .iter()
                    .map(|c| c.root_rank.checked_value().unwrap())
                    .collect::<Vec<_>>(),
                expected
            );
        } else {
            assert_eq!(got.cuts[0].root_rank.limbs_le(), &[1, 0, 0, 0, 1]);
            assert_eq!(got.cuts[2].root_rank.limbs_le(), &[2, 0, 0, 0, 1]);
        }
    }
}

#[test]
fn narrow_cut_and_arithmetic_failures_keep_exact_semantics() {
    let subnormal = f64::from_bits(1);
    enclose(
        distance(p(0., 0.), p(subnormal, subnormal)).unwrap(),
        "distance.sqrt2_subnormal",
    );
    let z = Enclosure::exact(0.).unwrap();
    let one = Enclosure::exact(1.).unwrap();
    let three = Enclosure::exact(3.).unwrap();
    enclose(one.checked_div(three).unwrap(), "quotient.third");
    enclose(log2_integer(NonZeroU128::MAX), "log.max128");
    assert_eq!(one.checked_div(z), Err(EnclosureError::DivisionByZero));
    assert_eq!(
        one.checked_div(Enclosure::from_bounds(0., 1.).unwrap()),
        Err(EnclosureError::UnresolvedDenominator)
    );
    assert_eq!(
        distance(p(f64::MAX, 0.), p(0., subnormal)),
        Err(EnclosureError::Unrepresentable)
    );

    let h = 2_f64.powi(-600);
    let narrow = [p(-1., 0.), p(1., 0.), p(0., h)];
    let actual = certified_small_cut_mass(&narrow, &[false, false, true]).unwrap();
    assert_eq!(actual.separation, PlanarCutSeparation::Strict);
    let mass = actual.mass.unwrap();
    assert_eq!(mass.lower(), 0.);
    enclose(mass, "narrow.mass");
    let flat = [p(-1., 0.), p(1., 0.), p(0., 0.)];
    let actual = certified_small_cut_mass(&flat, &[false, false, true]).unwrap();
    assert_eq!(actual.separation, PlanarCutSeparation::ZeroBoundary);
    assert_eq!(actual.mass, Ok(z));

    let (a, root) = triangle("weighted");
    let plan = a.plan(&[root]).unwrap();
    assert!(matches!(
        evaluate_with_limits(&plan, CertificationLimits { max_work: 0 }),
        Err(EnclosureError::WorkLimitExceeded { limit: 0 })
    ));
    let (a, root) = super::sum_of_wire_products(4, &super::ADVERSARY);
    assert!(matches!(
        certified_two_term_gap(&a, root, CertifiedGapLimits::default()),
        Err(CertifiedGapError::TooManySites)
    ));
}
