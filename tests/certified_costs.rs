use std::num::{NonZeroU32, NonZeroU128};
use tensor_geometry::Point;
use tensor_geometry::certified_costs::{
    CertificationLimits, Enclosure, EnclosureError, distance, evaluate, evaluate_with_limits,
    half_perimeter, half_perimeter_with_limits, log2_integer, shared_index,
    shared_index_with_limits,
};
use tensor_geometry::expression::{Arena, BlockTerm, Op};

fn p(x: f64, y: f64) -> Point {
    Point::new(x, y).unwrap()
}

fn count(value: u128) -> NonZeroU128 {
    NonZeroU128::new(value).unwrap()
}

fn exact(x: f64) -> Enclosure {
    Enclosure::exact(x).unwrap()
}

#[test]
fn tight_distances_at_normal_subnormal_and_overflow_boundaries() {
    let zero = p(0., 0.);
    let tiny = f64::from_bits(1);
    let edges = [
        (p(3., 4.), (5., 5.)),
        (
            p(1., 1.),
            (
                f64::from_bits(0x3ff6_a09e_667f_3bcc),
                f64::from_bits(0x3ff6_a09e_667f_3bcd),
            ),
        ),
        (p(tiny, tiny), (tiny, f64::from_bits(2))),
        (p(f64::MAX, 0.), (f64::MAX, f64::MAX)),
        (p(-0., 0.), (0., 0.)),
    ];
    for (point, (lower, upper)) in edges {
        let result = distance(zero, point).unwrap();
        assert_eq!((result.lower(), result.upper()), (lower, upper));
        assert_eq!(distance(point, zero), Ok(result));
    }
    assert_eq!(
        distance(zero, p(f64::MAX, tiny)),
        Err(EnclosureError::Unrepresentable)
    );
    assert_eq!(
        distance(p(-f64::MAX, 0.), p(f64::MAX, 0.)),
        Err(EnclosureError::Unrepresentable)
    );
    assert_eq!(
        distance(p(f64::MAX, tiny), p(f64::MAX, 0.)),
        Ok(exact(tiny))
    );
}

#[test]
fn exact_accumulation_handles_tiny_hulls_and_overflowing_full_perimeters() {
    let tiny = f64::from_bits(1);
    let a = p(-0., 0.);
    assert_eq!(half_perimeter(&[]), Err(EnclosureError::EmptyPlacement));
    assert_eq!(half_perimeter(&[a, p(0., -0.)]), Ok(exact(0.)));
    assert_eq!(
        half_perimeter(&[a, p(3., 0.), p(0., 4.), p(1., 1.)]),
        Ok(exact(6.))
    );
    let area = [a, p(tiny, 0.), p(tiny, tiny), p(0., tiny)];
    assert_eq!(half_perimeter(&area), Ok(exact(f64::from_bits(2))));
    let wide = f64::MAX * 0.60;
    let high = f64::MAX * 0.20;
    let rect = [a, p(wide, 0.), p(wide, high), p(0., high)];
    assert_eq!(half_perimeter(&rect), exact(wide).checked_add(exact(high)));
    assert!(((wide + high) * 2.).is_infinite());
    assert_eq!(
        shared_index(&[a, p(f64::MAX, tiny)], count(1)),
        Ok(exact(0.))
    );
    assert_eq!(shared_index(&[a, p(3., 4.)], count(16)), Ok(exact(20.)));
}

#[test]
fn separates_input_failures_proven_overflow_and_upper_only_failure() {
    assert_eq!(
        Enclosure::exact(f64::NAN),
        Err(EnclosureError::InvalidEndpoint)
    );
    assert_eq!(Enclosure::exact(-1.), Err(EnclosureError::InvalidEndpoint));
    assert_eq!(Enclosure::exact(-0.), Ok(exact(0.)));
    let top = exact(f64::MAX);
    let subnormal = exact(f64::from_bits(1));
    let fractional = subnormal.checked_mul(exact(0.5)).unwrap();
    assert_eq!(fractional.lower(), 0.);
    assert_eq!(fractional.upper(), subnormal.upper());
    assert_eq!(
        top.checked_add(subnormal),
        Err(EnclosureError::Unrepresentable)
    );
    assert_eq!(
        top.checked_add(fractional),
        Err(EnclosureError::UnresolvedUpperBound)
    );
    assert_eq!(top.checked_mul(exact(0.)), Ok(exact(0.)));
    assert_eq!(
        top.checked_mul(exact(2.)),
        Err(EnclosureError::Unrepresentable)
    );
}

#[test]
fn integer_logs_are_exact_on_powers_and_bound_full_width_counts() {
    for exponent in 0..128 {
        assert_eq!(
            log2_integer(count(1_u128 << exponent)),
            exact(f64::from(exponent))
        );
    }
    let near = log2_integer(count(u128::MAX));
    assert!(near.lower() < 128. && near.upper() >= 128.);
    let log_three = log2_integer(count(3));
    // Decimal prefix and successor rounded independently to binary64.
    assert!(
        log_three.lower() <= 1.584_962_500_721_156 && log_three.upper() >= 1.584_962_500_721_156_3
    );
}

fn mixed(scale: f64, extra: f64) -> Result<Enclosure, EnclosureError> {
    let mut arena = Arena::new(vec![p(0., 0.), p(scale, 0.), p(extra, 0.)]).unwrap();
    let at = arena
        .placement(&[arena.site(0).unwrap(), arena.site(1).unwrap()])
        .unwrap();
    let full = arena
        .placement(&[
            arena.site(0).unwrap(),
            arena.site(1).unwrap(),
            arena.site(2).unwrap(),
        ])
        .unwrap();
    let near = arena
        .placement(&[arena.site(0).unwrap(), arena.site(2).unwrap()])
        .unwrap();
    let diag = || Op::Diagonal {
        cardinality: NonZeroU32::new(2).unwrap(),
    };
    let bit = arena.push(at, diag()).unwrap();
    let zero = arena.push(full, Op::Unit).unwrap();
    let r = if extra < scale / 11. {
        arena.push(full, Op::Lift { child: bit }).unwrap()
    } else {
        let small = arena.push(near, diag()).unwrap();
        arena
            .push(
                full,
                Op::Product {
                    children: vec![bit, small],
                },
            )
            .unwrap()
    };
    let root = arena
        .push(
            full,
            Op::BlockSum {
                terms: vec![
                    BlockTerm {
                        child: zero,
                        copies: count(1),
                    },
                    BlockTerm {
                        child: r,
                        copies: count(1),
                    },
                ],
            },
        )
        .unwrap();
    Ok(evaluate(&arena.plan(&[root]).unwrap())?[0])
}

#[test]
fn mixed_sums_tighten_over_coarse_bounds_and_keep_ambiguous_overflow_unresolved() {
    let scale = f64::MAX * 0.60;
    let finite = mixed(scale, scale * 0.01).unwrap();
    // Formula is scale*log2(3). A max+scale*log2(2) bound overflows.
    assert!(finite.lower() > 0.95 * f64::MAX && finite.upper() < 0.96 * f64::MAX);
    // At h/a near 1.1 the old integral-exponent upper bound overflowed.
    // The fractional grid now certifies a finite answer in the known range.
    let tighter = mixed(scale, scale * 0.10).unwrap();
    assert!(tighter.lower() > 0.991 * f64::MAX && tighter.upper() < 0.992 * f64::MAX);
    // Here the true cost is slightly below MAX and the conservative upper
    // remains slightly above it. This is not a proof of overflow.
    let near_limit = 0.605_182_5 * f64::MAX;
    assert_eq!(
        mixed(near_limit, near_limit * 0.10),
        Err(EnclosureError::UnresolvedUpperBound)
    );
    let scale = f64::MAX * 0.75;
    assert_eq!(
        mixed(scale, scale * 0.01),
        Err(EnclosureError::Unrepresentable)
    );
}

#[test]
fn plan_order_reuse_and_count_totals_exceeding_u128() {
    let mut arena = Arena::new(vec![p(0., 0.), p(3., 4.)]).unwrap();
    let place = arena
        .placement(&[arena.site(0).unwrap(), arena.site(1).unwrap()])
        .unwrap();
    let bit = arena
        .push(
            place,
            Op::Diagonal {
                cardinality: NonZeroU32::new(2).unwrap(),
            },
        )
        .unwrap();
    let two = arena
        .push(
            place,
            Op::Power {
                child: bit,
                copies: count(2),
            },
        )
        .unwrap();
    let repeat = arena
        .push(
            place,
            Op::BlockSum {
                terms: vec![
                    BlockTerm {
                        child: bit,
                        copies: count(u128::MAX)
                    };
                    2
                ],
            },
        )
        .unwrap();
    let roots = [two, repeat, bit, two];
    let estimates = evaluate(&arena.plan(&roots).unwrap()).unwrap();
    assert_eq!(estimates[0], exact(10.));
    assert!(estimates[1].lower() < 650. && estimates[1].upper() >= 650.);
    assert_eq!(estimates[2], exact(5.));
    assert_eq!(estimates[3], estimates[0]);
    assert!(evaluate(&arena.plan(&[]).unwrap()).unwrap().is_empty());
}

#[test]
fn distant_but_heavily_counted_term_still_has_a_small_upper_enclosure() {
    let mut arena = Arena::new(vec![p(0., 0.), p(1., 0.)]).unwrap();
    let at = arena
        .placement(&[arena.site(0).unwrap(), arena.site(1).unwrap()])
        .unwrap();
    let bit = arena
        .push(
            at,
            Op::Diagonal {
                cardinality: NonZeroU32::new(2).unwrap(),
            },
        )
        .unwrap();
    let high = arena
        .push(
            at,
            Op::Power {
                child: bit,
                copies: count(256),
            },
        )
        .unwrap();
    let zero = arena.push(at, Op::Unit).unwrap();
    let root = arena
        .push(
            at,
            Op::BlockSum {
                terms: vec![
                    BlockTerm {
                        child: zero,
                        copies: count(u128::MAX),
                    },
                    BlockTerm {
                        child: high,
                        copies: count(1),
                    },
                ],
            },
        )
        .unwrap();
    let result = evaluate(&arena.plan(&[root]).unwrap()).unwrap()[0];
    assert!(result.lower() >= 256.);
    assert!(result.upper() < 256. + 1e-10);
}

#[test]
fn outward_arithmetic_distinguishes_denominator_and_overflow_states() {
    let plus = Enclosure::from_bounds(1., 3.).unwrap();
    let minus = Enclosure::from_bounds(0.5, 2.).unwrap();
    assert_eq!(
        plus.nonnegative_difference(minus),
        Enclosure::from_bounds(0., 2.5).unwrap()
    );
    assert_eq!(exact(6.).checked_div(exact(3.)), Ok(exact(2.)));
    assert_eq!(
        exact(1.).checked_div(exact(3.)),
        Enclosure::from_bounds(
            f64::from_bits(0x3fd5_5555_5555_5555),
            f64::from_bits(0x3fd5_5555_5555_5556),
        )
    );
    assert_eq!(
        exact(1.).checked_div(exact(0.)),
        Err(EnclosureError::DivisionByZero)
    );
    assert_eq!(
        exact(1.).checked_div(Enclosure::from_bounds(0., 3.).unwrap()),
        Err(EnclosureError::UnresolvedDenominator)
    );
    let tiny = exact(f64::from_bits(1));
    assert_eq!(
        exact(1.).checked_div(tiny),
        Err(EnclosureError::Unrepresentable)
    );
    assert_eq!(
        Enclosure::from_bounds(0., 1.).unwrap().checked_div(tiny),
        Err(EnclosureError::UnresolvedUpperBound)
    );
    assert_eq!(
        Enclosure::from_bounds(3., 1.),
        Err(EnclosureError::InvalidEndpoint)
    );
    assert_eq!(exact(0.5).checked_log2(), Err(EnclosureError::LogDomain));
    assert_eq!(
        Enclosure::from_bounds(1., 8.).unwrap().checked_log2(),
        Enclosure::from_bounds(0., 3.)
    );
}

#[test]
fn certification_budget_charges_reused_geometry_once_and_root_requests_individually() {
    let sites = [p(0., 0.), p(3., 4.)];
    assert_eq!(
        half_perimeter_with_limits(&sites, CertificationLimits::new(1)),
        Err(EnclosureError::WorkLimitExceeded { limit: 1 })
    );
    assert_eq!(
        half_perimeter_with_limits(&sites, CertificationLimits::new(2)),
        Ok(exact(5.))
    );
    assert_eq!(
        shared_index_with_limits(&sites, count(1), CertificationLimits::new(0)),
        Ok(exact(0.))
    );

    let mut arena = Arena::new(sites.to_vec()).unwrap();
    let at = arena
        .placement(&[arena.site(0).unwrap(), arena.site(1).unwrap()])
        .unwrap();
    let bit = arena
        .push(
            at,
            Op::Diagonal {
                cardinality: NonZeroU32::new(2).unwrap(),
            },
        )
        .unwrap();
    let two = arena
        .push(
            at,
            Op::Diagonal {
                cardinality: NonZeroU32::new(4).unwrap(),
            },
        )
        .unwrap();
    let both = arena
        .push(
            at,
            Op::Product {
                children: vec![bit, two],
            },
        )
        .unwrap();
    let plan = arena.plan(&[both, both]).unwrap();
    // Two roots, three reachable nodes, two edges, two sites, one scale.
    assert_eq!(
        evaluate_with_limits(&plan, CertificationLimits::new(8)),
        Err(EnclosureError::WorkLimitExceeded { limit: 8 })
    );
    assert_eq!(
        evaluate_with_limits(&plan, CertificationLimits::new(9)),
        Ok(vec![exact(15.); 2])
    );
}

#[test]
fn mixed_fractional_weight_has_a_tight_proved_interval() {
    let mut arena = Arena::new(vec![p(0., 0.), p(0.25, 0.), p(1., 0.)]).unwrap();
    let all = arena
        .placement(&[
            arena.site(0).unwrap(),
            arena.site(1).unwrap(),
            arena.site(2).unwrap(),
        ])
        .unwrap();
    let partial = arena
        .placement(&[arena.site(0).unwrap(), arena.site(1).unwrap()])
        .unwrap();
    let bit = arena
        .push(
            partial,
            Op::Diagonal {
                cardinality: NonZeroU32::new(2).unwrap(),
            },
        )
        .unwrap();
    let lift = arena.push(all, Op::Lift { child: bit }).unwrap();
    let unit = arena.push(all, Op::Unit).unwrap();
    let sum = arena
        .push(
            all,
            Op::BlockSum {
                terms: vec![
                    BlockTerm {
                        child: lift,
                        copies: count(3),
                    },
                    BlockTerm {
                        child: unit,
                        copies: count(7),
                    },
                ],
            },
        )
        .unwrap();
    let estimate = evaluate(&arena.plan(&[sum]).unwrap()).unwrap()[0];
    assert!(estimate.lower() > 3.401 && estimate.upper() < 3.403);
    assert!(estimate.upper() - estimate.lower() < 1e-12);
}
