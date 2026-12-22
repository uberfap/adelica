use tensor_geometry::bigint::{BigInt, BigIntBudget, BigIntError, BigIntLimits};
use tensor_geometry::hypergraph_approximation::{
    HypergraphApproximationError as Error, HypergraphApproximationLimits as Limits,
    HypergraphApproximationParameters as Parameters, HypergraphLogarithmWitness as Logarithm,
    bound_hypergraph_approximation_cut_rank,
};
use tensor_geometry::{Point, TensorError, TensorProduct};

fn edge(cardinality: u32) -> TensorProduct {
    let mut tensor = TensorProduct::new(vec![
        Point::new(0.0, 0.0).unwrap(),
        Point::new(1.0, 0.0).unwrap(),
    ]);
    tensor.add_index(&[0, 1], cardinality).unwrap();
    tensor
}

fn parameters(b: u64, q: u64, n: u64, d: u64) -> Parameters {
    Parameters {
        binary_places: b,
        divisible_error_order: q,
        residual_upper_numerator: n,
        residual_upper_denominator: d,
        logarithm_upper_witness: None,
    }
}

#[test]
fn explicit_logarithm_certificate_and_automatic_bound_give_six() {
    let tensor = edge(16);
    let mut input = parameters(1, 2, 1, 2);
    // Independent exact comparison (3/2)^5 = 243/32 < 8.
    input.logarithm_upper_witness = Some(Logarithm {
        numerator: 3,
        denominator: 5,
    });
    let checked =
        bound_hypergraph_approximation_cut_rank(&tensor, &[true, false], input, Limits::default())
            .unwrap();
    assert_eq!(checked.reference_cut_rank.try_to_u64(), Some(16));
    assert_eq!(checked.retained_block_rank_lower.try_to_u64(), Some(12));
    assert_eq!(checked.approximation_cut_rank_lower.try_to_u64(), Some(6));
    assert_eq!(
        (
            checked.logarithm_upper.numerator(),
            checked.logarithm_upper.denominator()
        ),
        (3, 5)
    );
    input.logarithm_upper_witness = None;
    let automatic =
        bound_hypergraph_approximation_cut_rank(&tensor, &[false, true], input, Limits::default())
            .unwrap();
    assert_eq!(automatic.approximation_cut_rank_lower.try_to_u64(), Some(6));
    assert_eq!(
        (
            automatic.logarithm_upper.numerator(),
            automatic.logarithm_upper.denominator()
        ),
        (5, 8)
    );
}

#[test]
fn invalid_hypotheses_or_mutated_logarithm_witness_never_return_a_bound() {
    let tensor = edge(16);
    let cut = [true, false];
    let limits = Limits::default();
    for input in [
        parameters(1, 1, 1, 0),
        parameters(1, 1, 1, 1),
        parameters(1, 1, 2, 1),
    ] {
        assert!(matches!(
            bound_hypergraph_approximation_cut_rank(&tensor, &cut, input, limits),
            Err(Error::InvalidResidualUpper)
        ));
    }
    assert!(matches!(
        bound_hypergraph_approximation_cut_rank(&tensor, &cut, parameters(0, 0, 0, 1), limits),
        Err(Error::InvalidDivisibleErrorOrder)
    ));
    assert!(matches!(
        bound_hypergraph_approximation_cut_rank(&tensor, &[true], parameters(0, 1, 0, 1), limits),
        Err(Error::Cut(TensorError::PartitionLength {
            expected: 2,
            actual: 1
        }))
    ));
    assert!(matches!(
        bound_hypergraph_approximation_cut_rank(
            &TensorProduct::new(Vec::new()),
            &[],
            parameters(0, 1, 0, 1),
            limits,
        ),
        Err(Error::EmptyTensor)
    ));
    let mut input = parameters(1, 2, 1, 2);
    for witness in [
        Logarithm {
            numerator: 1,
            denominator: 0,
        },
        Logarithm {
            numerator: 2,
            denominator: 1,
        },
    ] {
        input.logarithm_upper_witness = Some(witness);
        assert!(matches!(
            bound_hypergraph_approximation_cut_rank(&tensor, &cut, input, limits),
            Err(Error::InvalidLogarithmWitness)
        ));
    }
    input.logarithm_upper_witness = Some(Logarithm {
        numerator: 2,
        denominator: 5,
    });
    assert!(matches!(
        bound_hypergraph_approximation_cut_rank(&tensor, &cut, input, limits),
        Err(Error::FalseLogarithmWitness)
    ));
    input.logarithm_upper_witness = Some(Logarithm {
        numerator: 3,
        denominator: 5,
    });
    assert!(matches!(
        bound_hypergraph_approximation_cut_rank(
            &tensor,
            &cut,
            input,
            Limits {
                max_logarithm_exponent: 4,
                ..limits
            },
        ),
        Err(Error::LogarithmExponentLimit)
    ));
}

#[test]
fn parity_and_extreme_residuals_do_not_construct_large_powers_of_two() {
    let tensor = edge(16);
    let cut = [true, false];
    let limits = Limits::default();
    for (input, expected) in [
        (parameters(u64::MAX, u64::MAX, 0, 1), 16),
        (parameters(0, 1, 1, 2), 12),
        (parameters(1, 1, 1, u64::MAX), 16),
        (parameters(u64::MAX, 1, u64::MAX - 1, u64::MAX), 1),
    ] {
        let out = bound_hypergraph_approximation_cut_rank(&tensor, &cut, input, limits).unwrap();
        assert_eq!(
            out.approximation_cut_rank_lower.try_to_u64(),
            Some(expected)
        );
        assert!(out.logarithm_upper.numerator() < out.logarithm_upper.denominator());
    }
    for cut in [[true, true], [false, false]] {
        let out =
            bound_hypergraph_approximation_cut_rank(&tensor, &cut, parameters(9, 1, 1, 2), limits)
                .unwrap();
        assert_eq!(out.reference_cut_rank.try_to_u64(), Some(1));
        assert_eq!(out.approximation_cut_rank_lower.try_to_u64(), Some(1));
    }
}

#[test]
fn huge_implicit_rank_and_budget_exhaustion_remain_exact() {
    let mut tensor = edge(2);
    for _ in 1..200 {
        tensor.add_index(&[1, 0], 2).unwrap();
    }
    // Side-only labels increase the number of identity blocks, not their order.
    tensor.add_index(&[0], u32::MAX).unwrap();
    tensor.add_index(&[1], u32::MAX).unwrap();
    let cut = [true, false];
    let limits = Limits::default();
    let out =
        bound_hypergraph_approximation_cut_rank(&tensor, &cut, parameters(0, 1, 1, 2), limits)
            .unwrap();
    let budget = &mut BigIntBudget::new(BigIntLimits::default());
    let rank = BigInt::parse_decimal(
        "1606938044258990275541962092341162602522202993782792835301376",
        budget,
    )
    .unwrap();
    let lower = BigInt::parse_decimal(
        "1205203533194242706656471569255871951891652245337094626476032",
        budget,
    )
    .unwrap();
    assert_eq!(out.reference_cut_rank, rank);
    assert_eq!(out.retained_block_rank_lower, lower);
    assert_eq!(out.approximation_cut_rank_lower, lower);
    assert!(out.reference_cut_rank.try_to_i128().is_none());

    let input = parameters(1, 1, 0, 1);
    let arithmetic = limits.arithmetic;
    assert!(matches!(
        bound_hypergraph_approximation_cut_rank(
            &tensor,
            &cut,
            input,
            Limits {
                arithmetic: BigIntLimits {
                    max_limbs: 1,
                    ..arithmetic
                },
                ..limits
            },
        ),
        Err(Error::Exact(BigIntError::LimbLimit))
    ));
    assert!(matches!(
        bound_hypergraph_approximation_cut_rank(
            &tensor,
            &cut,
            input,
            Limits {
                arithmetic: BigIntLimits {
                    max_work: 0,
                    ..arithmetic
                },
                ..limits
            },
        ),
        Err(Error::Exact(BigIntError::WorkLimit))
    ));
    assert!(matches!(
        bound_hypergraph_approximation_cut_rank(
            &tensor,
            &cut,
            input,
            Limits {
                arithmetic: BigIntLimits {
                    max_bytes: 0,
                    ..arithmetic
                },
                ..limits
            },
        ),
        Err(Error::Exact(BigIntError::ByteLimit))
    ));
}

#[test]
fn finite_integer_oracle_checks_rounding_and_enclosures() {
    let limits = Limits::default();
    for r in [1_u32, 2, 3, 5, 16, 29] {
        let tensor = edge(r);
        for d in 1_u64..=7 {
            for n in 0..d {
                for b in 0..=4 {
                    for q in 1..=3 {
                        let found = bound_hypergraph_approximation_cut_rank(
                            &tensor,
                            &[true, false],
                            parameters(b, q, n, d),
                            limits,
                        )
                        .unwrap();
                        let (n, d) = (u128::from(n), u128::from(d));
                        let r = u128::from(r);
                        let (p, t) = (
                            found.logarithm_upper.numerator(),
                            found.logarithm_upper.denominator(),
                        );
                        assert!((n + d).pow(t as u32) <= d.pow(t as u32) * 2_u128.pow(p as u32));
                        let s = (r - r * n * n / (d * d)) as u64;
                        let fraction = (u128::from(s) * (u128::from(q) * t - p))
                            .div_ceil(u128::from(q + b) * t);
                        let scaled = n * 2_u128.pow(b as u32);
                        let parity = r.saturating_sub(r * scaled * scaled / (d * d));
                        assert_eq!(found.retained_block_rank_lower.try_to_u64(), Some(s));
                        assert_eq!(
                            found.approximation_cut_rank_lower.try_to_u64(),
                            Some(fraction.max(parity) as u64),
                        );
                    }
                }
            }
        }
    }
}

fn digits(mut code: i64, modulus: i64, zero: i64) -> [i64; 4] {
    std::array::from_fn(|_| {
        let digit = code % modulus + zero;
        code /= modulus;
        digit
    })
}

fn rank_two_by_two(x: [i64; 4]) -> u64 {
    if x[0] * x[3] != x[1] * x[2] {
        2
    } else {
        u64::from(x.into_iter().any(|v| v != 0))
    }
}

#[test]
fn concrete_dyadic_decompositions_respect_the_conditional_bound() {
    let tensor = edge(2);
    let cut = [true, false];
    for b in [0_u64, 1] {
        let result = bound_hypergraph_approximation_cut_rank(
            &tensor,
            &cut,
            parameters(b, 1, 1, 2),
            Limits::default(),
        )
        .unwrap();
        let lower = result.approximation_cut_rank_lower.try_to_u64().unwrap();
        let denominator = 1_i64 << b;
        let y = [denominator, 0, 0, denominator];
        let mut feasible = 0;
        for code_z in 0..5_i64.pow(4) {
            let z = digits(code_z, 5, -2);
            for code_g in 0..3_i64.pow(4) {
                let divisible = digits(code_g, 3, -1);
                let error_norm_squared: i64 = (0..4)
                    .map(|i| {
                        let residual = y[i] - z[i] - 2 * denominator * divisible[i];
                        residual * residual
                    })
                    .sum();
                // ||L||^2 <= (1/4)||I_2||^2 after multiplying by 4 * denominator^2.
                if 4 * error_norm_squared <= 2 * denominator * denominator {
                    feasible += 1;
                    assert!(rank_two_by_two(z) >= lower);
                }
            }
        }
        assert!(feasible > 0);
    }
    // A concrete sharp rank-one approximation: Z=[[1,1/2],[2,1]],
    // G has -2 only at (1,0), and L has -1/2 only at (0,1).
    let scaled_z = [2, 1, 4, 2];
    let scaled_g = [0, 0, -4, 0];
    let scaled_l = [0, -1, 0, 0];
    let identity = [2, 0, 0, 2];
    for i in 0..4 {
        assert_eq!(identity[i], scaled_z[i] + scaled_g[i] + scaled_l[i]);
        assert_eq!(scaled_g[i] % 4, 0);
    }
    assert!(4 * scaled_l.iter().map(|x| x * x).sum::<i64>() <= 8);
    let lower = bound_hypergraph_approximation_cut_rank(
        &tensor,
        &cut,
        parameters(1, 1, 1, 2),
        Limits::default(),
    )
    .unwrap();
    assert_eq!(
        lower.approximation_cut_rank_lower.try_to_u64(),
        Some(rank_two_by_two(scaled_z))
    );
}
