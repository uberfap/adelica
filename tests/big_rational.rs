use std::cmp::Ordering;

use tensor_geometry::{
    big_rational::BigRational,
    bigint::{BigInt, BigIntBudget, BigIntError, BigIntLimits},
    explicit::{
        ContractionError, ContractionSide, Error, Limits, LinearValue, Resource,
        big_rational_tensor::{BigRationalDenseTensor, BigRationalTensorError},
        rational_tensor::RationalDenseTensor,
    },
};

fn generous() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits {
        max_limbs: 128,
        max_work: 150_000_000,
        max_bytes: 64 * 1024 * 1024,
    })
}

fn q(n: i128, d: i128, budget: &mut BigIntBudget) -> BigRational {
    BigRational::from_i128(n, d, budget).unwrap()
}

fn parse(text: &str, budget: &mut BigIntBudget) -> BigRational {
    let (n, d) = text.split_once('/').unwrap();
    BigRational::parse_decimal_parts(n, d, budget).unwrap()
}

fn parts(value: &BigRational, expected: &str) {
    // Check both actual canonical components against the Python fixture,
    // without normalizing the expected values through production arithmetic.
    let (n, d) = expected.split_once('/').unwrap();
    assert_eq!(
        value.to_decimal_parts(&mut generous()).unwrap(),
        (n.to_owned(), d.to_owned())
    );
}

#[test]
fn independent_fraction_oracle_for_scalar_and_tensor_operations() {
    let mut scalar_count = 0;
    let mut tensor_count = 0;
    for (line_number, line) in include_str!("fixtures/big_rational_oracle.txt")
        .lines()
        .enumerate()
    {
        if line.starts_with('#') {
            continue;
        }
        let words = line.split_whitespace().collect::<Vec<_>>();
        let mut budget = generous();
        match words[0] {
            "s" => {
                let a = parse(words[1], &mut budget);
                let b = parse(words[2], &mut budget);
                assert_eq!(words.len(), 11, "fixture {}", line_number + 1);
                parts(&a, words[3]);
                parts(&b, words[4]);
                parts(&a.checked_add(&b, &mut budget).unwrap(), words[5]);
                parts(&a.checked_sub(&b, &mut budget).unwrap(), words[6]);
                parts(&a.checked_mul(&b, &mut budget).unwrap(), words[7]);
                if words[8] == "-" {
                    assert_eq!(
                        a.checked_div(&b, &mut budget),
                        Err(BigIntError::DivisionByZero)
                    );
                } else {
                    parts(&a.checked_div(&b, &mut budget).unwrap(), words[8]);
                }
                let cmp = match words[9] {
                    "-1" => Ordering::Less,
                    "0" => Ordering::Equal,
                    "1" => Ordering::Greater,
                    _ => panic!("invalid comparison fixture"),
                };
                assert_eq!(
                    a.checked_cmp(&b, &mut budget).unwrap(),
                    cmp,
                    "fixture {}",
                    line_number + 1
                );
                if words[10] == "-" {
                    assert_eq!(
                        a.checked_reciprocal(&mut budget),
                        Err(BigIntError::DivisionByZero)
                    );
                } else {
                    parts(&a.checked_reciprocal(&mut budget).unwrap(), words[10]);
                }
                // Failed operations cannot change either borrowed operand.
                parts(&a, words[3]);
                parts(&b, words[4]);
                scalar_count += 1;
            }
            "t" => {
                let l = Limits::default();
                let a = words[1..7]
                    .iter()
                    .map(|x| parse(x, &mut budget))
                    .collect::<Vec<_>>();
                let b = words[7..13]
                    .iter()
                    .map(|x| parse(x, &mut budget))
                    .collect::<Vec<_>>();
                let a = BigRationalDenseTensor::new(&[2, 3], &a, l, &mut budget).unwrap();
                let b = BigRationalDenseTensor::new(&[3, 2], &b, l, &mut budget).unwrap();
                let out = a.contract(&b, &[(1, 0)], l, &mut budget).unwrap();
                assert_eq!(out.shape().extents(), &[2, 2]);
                assert_eq!(words.len(), 17);
                for (value, expected) in out.entries().iter().zip(&words[13..]) {
                    parts(value, expected);
                }
                tensor_count += 1;
            }
            _ => panic!("unknown fixture"),
        }
    }
    assert_eq!(scalar_count, 299);
    assert_eq!(tensor_count, 40);
}

#[test]
fn canonical_construction_signs_and_zero_divisors() {
    let b = &mut generous();
    let value = q(-18, -24, b);
    parts(&value, "3/4");
    assert!(!value.is_negative());
    assert_eq!(value, parse("75/100", b));
    parts(&q(0, i128::MIN, b), "0/1");
    assert_eq!(q(0, -5, b), BigRational::zero(b).unwrap());
    assert!(BigRational::zero(b).unwrap().is_zero());
    assert!(!BigRational::zero(b).unwrap().into_negated().is_negative());
    parts(
        &q(1, i128::MIN, b),
        "-1/170141183460469231731687303715884105728",
    );
    parts(
        &q(i128::MIN, -1, b),
        "170141183460469231731687303715884105728/1",
    );
    let int = BigInt::parse_decimal("340282366920938463463374607431768211456", b).unwrap();
    let lifted = BigRational::from_integer(&int, b).unwrap();
    parts(&lifted, "340282366920938463463374607431768211456/1");
    assert_eq!(lifted.checked_clone(b).unwrap(), lifted);
    parts(
        &lifted.into_negated(),
        "-340282366920938463463374607431768211456/1",
    );
    assert_eq!(
        BigRational::from_i128(0, 0, b),
        Err(BigIntError::DivisionByZero)
    );
    assert_eq!(
        BigRational::parse_decimal_parts("1", "0", b),
        Err(BigIntError::DivisionByZero)
    );
    for invalid in ["+1", "00", "-0", " 1", "1 ", "", "3_5"] {
        assert_eq!(
            BigRational::parse_decimal_parts(invalid, "1", b),
            Err(BigIntError::InvalidDecimal)
        );
        assert_eq!(
            BigRational::parse_decimal_parts("1", invalid, b),
            Err(BigIntError::InvalidDecimal)
        );
    }
}

#[test]
fn pre_cancellation_and_comparison_fit_limb_bounds_without_cross_products() {
    let input = &mut generous();
    let n = "170141183460469231731687303715884105729";
    let x = parse(&format!("{n}/3"), input);
    let inverse = x.checked_reciprocal(input).unwrap();
    let limits = BigIntLimits {
        max_limbs: 4,
        ..BigIntLimits::default()
    };
    let tight = &mut BigIntBudget::new(limits);
    // Multiplying uncancelled numerator and denominator would each need
    // five limbs; both admitted arguments occupy at most four.
    parts(&x.checked_mul(&inverse, tight).unwrap(), "1/1");
    parts(&x.checked_div(&x, tight).unwrap(), "1/1");
    parts(&x.checked_sub(&x, tight).unwrap(), "0/1");
    let a = parse(&format!("1/{n}"), input);
    let b = parse(
        "170141183460469231731687303715884105728/170141183460469231731687303715884105729",
        input,
    );
    parts(&a.checked_add(&b, tight).unwrap(), "1/1");
    let c = parse(
        "170141183460469231731687303715884105727/170141183460469231731687303715884105729",
        input,
    );
    let d = parse(
        "170141183460469231731687303715884105728/170141183460469231731687303715884105730",
        input,
    );
    // 256-bit cross products would fail a 128-bit limb limit. Continued
    // fraction comparison never constructs those products.
    assert_eq!(c.checked_cmp(&d, tight).unwrap(), Ordering::Less);
    assert_eq!(d.checked_cmp(&c, tight).unwrap(), Ordering::Greater);
    assert_eq!(c.checked_cmp(&c, tight).unwrap(), Ordering::Equal);
    assert_eq!(x.checked_mul(&x, tight), Err(BigIntError::LimbLimit));
    // Large input admission applies even when either result would be zero.
    let huge = parse("340282366920938463463374607431768211456/1", input);
    let z = BigRational::zero(input).unwrap();
    assert_eq!(z.checked_mul(&huge, tight), Err(BigIntError::LimbLimit));
    assert_eq!(huge.checked_clone(tight), Err(BigIntError::LimbLimit));
    assert_eq!(huge.checked_cmp(&z, tight), Err(BigIntError::LimbLimit));
    assert_eq!(
        BigRational::zero(&mut BigIntBudget::new(BigIntLimits {
            max_limbs: 0,
            ..limits
        })),
        Err(BigIntError::LimbLimit)
    );
}

#[test]
fn exact_shared_budget_caps_and_nonrefundable_charges() {
    let input = &mut generous();
    let a = parse("9718237487629173826387263827/96172839187398127387", input);
    let b = parse("-149836298361927309121/7272361278361728319", input);
    let mut baseline = generous();
    let expected = a.checked_div(&b, &mut baseline).unwrap();
    let caps = BigIntLimits {
        max_work: baseline.work_used(),
        max_bytes: baseline.bytes_used(),
        max_limbs: 128,
    };
    let mut exact = BigIntBudget::new(caps);
    assert_eq!(a.checked_div(&b, &mut exact).unwrap(), expected);
    assert_eq!(exact.work_used(), caps.max_work);
    assert_eq!(exact.bytes_used(), caps.max_bytes);
    assert_eq!(a.checked_add(&b, &mut exact), Err(BigIntError::WorkLimit));
    let mut short = BigIntBudget::new(BigIntLimits {
        max_work: caps.max_work - 1,
        ..caps
    });
    assert_eq!(a.checked_div(&b, &mut short), Err(BigIntError::WorkLimit));
    assert!(short.work_used() > 0);
    let mut short = BigIntBudget::new(BigIntLimits {
        max_bytes: caps.max_bytes - 1,
        ..caps
    });
    assert_eq!(a.checked_div(&b, &mut short), Err(BigIntError::ByteLimit));
    assert!(short.bytes_used() > 0);
    parts(&a, "9718237487629173826387263827/96172839187398127387");
    parts(&b, "-149836298361927309121/7272361278361728319");
    let z = BigRational::zero(input).unwrap();
    let mut zero_work = BigIntBudget::new(BigIntLimits {
        max_work: 0,
        ..caps
    });
    assert_eq!(
        z.checked_cmp(&z, &mut zero_work),
        Err(BigIntError::WorkLimit)
    );
}

#[test]
fn dense_contraction_lifts_fixed_coefficients_and_handles_axes() {
    let l = Limits::default();
    let b = &mut generous();
    let fixed = RationalDenseTensor::new(&[], &[LinearValue::from_ratio(i128::MAX, 1).unwrap()], l)
        .unwrap();
    let two = RationalDenseTensor::new(&[], &[LinearValue::from_ratio(2, 1).unwrap()], l).unwrap();
    assert_eq!(
        fixed.contract(&two, &[], l),
        Err(ContractionError::Storage(Error::ArithmeticOverflow))
    );
    let fixed = BigRationalDenseTensor::from_fixed(&fixed, l, b).unwrap();
    let two = BigRationalDenseTensor::from_fixed(&two, l, b).unwrap();
    let result = fixed.contract(&two, &[], l, b).unwrap();
    assert_eq!(result.shape().extents(), &[]);
    parts(
        result.get(&[]).unwrap(),
        "340282366920938463463374607431768211454/1",
    );
    assert!(matches!(result.get(&[0]), Err(Error::OrderMismatch { .. })));

    let a = BigRationalDenseTensor::new(
        &[2, 2],
        &[q(1, 2, b), q(2, 3, b), q(-1, 4, b), q(1, 5, b)],
        l,
        b,
    )
    .unwrap();
    let c = BigRationalDenseTensor::new(
        &[2, 2],
        &[q(1, 2, b), q(1, 3, b), q(1, 4, b), q(-1, 5, b)],
        l,
        b,
    )
    .unwrap();
    let out = a.contract(&c, &[(0, 1), (1, 0)], l, b).unwrap();
    // Pair axes transposed: 1/4 + 1/6 - 1/12 - 1/25 = 22/75.
    parts(out.get(&[]).unwrap(), "22/75");
    let reordered = a.contract(&c, &[(1, 0), (0, 1)], l, b).unwrap();
    assert_eq!(reordered, out);
    let outer = two.contract(&a, &[], l, b).unwrap();
    assert_eq!(outer.shape().extents(), &[2, 2]);
    for (v, e) in outer.entries().iter().zip(["1/1", "4/3", "-1/2", "2/5"]) {
        parts(v, e);
    }
    assert!(matches!(
        a.contract(&c, &[(0, 0), (0, 1)], l, b),
        Err(BigRationalTensorError::Contraction(
            ContractionError::DuplicateAxis {
                side: ContractionSide::Left,
                axis: 0
            }
        ))
    ));
    assert!(matches!(
        a.contract(&c, &[(2, 0)], l, b),
        Err(BigRationalTensorError::Contraction(
            ContractionError::AxisOutOfRange { .. }
        ))
    ));
    let bad =
        BigRationalDenseTensor::new(&[3], &[q(1, 1, b), q(1, 1, b), q(1, 1, b)], l, b).unwrap();
    assert!(matches!(
        a.contract(&bad, &[(1, 0)], l, b),
        Err(BigRationalTensorError::Contraction(
            ContractionError::ExtentMismatch { .. }
        ))
    ));
    assert_eq!(
        BigRationalDenseTensor::new(&[2], &[], l, b),
        Err(BigRationalTensorError::Storage(Error::EntryCountMismatch {
            expected: 2,
            actual: 0
        }))
    );
    assert_eq!(
        BigRationalDenseTensor::new(&[0], &[], l, b),
        Err(BigRationalTensorError::Storage(Error::ZeroExtent(0)))
    );
    assert_eq!(
        BigRationalDenseTensor::new(&[usize::MAX, 2], &[], l, b),
        Err(BigRationalTensorError::Storage(Error::ShapeOverflow))
    );
}

#[test]
fn dense_contract_preflights_metadata_and_shares_arithmetic_caps() {
    let l = Limits::default();
    let b = &mut generous();
    let a = BigRationalDenseTensor::new(&[2], &[q(1, 3, b), q(1, 5, b)], l, b).unwrap();
    let c = BigRationalDenseTensor::new(&[2], &[q(1, 7, b), q(1, 11, b)], l, b).unwrap();
    let mut baseline = generous();
    let result = a.contract(&c, &[(0, 0)], l, &mut baseline).unwrap();
    parts(result.get(&[]).unwrap(), "76/1155");
    let caps = BigIntLimits {
        max_work: baseline.work_used(),
        max_bytes: baseline.bytes_used(),
        max_limbs: 128,
    };
    let mut exact = BigIntBudget::new(caps);
    assert_eq!(a.contract(&c, &[(0, 0)], l, &mut exact).unwrap(), result);
    assert_eq!(
        a.contract(&c, &[(0, 0)], l, &mut exact),
        Err(BigRationalTensorError::Arithmetic(BigIntError::WorkLimit))
    );
    let mut short = BigIntBudget::new(BigIntLimits {
        max_bytes: caps.max_bytes - 1,
        ..caps
    });
    assert_eq!(
        a.contract(&c, &[(0, 0)], l, &mut short),
        Err(BigRationalTensorError::Arithmetic(BigIntError::ByteLimit))
    );
    let mut meta = generous();
    assert_eq!(
        a.contract(
            &c,
            &[],
            Limits {
                max_entries: 3,
                ..l
            },
            &mut meta
        ),
        Err(BigRationalTensorError::Storage(Error::LimitExceeded(
            Resource::Entries
        )))
    );
    assert_eq!(meta.work_used(), 0);
    assert_eq!(meta.bytes_used(), 0);
    parts(a.get(&[0]).unwrap(), "1/3");
    parts(c.get(&[1]).unwrap(), "1/11");
}
