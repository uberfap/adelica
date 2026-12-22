use std::cmp::Ordering;
use tensor_geometry::bigint::{BigInt, BigIntBudget, BigIntError, BigIntLimits};

fn budget() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits::default())
}

fn q(n: i128, budget: &mut BigIntBudget) -> BigInt {
    BigInt::from_i128(n, budget).unwrap()
}

fn parse(s: &str, budget: &mut BigIntBudget) -> BigInt {
    BigInt::parse_decimal(s, budget).unwrap()
}

fn small_gcd(a: i128, b: i128) -> i128 {
    // Independent divisor scan on the small exhaustive fixture.
    if a == 0 || b == 0 {
        return a.abs().max(b.abs());
    }
    (1..=a.abs().min(b.abs()))
        .rev()
        .find(|&divisor| a % divisor == 0 && b % divisor == 0)
        .unwrap()
}

#[test]
fn exhaustive_signed_small_arithmetic_and_contracts() {
    for number in -24i128..=24 {
        for other in -24i128..=24 {
            let bgt = &mut budget();
            let a = q(number, bgt);
            let b = q(other, bgt);
            assert_eq!(a.cmp(&b), number.cmp(&other));
            assert_eq!(a.checked_cmp(&b, bgt).unwrap(), number.cmp(&other));
            assert_eq!(
                a.checked_add(&b, bgt).unwrap().try_to_i128(),
                Some(number + other)
            );
            assert_eq!(
                a.checked_sub(&b, bgt).unwrap().try_to_i128(),
                Some(number - other)
            );
            assert_eq!(
                a.checked_mul(&b, bgt).unwrap().try_to_i128(),
                Some(number * other)
            );
            assert_eq!(
                a.checked_gcd(&b, bgt).unwrap().try_to_i128(),
                Some(small_gcd(number, other))
            );
            if other >= 0 {
                assert_eq!(
                    a.checked_mul_u64(other as u64, bgt).unwrap().try_to_i128(),
                    Some(number * other)
                );
            }
            if other != 0 {
                let (quotient, rest) = a.checked_div_rem(&b, bgt).unwrap();
                assert_eq!(quotient.try_to_i128(), Some(number / other));
                assert_eq!(rest.try_to_i128(), Some(number % other));
                assert_eq!(
                    a.mod_u64(other.unsigned_abs() as u64, bgt).unwrap(),
                    number.rem_euclid(other.abs()) as u64
                );
            } else {
                assert_eq!(a.checked_div_rem(&b, bgt), Err(BigIntError::DivisionByZero));
                assert_eq!(a.mod_u64(0, bgt), Err(BigIntError::DivisionByZero));
            }
        }
    }
}

#[test]
fn exact_python_fixtures_cover_unsigned_residue_and_multilimb_division() {
    for case in include_str!("fixtures/bigint_oracle.txt").lines().skip(1) {
        let bgt = &mut budget();
        let data: Vec<_> = case.split_ascii_whitespace().collect();
        let a = parse(data[0], bgt);
        let b = parse(data[1], bgt);
        let modulus = data[2].parse::<u64>().unwrap();
        let add = a.checked_add(&b, bgt).unwrap();
        let sub = a.checked_sub(&b, bgt).unwrap();
        let product = a.checked_mul(&b, bgt).unwrap();
        let (quotient, rest) = a.checked_div_rem(&b, bgt).unwrap();
        let gcd = a.checked_gcd(&b, bgt).unwrap();
        for (decimal, value) in data[0..2]
            .iter()
            .chain(data[3..9].iter())
            .zip([&a, &b, &add, &sub, &product, &quotient, &rest, &gcd])
        {
            assert_eq!(&value.to_decimal(bgt).unwrap(), decimal, "{case}");
        }
        assert_eq!(
            a.mod_u64(modulus, bgt).unwrap(),
            data[9].parse::<u64>().unwrap()
        );
        if let Some(word) = b.try_to_u64() {
            assert_eq!(a.checked_mul_u64(word, bgt).unwrap(), product);
        }
        // Independent expected decimal results above; now exercise mathematical
        // identities and sign/range checks under the same mutable budget.
        assert_eq!(
            quotient
                .checked_mul(&b, bgt)
                .unwrap()
                .checked_add(&rest, bgt)
                .unwrap(),
            a
        );
        assert!(
            rest.checked_clone(bgt).unwrap().into_abs() < b.checked_clone(bgt).unwrap().into_abs()
        );
        assert!(rest.is_zero() || rest.is_negative() == a.is_negative());
        assert!(gcd > BigInt::zero());
    }
}

#[test]
fn machine_conversion_and_zero_are_canonical() {
    let bgt = &mut budget();
    for n in [i128::MIN, i128::MIN + 1, -1, 0, 1, i128::MAX] {
        let x = q(n, bgt);
        assert_eq!(x.try_to_i128(), Some(n));
        assert_eq!(x.try_to_u64(), u64::try_from(n).ok());
        assert_eq!(x.to_decimal(bgt).unwrap(), n.to_string());
    }
    let largest_u64 = BigInt::from_u64(u64::MAX, bgt).unwrap();
    assert_eq!(largest_u64.try_to_u64(), Some(u64::MAX));
    let just_above_i128_max = q(i128::MIN, bgt).into_abs();
    assert_eq!(just_above_i128_max.try_to_i128(), None);
    assert_eq!(
        just_above_i128_max.into_negated().try_to_i128(),
        Some(i128::MIN)
    );
    let below_i128_min = q(i128::MIN, bgt).checked_sub(&q(1, bgt), bgt).unwrap();
    assert_eq!(below_i128_min.try_to_i128(), None);
    let zero = BigInt::zero().into_negated().into_abs();
    assert!(!zero.is_negative());
    assert_eq!(zero.limb_len(), 0);
    assert_eq!(zero.to_decimal(bgt).unwrap(), "0");
}

#[test]
fn limb_caps_distinguish_scratch_width_from_normalized_width() {
    let bgt = &mut BigIntBudget::new(BigIntLimits {
        max_limbs: 1,
        ..BigIntLimits::default()
    });
    let maximum = q(i128::from(u32::MAX), bgt);
    let one = q(1, bgt);
    let two = q(2, bgt);
    assert_eq!(one.checked_add(&one, bgt).unwrap(), two);
    assert_eq!(maximum.checked_mul(&one, bgt).unwrap(), maximum);
    assert_eq!(maximum.checked_mul_u64(1, bgt).unwrap(), maximum);
    assert_eq!(maximum.checked_add(&one, bgt), Err(BigIntError::LimbLimit));
    assert_eq!(maximum.checked_mul(&two, bgt), Err(BigIntError::LimbLimit));
    assert_eq!(
        maximum.checked_mul_u64(1 << 32, bgt),
        Err(BigIntError::LimbLimit)
    );
    assert_eq!(BigInt::from_u64(1 << 32, bgt), Err(BigIntError::LimbLimit));
    assert_eq!(
        BigInt::parse_decimal("4294967296", bgt),
        Err(BigIntError::LimbLimit)
    );
    assert_eq!(parse("4294967295", bgt), maximum);

    let wide = q(i128::MAX, &mut budget());
    assert_eq!(wide.checked_cmp(&maximum, bgt), Err(BigIntError::LimbLimit));
    assert_eq!(wide.checked_add(&wide, bgt), Err(BigIntError::LimbLimit));
    assert_eq!(wide.mod_u64(3, bgt), Err(BigIntError::LimbLimit));
    assert_eq!(wide.to_decimal(bgt), Err(BigIntError::LimbLimit));

    let bgt = &mut BigIntBudget::new(BigIntLimits {
        max_limbs: 0,
        ..BigIntLimits::default()
    });
    assert!(parse("0", bgt).is_zero());
    assert_eq!(BigInt::parse_decimal("1", bgt), Err(BigIntError::LimbLimit));
}

#[test]
fn decimal_rejects_noncanonical_trailing_and_unicode_data() {
    let bgt = &mut budget();
    for bad in [
        "", "-", "+1", "00", "-0", "012", "-01", " 1", "1\n", "1_0", "١", "１", "0a", "1\0", "--1",
        "12é", "∞",
    ] {
        assert_eq!(
            BigInt::parse_decimal(bad, bgt),
            Err(BigIntError::InvalidDecimal),
            "{bad:?}"
        );
    }
    for good in [
        "0",
        "1",
        "-1",
        "1000000000",
        "-1000000000000000000",
        "429496729600000000000000000000001",
    ] {
        assert_eq!(parse(good, bgt).to_decimal(bgt).unwrap(), good);
    }
}

#[test]
fn work_and_allocation_budgets_are_shared_and_never_report_partial_values() {
    let one = q(1, &mut budget());
    let mut bgt = BigIntBudget::new(BigIntLimits {
        max_bytes: 8,
        max_work: 100,
        max_limbs: 8,
    });
    assert_eq!(
        one.checked_add(&one, &mut bgt).unwrap().try_to_i128(),
        Some(2)
    );
    assert_eq!(bgt.bytes_used(), 8);
    assert_eq!(one.checked_add(&one, &mut bgt), Err(BigIntError::ByteLimit));
    assert_eq!(bgt.bytes_used(), 8);

    let mut by_work = BigIntBudget::new(BigIntLimits {
        max_work: 2,
        ..BigIntLimits::default()
    });
    assert_eq!(one.checked_cmp(&one, &mut by_work), Ok(Ordering::Equal));
    assert_eq!(one.checked_cmp(&one, &mut by_work), Ok(Ordering::Equal));
    assert_eq!(
        one.checked_cmp(&one, &mut by_work),
        Err(BigIntError::WorkLimit)
    );
    assert_eq!(by_work.work_used(), 2);

    let a = q(i128::MAX, &mut budget());
    let b = q(1 << 64, &mut budget());
    let mut tight = BigIntBudget::new(BigIntLimits {
        max_work: 20,
        ..BigIntLimits::default()
    });
    assert_eq!(
        a.checked_div_rem(&b, &mut tight),
        Err(BigIntError::WorkLimit)
    );
    assert_eq!(
        tight.bytes_used(),
        0,
        "preflight stops before long-division scratch"
    );
    let mut tight = BigIntBudget::new(BigIntLimits {
        max_bytes: 3,
        ..BigIntLimits::default()
    });
    assert_eq!(a.checked_mul(&b, &mut tight), Err(BigIntError::ByteLimit));
    assert_eq!(a.to_decimal(&mut tight), Err(BigIntError::ByteLimit));

    let mut counters = BigIntBudget::new(BigIntLimits {
        max_bytes: usize::MAX,
        max_work: u64::MAX,
        max_limbs: 1,
    });
    counters.charge_work(u64::MAX).unwrap();
    counters.charge_bytes(usize::MAX).unwrap();
    assert_eq!(counters.charge_work(1), Err(BigIntError::WorkLimit));
    assert_eq!(counters.charge_bytes(1), Err(BigIntError::ByteLimit));
    assert_eq!(counters.work_used(), u64::MAX);
    assert_eq!(counters.bytes_used(), usize::MAX);
}
