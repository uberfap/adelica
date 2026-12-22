//! Focused gate for normal-form arithmetic, using the public checked backend.

use tensor_geometry::bigint::{BigInt, BigIntBudget, BigIntError, BigIntLimits};

fn budget() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits::default())
}

fn decimal(text: &str) -> BigInt {
    BigInt::parse_decimal(text, &mut budget()).unwrap()
}

const TWO_TO_256: &str =
    "115792089237316195423570985008687907853269984665640564039457584007913129639936";

#[test]
fn carries_and_borrows_cross_eight_full_words() {
    // Decimal values independently generated as 2**256, 2**256-1,
    // and (2**256-1)**2, not recomputed via the backend as expectations.
    let x = decimal(TWO_TO_256);
    let y =
        decimal("115792089237316195423570985008687907853269984665640564039457584007913129639935");
    let product = decimal(concat!(
        "134078079299425970995740249982058461274793658205923933777235614437217640300733",
        "15392623399665776056285720014482370779510884422601683867654778417822746804225"
    ));
    let one = BigInt::from_u64(1, &mut budget()).unwrap();
    let m = &mut budget();
    assert_eq!(y.checked_add(&one, m).unwrap(), x);
    assert_eq!(x.checked_sub(&one, m).unwrap(), y);
    let negative = x.checked_clone(m).unwrap().into_negated();
    assert_eq!(negative.checked_add(&y, m).unwrap(), one.into_negated());
    assert_eq!(y.checked_mul(&y, m).unwrap(), product);
    assert_eq!(x.checked_add(&negative, m).unwrap(), BigInt::zero());
}

#[test]
fn truncating_division_crosses_each_radix_alignment_with_all_signs() {
    // Independent i128 division oracle. The constructed divisor always has
    // at least two words, including values just above a radix boundary.
    let test = &mut budget();
    for shift in 0..32_u32 {
        for d in [(1_i128 << 32) + 1, (1 << 60) - 1, 1 << 63] {
            let quotient = (1_i128 << (32 + shift)) + 117;
            for r in [0, 1, d - 1] {
                let a = d * quotient + r;
                for (x, y) in [(a, d), (-a, d), (a, -d), (-a, -d)] {
                    let dividend = BigInt::from_i128(x, test).unwrap();
                    let divisor = BigInt::from_i128(y, test).unwrap();
                    let (q, r) = dividend.checked_div_rem(&divisor, test).unwrap();
                    assert_eq!(q.try_to_i128(), Some(x / y), "{x} / {y}");
                    assert_eq!(r.try_to_i128(), Some(x % y), "{x} % {y}");
                }
            }
        }
    }
}

#[test]
fn long_euclid_chain_and_large_quotient_are_exact() {
    // Consecutive Fibonacci values from Python integers, multiplied by 2**128.
    // The known gcd is the common factor (consecutive Fibonacci numbers are
    // coprime); the small modulo path is used only as a cross-check.
    let test = &mut budget();
    let a = decimal("51316057762869413228268160123181002180374142722973887033051292777169551360");
    let b = decimal("-83031125628975602355499453944024152219611282818997083783031755759863988224");
    let gcd = decimal("340282366920938463463374607431768211456");
    assert_eq!(a.checked_gcd(&b, test).unwrap(), gcd);
    assert_eq!(b.checked_gcd(&a, test).unwrap(), gcd);
    let wide = decimal(TWO_TO_256);
    let divisor = decimal("18446744073709551617");
    let (q, r) = wide.checked_div_rem(&divisor, test).unwrap();
    assert_eq!(
        q,
        decimal("6277101735386680763495507056286727952657427581105975853055")
    );
    assert_eq!(r.try_to_i128(), Some(1));
}

#[test]
fn sequence_work_and_requested_bytes_are_shared_and_never_refunded() {
    let x = decimal(TWO_TO_256);
    let y = decimal("18446744073709551617");
    let operation = |b: &mut BigIntBudget| -> Result<(), BigIntError> {
        let (quotient, _) = x.checked_div_rem(&y, b)?;
        let _ = quotient.checked_gcd(&y, b)?;
        let _ = quotient.checked_mul(&y, b)?;
        Ok(())
    };
    let mut unlimited = budget();
    operation(&mut unlimited).unwrap();
    let first_work = unlimited.work_used();
    let first_bytes = unlimited.bytes_used();
    operation(&mut unlimited).unwrap();
    assert_eq!(unlimited.work_used(), 2 * first_work);
    assert_eq!(unlimited.bytes_used(), 2 * first_bytes);
    for (limits, expected) in [
        (
            BigIntLimits {
                max_work: 2 * first_work - 1,
                ..BigIntLimits::default()
            },
            BigIntError::WorkLimit,
        ),
        (
            BigIntLimits {
                max_bytes: 2 * first_bytes - 1,
                ..BigIntLimits::default()
            },
            BigIntError::ByteLimit,
        ),
    ] {
        let mut constrained = BigIntBudget::new(limits);
        operation(&mut constrained).unwrap();
        assert_eq!(operation(&mut constrained), Err(expected));
        assert!(constrained.work_used() >= first_work);
        assert!(constrained.bytes_used() > first_bytes);
        assert!(constrained.work_used() <= limits.max_work);
        assert!(constrained.bytes_used() <= limits.max_bytes);
    }
    let mut limb_limited = BigIntBudget::new(BigIntLimits {
        max_limbs: x.limb_len() - 1,
        ..BigIntLimits::default()
    });
    assert_eq!(
        x.checked_div_rem(&y, &mut limb_limited),
        Err(BigIntError::LimbLimit)
    );
    assert_eq!(
        y.checked_gcd(&x, &mut limb_limited),
        Err(BigIntError::LimbLimit)
    );
    // A failed growing result still consumes already-requested work/bytes.
    let mut one_limb = BigIntBudget::new(BigIntLimits {
        max_limbs: 1,
        ..BigIntLimits::default()
    });
    let maximum = decimal("4294967295");
    let one = decimal("1");
    assert_eq!(
        maximum.checked_add(&one, &mut one_limb),
        Err(BigIntError::LimbLimit)
    );
    assert!(one_limb.work_used() > 0);
    assert!(one_limb.bytes_used() > 0);
}
