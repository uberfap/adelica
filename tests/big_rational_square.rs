use tensor_geometry::{
    big_rational::BigRational,
    bigint::{BigIntBudget, BigIntError, BigIntLimits},
    explicit::{
        Error, Limits, Resource,
        big_rational_linear::{
            BigRationalLinearError, BigRationalRowOperation, BigRationalSquareInverse,
            BigRationalSquareMode, analyze_big_rational_square, replay_big_rational_square,
            verify_big_rational_inverse,
        },
        big_rational_tensor::BigRationalDenseTensor,
    },
};

use BigRationalSquareMode::{DeterminantAndInverse as Full, DeterminantOnly as Det};

fn generous() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits {
        max_limbs: 128,
        max_work: 300_000_000,
        max_bytes: 256 * 1024 * 1024,
    })
}

fn q(n: i128, d: i128) -> BigRational {
    BigRational::from_i128(n, d, &mut generous()).unwrap()
}

fn parse(s: &str, budget: &mut BigIntBudget) -> BigRational {
    let (n, d) = s.split_once('/').unwrap();
    BigRational::parse_decimal_parts(n, d, budget).unwrap()
}

fn values(s: &str) -> Vec<BigRational> {
    let b = &mut generous();
    s.split_whitespace().map(|x| parse(x, b)).collect()
}

fn matrix(shape: &[usize], s: &str) -> BigRationalDenseTensor {
    BigRationalDenseTensor::new(shape, &values(s), Limits::default(), &mut generous()).unwrap()
}

#[test]
fn independent_leibniz_minors_cofactors_and_all_replays() {
    let limits = Limits::default();
    let mut count = 0;
    for line in include_str!("fixtures/big_rational_square_oracle.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        count += 1;
        let f: Vec<_> = line.split(" | ").collect();
        let n: usize = f[0].parse().unwrap();
        let input = matrix(&[n, n], f[1]);
        let rank: usize = f[2].parse().unwrap();
        let det = parse(f[3], &mut generous());
        let a = analyze_big_rational_square(&input, Full, limits, &mut generous())
            .unwrap_or_else(|e| panic!("case {count}: {e:?}"));
        let d = analyze_big_rational_square(&input, Det, limits, &mut generous()).unwrap();
        assert_eq!(a.outcome.rank, rank, "case {count}");
        assert_eq!(a.outcome.determinant, det, "case {count}");
        assert_eq!(d.outcome.rank, rank);
        assert_eq!(d.outcome.determinant, det);
        assert_eq!(d.operations, a.operations);
        assert_eq!(
            replay_big_rational_square(&input, &a.operations, Full, limits, &mut generous())
                .unwrap()
                .outcome,
            a.outcome
        );
        assert_eq!(
            replay_big_rational_square(&input, &a.operations, Det, limits, &mut generous())
                .unwrap()
                .outcome,
            d.outcome
        );
        if rank == n {
            assert_ne!(f[4], "-");
            assert_eq!(d.outcome.inverse, BigRationalSquareInverse::NotRequested);
            let BigRationalSquareInverse::Invertible(inv) = a.outcome.inverse else {
                panic!("case {count}: missing inverse");
            };
            assert_eq!(inv.entries(), &values(f[4]), "case {count}");
            verify_big_rational_inverse(&input, &inv, limits, &mut generous()).unwrap();
            let product = inv
                .contract(&input, &[(1, 0)], limits, &mut generous())
                .unwrap();
            for row in 0..n {
                for column in 0..n {
                    assert_eq!(
                        product.get(&[row, column]).unwrap(),
                        &q(i128::from(row == column), 1),
                        "case {count}"
                    );
                }
            }
            assert!(a.usage.requested_bytes > d.usage.requested_bytes);
        } else {
            assert_eq!(f[4], "-");
            assert_eq!(a.outcome.inverse, BigRationalSquareInverse::Singular);
            assert_eq!(d.outcome.inverse, BigRationalSquareInverse::Singular);
            assert_eq!(
                a.usage, d.usage,
                "singular inverse request must not allocate an identity"
            );
        }
    }
    assert_eq!(count, 80);
}

#[test]
fn adversarial_tape_parity_scale_and_trusted_input_checks() {
    let limits = Limits::default();
    let a = matrix(&[2, 2], "0/1 2/3 3/7 0/1");
    let report = analyze_big_rational_square(&a, Full, limits, &mut generous()).unwrap();
    assert_eq!(report.outcome.determinant, q(-2, 7));
    assert!(matches!(
        report.operations[0],
        BigRationalRowOperation::Swap { .. }
    ));
    for end in 0..report.operations.len() {
        assert!(matches!(
            replay_big_rational_square(
                &a,
                &report.operations[..end],
                Full,
                limits,
                &mut generous()
            ),
            Err(BigRationalLinearError::NotReduced { .. })
        ));
    }
    assert!(matches!(
        replay_big_rational_square(
            &matrix(&[2, 2], "0/1 2/3 3/8 0/1"),
            &report.operations,
            Full,
            limits,
            &mut generous()
        ),
        Err(BigRationalLinearError::NotReduced { .. })
    ));
    for op in [
        BigRationalRowOperation::Swap {
            first: 0,
            second: 0,
        },
        BigRationalRowOperation::Swap {
            first: 0,
            second: 2,
        },
        BigRationalRowOperation::Scale {
            row: 0,
            factor: q(0, 1),
        },
        BigRationalRowOperation::Scale {
            row: 2,
            factor: q(1, 1),
        },
        BigRationalRowOperation::AddScaled {
            target: 0,
            source: 0,
            factor: q(1, 1),
        },
        BigRationalRowOperation::AddScaled {
            target: 0,
            source: 2,
            factor: q(0, 1),
        },
    ] {
        assert_eq!(
            replay_big_rational_square(&a, &[op], Det, limits, &mut generous()),
            Err(BigRationalLinearError::InvalidOperation { step: 0 })
        );
    }
    let identity = matrix(&[2, 2], "1/1 0/1 0/1 1/1");
    let alternate = [
        BigRationalRowOperation::Swap {
            first: 0,
            second: 1,
        },
        BigRationalRowOperation::Scale {
            row: 0,
            factor: q(-3, 5),
        },
        BigRationalRowOperation::AddScaled {
            target: 1,
            source: 0,
            factor: q(-2, 7),
        },
        BigRationalRowOperation::AddScaled {
            target: 1,
            source: 0,
            factor: q(2, 7),
        },
        BigRationalRowOperation::Scale {
            row: 0,
            factor: q(-5, 3),
        },
        BigRationalRowOperation::Swap {
            first: 0,
            second: 1,
        },
    ];
    let alt =
        replay_big_rational_square(&identity, &alternate, Full, limits, &mut generous()).unwrap();
    let empty = replay_big_rational_square(&identity, &[], Full, limits, &mut generous()).unwrap();
    assert_eq!(alt.outcome, empty.outcome);
    assert_eq!(alt.outcome.determinant, q(1, 1));
    let zero = matrix(&[2, 2], "0/1 0/1 0/1 0/1");
    assert_eq!(
        replay_big_rational_square(&zero, &alternate, Full, limits, &mut generous())
            .unwrap()
            .outcome,
        replay_big_rational_square(&zero, &[], Det, limits, &mut generous())
            .unwrap()
            .outcome
    );
    let BigRationalSquareInverse::Invertible(inv) = report.outcome.inverse else {
        panic!("expected inverse")
    };
    let changed = matrix(&[2, 2], "0/1 2/3 3/8 0/1");
    assert!(matches!(
        verify_big_rational_inverse(&changed, &inv, limits, &mut generous()),
        Err(BigRationalLinearError::InverseMismatch { .. })
    ));
    assert!(matches!(
        verify_big_rational_inverse(&a, &identity, limits, &mut generous()),
        Err(BigRationalLinearError::InverseMismatch { .. })
    ));
    assert_eq!(
        verify_big_rational_inverse(&a, &matrix(&[1, 1], "1/1"), limits, &mut generous()),
        Err(BigRationalLinearError::InverseOrderMismatch {
            expected: 2,
            actual: 1
        })
    );
    assert_eq!(
        analyze_big_rational_square(&matrix(&[1, 2], "1/1 0/1"), Full, limits, &mut generous()),
        Err(BigRationalLinearError::NotSquare {
            rows: 1,
            columns: 2
        })
    );
    assert_eq!(
        replay_big_rational_square(&matrix(&[1], "1/1"), &[], Det, limits, &mut generous()),
        Err(BigRationalLinearError::Storage(Error::OrderMismatch {
            expected: 2,
            actual: 1
        }))
    );
}

#[test]
fn exact_and_one_short_resource_limits_cover_all_paths() {
    let limits = Limits::default();
    let a = matrix(&[2, 2], "0/1 -3/7 7/5 6/11");
    let report = analyze_big_rational_square(&a, Full, limits, &mut generous()).unwrap();
    let determinant = analyze_big_rational_square(&a, Det, limits, &mut generous()).unwrap();
    let BigRationalSquareInverse::Invertible(inv) = &report.outcome.inverse else {
        panic!("expected inverse")
    };
    let verify = verify_big_rational_inverse(&a, inv, limits, &mut generous()).unwrap();
    let replay_full =
        replay_big_rational_square(&a, &report.operations, Full, limits, &mut generous()).unwrap();
    let replay_det =
        replay_big_rational_square(&a, &report.operations, Det, limits, &mut generous()).unwrap();
    for (route, use_) in [
        (0, report.usage),
        (1, determinant.usage),
        (2, replay_full.usage),
        (3, replay_det.usage),
        (4, verify),
    ] {
        let run = |l, b: &mut BigIntBudget| match route {
            0 => analyze_big_rational_square(&a, Full, l, b).map(|r| r.usage),
            1 => analyze_big_rational_square(&a, Det, l, b).map(|r| r.usage),
            2 => replay_big_rational_square(&a, &report.operations, Full, l, b).map(|r| r.usage),
            3 => replay_big_rational_square(&a, &report.operations, Det, l, b).map(|r| r.usage),
            _ => verify_big_rational_inverse(&a, inv, l, b),
        };
        let exact = Limits {
            max_order: 2,
            max_entries: 6,
            max_bytes: use_.requested_bytes,
            max_work: use_.execution_work,
        };
        let arithmetic = BigIntLimits {
            max_limbs: 128,
            max_work: use_.arithmetic_work,
            max_bytes: use_.arithmetic_requested_bytes,
        };
        assert_eq!(
            run(exact, &mut BigIntBudget::new(arithmetic)).unwrap(),
            use_
        );
        assert_eq!(
            run(
                Limits {
                    max_order: 1,
                    ..exact
                },
                &mut generous()
            ),
            Err(BigRationalLinearError::Storage(Error::LimitExceeded(
                Resource::Order
            )))
        );
        assert_eq!(
            run(
                Limits {
                    max_entries: 3,
                    ..exact
                },
                &mut generous()
            ),
            Err(BigRationalLinearError::Storage(Error::LimitExceeded(
                Resource::Entries
            )))
        );
        assert_eq!(
            run(
                Limits {
                    max_work: exact.max_work - 1,
                    ..exact
                },
                &mut generous()
            ),
            Err(BigRationalLinearError::Storage(Error::LimitExceeded(
                Resource::Work
            )))
        );
        if exact.max_bytes > 0 {
            assert_eq!(
                run(
                    Limits {
                        max_bytes: exact.max_bytes - 1,
                        ..exact
                    },
                    &mut generous()
                ),
                Err(BigRationalLinearError::Storage(Error::LimitExceeded(
                    Resource::Bytes
                )))
            );
        }
        assert_eq!(
            run(
                exact,
                &mut BigIntBudget::new(BigIntLimits {
                    max_work: arithmetic.max_work - 1,
                    ..arithmetic
                })
            ),
            Err(BigRationalLinearError::Arithmetic(BigIntError::WorkLimit))
        );
        assert_eq!(
            run(
                exact,
                &mut BigIntBudget::new(BigIntLimits {
                    max_bytes: arithmetic.max_bytes - 1,
                    ..arithmetic
                })
            ),
            Err(BigRationalLinearError::Arithmetic(BigIntError::ByteLimit))
        );
        let b = &mut BigIntBudget::new(BigIntLimits {
            max_work: arithmetic.max_work + 10,
            max_bytes: arithmetic.max_bytes + 100,
            ..arithmetic
        });
        b.charge_work(10).unwrap();
        b.charge_bytes(100).unwrap();
        assert_eq!(run(exact, b).unwrap(), use_);
        assert_eq!(
            (b.work_used(), b.bytes_used()),
            (arithmetic.max_work + 10, arithmetic.max_bytes + 100)
        );
    }
    let det_only_cap = Limits {
        max_bytes: determinant.usage.requested_bytes,
        ..limits
    };
    assert!(analyze_big_rational_square(&a, Det, det_only_cap, &mut generous()).is_ok());
    assert_eq!(
        analyze_big_rational_square(&a, Full, det_only_cap, &mut generous()),
        Err(BigRationalLinearError::Storage(Error::LimitExceeded(
            Resource::Bytes
        )))
    );
    assert_eq!(
        analyze_big_rational_square(
            &a,
            Det,
            Limits {
                max_entries: 4,
                ..limits
            },
            &mut generous()
        ),
        Err(BigRationalLinearError::Storage(Error::LimitExceeded(
            Resource::Entries
        )))
    );
}

#[test]
fn all_limbs_are_admitted_even_on_zeros_and_singular_shortcuts() {
    let limits = Limits::default();
    let narrow = || {
        BigIntBudget::new(BigIntLimits {
            max_limbs: 1,
            ..BigIntLimits::default()
        })
    };
    let wide = "1606938044258990275541962092341162602522202993782792835301376/7";
    let zeros = matrix(&[1, 1], "0/1");
    let large = matrix(&[1, 1], wide);
    assert_eq!(
        analyze_big_rational_square(&large, Det, limits, &mut narrow()),
        Err(BigRationalLinearError::Arithmetic(BigIntError::LimbLimit))
    );
    assert_eq!(
        replay_big_rational_square(
            &zeros,
            &[BigRationalRowOperation::Scale {
                row: 0,
                factor: parse(wide, &mut generous())
            }],
            Full,
            limits,
            &mut narrow()
        ),
        Err(BigRationalLinearError::Arithmetic(BigIntError::LimbLimit))
    );
    assert_eq!(
        verify_big_rational_inverse(&zeros, &large, limits, &mut narrow()),
        Err(BigRationalLinearError::Arithmetic(BigIntError::LimbLimit))
    );
    assert_eq!(
        verify_big_rational_inverse(&large, &zeros, limits, &mut narrow()),
        Err(BigRationalLinearError::Arithmetic(BigIntError::LimbLimit))
    );
}
