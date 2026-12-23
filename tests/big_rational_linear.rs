use tensor_geometry::{
    big_rational::BigRational,
    bigint::{BigIntBudget, BigIntError, BigIntLimits},
    explicit::{
        Error, Limits, Resource,
        big_rational_linear::{
            BigRationalAffineSolution, BigRationalLinearError, BigRationalLinearStatus,
            BigRationalRowOperation, replay_big_rational_linear_system, solve_big_rational,
        },
        big_rational_tensor::BigRationalDenseTensor,
    },
};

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

fn parse(text: &str, budget: &mut BigIntBudget) -> BigRational {
    let (n, d) = text.split_once('/').unwrap();
    BigRational::parse_decimal_parts(n, d, budget).unwrap()
}

fn values(text: &str, budget: &mut BigIntBudget) -> Vec<BigRational> {
    if text == "-" {
        return Vec::new();
    }
    text.split_whitespace().map(|x| parse(x, budget)).collect()
}

fn matrix(shape: &[usize], text: &str) -> BigRationalDenseTensor {
    let b = &mut generous();
    BigRationalDenseTensor::new(shape, &values(text, b), Limits::default(), b).unwrap()
}

fn check_multiply_back(
    matrix: &BigRationalDenseTensor,
    right_hand_side: &[BigRational],
    affine: &BigRationalAffineSolution,
) {
    let columns = affine.particular.len();
    let b = &mut generous();
    for (row, rhs) in matrix.entries().chunks_exact(columns).zip(right_hand_side) {
        let product = |vector: &[BigRational], b: &mut BigIntBudget| -> BigRational {
            let mut s = BigRational::zero(b).unwrap();
            for (a, x) in row.iter().zip(vector) {
                s = s.checked_add(&a.checked_mul(x, b).unwrap(), b).unwrap();
            }
            s
        };
        assert_eq!(&product(&affine.particular, b), rhs);
        for vector in affine.nullspace_basis.chunks_exact(columns) {
            assert!(product(vector, b).is_zero());
        }
    }
}

#[test]
fn independent_minor_and_cramer_oracle_and_replay() {
    let limits = Limits::default();
    let fixture = include_str!("fixtures/big_rational_linear_oracle.txt");
    let mut count = 0;
    for line in fixture.lines().filter(|x| !x.starts_with('#')) {
        count += 1;
        let fields: Vec<_> = line.split(" | ").collect();
        let shape: Vec<_> = fields[0]
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        let input = matrix(&shape, fields[1]);
        let rhs = values(fields[2], &mut generous());
        let pivots: Vec<usize> = if fields[3] == "-" {
            Vec::new()
        } else {
            fields[3]
                .split_whitespace()
                .map(|x| x.parse().unwrap())
                .collect()
        };
        let report = solve_big_rational(&input, &rhs, limits, &mut generous())
            .unwrap_or_else(|error| panic!("case {count}: {error:?}"));
        assert_eq!(report.outcome.rank, pivots.len(), "case {count}");
        assert_eq!(report.outcome.pivot_columns, pivots, "case {count}");
        match &report.outcome.status {
            BigRationalLinearStatus::Consistent(affine) => {
                assert_eq!(fields[4], "C", "case {count}");
                assert_eq!(
                    affine.particular,
                    values(fields[5], &mut generous()),
                    "case {count}"
                );
                assert_eq!(
                    affine.nullspace_basis,
                    values(fields[6], &mut generous()),
                    "case {count}"
                );
                let free: Vec<_> = (0..shape[1]).filter(|j| !pivots.contains(j)).collect();
                assert_eq!(affine.free_columns, free, "case {count}");
                check_multiply_back(&input, &rhs, affine);
            }
            BigRationalLinearStatus::Inconsistent { contradiction_row } => {
                assert_eq!(fields[4], "I", "case {count}");
                assert!((*contradiction_row >= pivots.len()) && (*contradiction_row < shape[0]));
            }
        }
        let replay = replay_big_rational_linear_system(
            &input,
            &rhs,
            &report.operations,
            limits,
            &mut generous(),
        )
        .unwrap_or_else(|error| panic!("replay case {count}: {error:?}"));
        assert_eq!(replay.outcome, report.outcome, "case {count}");
    }
    assert_eq!(count, 85);
}

#[test]
fn reject_invalid_operations_and_incomplete_reduction() {
    let input = matrix(&[2, 2], "2/1 1/1 0/1 3/1");
    let rhs = [q(4, 1), q(9, 1)];
    let limits = Limits::default();
    let report = solve_big_rational(&input, &rhs, limits, &mut generous()).unwrap();
    assert!(report.operations.len() >= 3);
    for end in 0..report.operations.len() {
        assert!(matches!(
            replay_big_rational_linear_system(
                &input,
                &rhs,
                &report.operations[..end],
                limits,
                &mut generous()
            ),
            Err(BigRationalLinearError::NotReduced { .. })
        ));
    }
    for op in [
        BigRationalRowOperation::Scale {
            row: 0,
            factor: q(0, 1),
        },
        BigRationalRowOperation::Scale {
            row: 2,
            factor: q(4, 1),
        },
        BigRationalRowOperation::Swap {
            first: 0,
            second: 0,
        },
        BigRationalRowOperation::Swap {
            first: 2,
            second: 0,
        },
        BigRationalRowOperation::AddScaled {
            target: 0,
            source: 0,
            factor: q(0, 1),
        },
        BigRationalRowOperation::AddScaled {
            target: 0,
            source: 2,
            factor: q(0, 1),
        },
    ] {
        assert_eq!(
            replay_big_rational_linear_system(&input, &rhs, &[op], limits, &mut generous()),
            Err(BigRationalLinearError::InvalidOperation { step: 0 })
        );
    }

    // Explicit invalid RREF shapes: zero row before nonzero row, duplicate
    // pivot, decreasing pivot columns, pivot not scaled, and nonzero above
    // the pivot. The tape cannot simply claim a rank or consistency.
    for text in [
        "0/1 0/1 1/1 0/1",
        "1/1 0/1 1/1 0/1",
        "0/1 1/1 1/1 0/1",
        "2/1 0/1 0/1 1/1",
        "1/1 3/1 0/1 1/1",
    ] {
        assert!(matches!(
            replay_big_rational_linear_system(
                &matrix(&[2, 2], text),
                &rhs,
                &[],
                limits,
                &mut generous()
            ),
            Err(BigRationalLinearError::NotReduced { .. })
        ));
    }

    // A genuinely different legal tape is accepted; the replay does not
    // enforce the generator's pivot choices or original operation count.
    let identity = matrix(&[2, 2], "1/1 0/1 0/1 1/1");
    let alternate = [
        BigRationalRowOperation::Swap {
            first: 0,
            second: 1,
        },
        BigRationalRowOperation::Swap {
            first: 0,
            second: 1,
        },
        BigRationalRowOperation::AddScaled {
            target: 0,
            source: 1,
            factor: q(7, 3),
        },
        BigRationalRowOperation::AddScaled {
            target: 0,
            source: 1,
            factor: q(-7, 3),
        },
        BigRationalRowOperation::Scale {
            row: 1,
            factor: q(-127, 97),
        },
        BigRationalRowOperation::Scale {
            row: 1,
            factor: q(-97, 127),
        },
        BigRationalRowOperation::AddScaled {
            target: 1,
            source: 0,
            factor: q(0, 1),
        },
    ];
    let a = replay_big_rational_linear_system(&identity, &rhs, &alternate, limits, &mut generous())
        .unwrap();
    let b =
        replay_big_rational_linear_system(&identity, &rhs, &[], limits, &mut generous()).unwrap();
    assert_eq!(a.outcome, b.outcome);
    // Same certificate, altered trusted input. An identity system remains
    // reduced but the changed RHS must yield a different actual result.
    let changed = replay_big_rational_linear_system(
        &identity,
        &[q(4, 1), q(8, 1)],
        &alternate,
        limits,
        &mut generous(),
    )
    .unwrap();
    assert_ne!(a.outcome, changed.outcome);
    assert_eq!(
        replay_big_rational_linear_system(
            &identity,
            &rhs,
            &[BigRationalRowOperation::Scale {
                row: 0,
                factor: q(2, 1)
            }],
            limits,
            &mut generous(),
        ),
        Err(BigRationalLinearError::NotReduced { row: 0 })
    );
}

#[test]
fn exact_metadata_and_shared_arithmetic_limits_for_solve_and_replay() {
    let input = matrix(&[2, 3], "0/1 2/5 3/7 5/3 1/4 1/7");
    let rhs = [q(13, 1), q(17, 1)];
    let limits = Limits::default();
    let report = solve_big_rational(&input, &rhs, limits, &mut generous()).unwrap();
    let replay = replay_big_rational_linear_system(
        &input,
        &rhs,
        &report.operations,
        limits,
        &mut generous(),
    )
    .unwrap();
    for (generate, usage) in [(true, report.usage), (false, replay.usage)] {
        let run = |limits, arithmetic: &mut BigIntBudget| {
            if generate {
                solve_big_rational(&input, &rhs, limits, arithmetic).map(|x| (x.outcome, x.usage))
            } else {
                replay_big_rational_linear_system(
                    &input,
                    &rhs,
                    &report.operations,
                    limits,
                    arithmetic,
                )
                .map(|x| (x.outcome, x.usage))
            }
        };
        let exact = Limits {
            max_order: 2,
            max_entries: 8,
            max_bytes: usage.requested_bytes,
            max_work: usage.execution_work,
        };
        let arith = BigIntLimits {
            max_limbs: 128,
            max_bytes: usage.arithmetic_requested_bytes,
            max_work: usage.arithmetic_work,
        };
        let (outcome, measured) = run(exact, &mut BigIntBudget::new(arith)).unwrap();
        assert_eq!(outcome, report.outcome);
        assert_eq!(measured, usage);
        for (resource, lim) in [
            (
                Resource::Order,
                Limits {
                    max_order: 1,
                    ..exact
                },
            ),
            (
                Resource::Entries,
                Limits {
                    max_entries: 7,
                    ..exact
                },
            ),
            (
                Resource::Bytes,
                Limits {
                    max_bytes: exact.max_bytes - 1,
                    ..exact
                },
            ),
            (
                Resource::Work,
                Limits {
                    max_work: exact.max_work - 1,
                    ..exact
                },
            ),
        ] {
            assert_eq!(
                run(lim, &mut generous()),
                Err(BigRationalLinearError::Storage(Error::LimitExceeded(
                    resource
                )))
            );
        }
        for (error, lim) in [
            (
                BigIntError::WorkLimit,
                BigIntLimits {
                    max_work: arith.max_work - 1,
                    ..arith
                },
            ),
            (
                BigIntError::ByteLimit,
                BigIntLimits {
                    max_bytes: arith.max_bytes - 1,
                    ..arith
                },
            ),
        ] {
            let b = &mut BigIntBudget::new(lim);
            assert_eq!(
                run(exact, b),
                Err(BigRationalLinearError::Arithmetic(error))
            );
            assert!(b.work_used() + u64::try_from(b.bytes_used()).unwrap() > 0);
        }
        let shared = &mut BigIntBudget::new(BigIntLimits {
            max_work: arith.max_work + 326,
            max_bytes: arith.max_bytes + 2048,
            ..arith
        });
        shared.charge_work(326).unwrap();
        shared.charge_bytes(2048).unwrap();
        assert_eq!(run(exact, shared).unwrap().1, usage);
        assert_eq!(shared.work_used(), arith.max_work + 326);
        assert_eq!(shared.bytes_used(), arith.max_bytes + 2048);
    }

    // Request for an n-dimensional kernel is itself bounded even for the
    // tiny one-row all-zero input.
    let zero = matrix(&[1, 4], "0/1 0/1 0/1 0/1");
    let cap = Limits {
        max_entries: 5,
        ..limits
    };
    assert_eq!(
        solve_big_rational(&zero, &[q(0, 1)], cap, &mut generous()),
        Err(BigRationalLinearError::Storage(Error::LimitExceeded(
            Resource::Entries
        )))
    );
}

#[test]
fn shape_and_limb_admission_include_every_input_and_even_noop_tape_factors() {
    let limits = Limits::default();
    let zero_vector = matrix(&[1], "0/1");
    let zero = matrix(&[1, 1], "0/1");
    let wide = "1606938044258990275541962092341162602522202993782792835301376/7";
    let narrow = || {
        BigIntBudget::new(BigIntLimits {
            max_limbs: 1,
            ..BigIntLimits::default()
        })
    };
    assert_eq!(
        solve_big_rational(&zero_vector, &[q(0, 1)], limits, &mut generous()),
        Err(BigRationalLinearError::Storage(Error::OrderMismatch {
            expected: 2,
            actual: 1
        }))
    );
    assert_eq!(
        solve_big_rational(&zero, &[], limits, &mut generous()),
        Err(BigRationalLinearError::Storage(Error::EntryCountMismatch {
            expected: 1,
            actual: 0
        }))
    );
    assert_eq!(
        solve_big_rational(&matrix(&[1, 1], wide), &[q(0, 1)], limits, &mut narrow()),
        Err(BigRationalLinearError::Arithmetic(BigIntError::LimbLimit))
    );
    assert_eq!(
        solve_big_rational(
            &zero,
            &[parse(wide, &mut generous())],
            limits,
            &mut narrow()
        ),
        Err(BigRationalLinearError::Arithmetic(BigIntError::LimbLimit))
    );
    // The row is all zero, but a very large factor still fails admission.
    assert_eq!(
        replay_big_rational_linear_system(
            &zero,
            &[q(0, 1)],
            &[BigRationalRowOperation::Scale {
                row: 0,
                factor: parse(wide, &mut generous())
            }],
            limits,
            &mut narrow(),
        ),
        Err(BigRationalLinearError::Arithmetic(BigIntError::LimbLimit))
    );
    let zeros = matrix(&[2, 1], "0/1 0/1");
    assert_eq!(
        replay_big_rational_linear_system(
            &zeros,
            &[q(0, 1), q(0, 1)],
            &[BigRationalRowOperation::AddScaled {
                target: 0,
                source: 1,
                factor: parse(wide, &mut generous())
            }],
            limits,
            &mut narrow(),
        ),
        Err(BigRationalLinearError::Arithmetic(BigIntError::LimbLimit))
    );
}
