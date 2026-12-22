use tensor_geometry::explicit::linear_algebra_certificate::{
    LinearAlgebraCertificateClaim as Claim, LinearAlgebraCertificateCoefficients as Coefficients,
    LinearAlgebraCertificateError as Error, LinearAlgebraCertificateField as Field,
    LinearAlgebraCertificateInterchangeLimits as InterchangeLimits,
    LinearAlgebraCertificateProblem as Problem, LinearAlgebraCertificateTextResource as Text,
    LinearAlgebraCertificateWitness as Witness, decode_linear_algebra_certificate,
    encode_linear_algebra_certificate, replay_linear_algebra_certificate,
    verify_linear_algebra_certificate,
};
use tensor_geometry::explicit::{
    DenseMatrix, DenseTensor, Error as StorageError, Limits, LinearValue, PrimeField, Resource,
    SparseTensor,
};

const EXTERNAL: &str = concat!(
    "tensor-geometry-linear-algebra 1 field rational matrix 2 2 2 0 2 3 3 ",
    "right-hand-side present 2 1 2 solution 2 1 2 2 3\n",
);

fn rational(n: i128, d: i128) -> LinearValue {
    LinearValue::from_ratio(n, d).unwrap()
}

fn matrix(rows: usize, cols: usize, entries: &[i64]) -> DenseMatrix {
    let limits = Limits::default();
    DenseTensor::new(&[rows, cols], entries, limits)
        .unwrap()
        .flatten(&[true, false], limits)
        .unwrap()
}

fn check(problem: Problem<'_>, witness: Witness<'_>) {
    assert_eq!(
        verify_linear_algebra_certificate(problem, witness, Limits::default())
            .unwrap()
            .claim(),
        witness.claim
    );
    let limits = InterchangeLimits::default();
    let text = encode_linear_algebra_certificate(problem, witness, limits).unwrap();
    let decoded = decode_linear_algebra_certificate(problem, &text, limits).unwrap();
    assert_eq!(
        encode_linear_algebra_certificate(problem, decoded.witness(), limits).unwrap(),
        text
    );
    assert_eq!(
        replay_linear_algebra_certificate(problem, &text, limits)
            .unwrap()
            .claim(),
        witness.claim
    );
}

#[test]
fn independent_text_vector_round_trips_across_storage_types() {
    let exact = Limits::default();
    let limits = InterchangeLimits::default();
    let a = matrix(2, 2, &[2, 0, 0, 3]);
    let sparse = SparseTensor::new(&[2, 2], &[([1, 1], 3), ([0, 0], 2)], exact)
        .unwrap()
        .flatten(&[true, false], exact)
        .unwrap();
    for matrix in [(&a).into(), (&sparse).into()] {
        let problem = Problem {
            matrix,
            right_hand_side: Some(&[1, 2]),
            field: Field::Rational,
        };
        let parsed = decode_linear_algebra_certificate(problem, EXTERNAL, limits).unwrap();
        let Coefficients::Rational(x) = parsed.witness().coefficients else {
            panic!("wrong field")
        };
        assert_eq!(x, &[rational(1, 2), rational(2, 3)]);
        assert_eq!(
            encode_linear_algebra_certificate(problem, parsed.witness(), limits).unwrap(),
            EXTERNAL
        );
        assert_eq!(
            replay_linear_algebra_certificate(problem, EXTERNAL, limits)
                .unwrap()
                .claim(),
            Claim::Solution
        );
    }
}

#[test]
fn solution_is_existence_not_uniqueness_and_claims_are_independently_checked() {
    let a = matrix(1, 2, &[1, 1]);
    let problem = Problem {
        matrix: (&a).into(),
        right_hand_side: Some(&[2]),
        field: Field::Rational,
    };
    for x in [
        [rational(1, 1), rational(1, 1)],
        [rational(0, 1), rational(2, 1)],
    ] {
        check(
            problem,
            Witness {
                claim: Claim::Solution,
                coefficients: Coefficients::Rational(&x),
            },
        );
    }
    let wrong = [rational(1, 1), rational(2, 1)];
    let witness = Witness {
        claim: Claim::Solution,
        coefficients: Coefficients::Rational(&wrong),
    };
    let limits = InterchangeLimits::default();
    let text = encode_linear_algebra_certificate(problem, witness, limits).unwrap();
    assert!(decode_linear_algebra_certificate(problem, &text, limits).is_ok());
    assert!(matches!(
        replay_linear_algebra_certificate(problem, &text, limits),
        Err(Error::InvalidWitness)
    ));
    assert!(matches!(
        verify_linear_algebra_certificate(
            problem,
            Witness {
                coefficients: Coefficients::Rational(&wrong[..1]),
                ..witness
            },
            Limits::default(),
        ),
        Err(Error::WitnessShape)
    ));
}

#[test]
fn inverse_checks_square_identity_and_rejects_singular_matrices() {
    let limits = Limits::default();
    let a = matrix(2, 2, &[2, 1, 0, 3]);
    let problem = Problem {
        matrix: (&a).into(),
        right_hand_side: None,
        field: Field::Rational,
    };
    let inverse = [
        rational(1, 2),
        rational(-1, 6),
        rational(0, 1),
        rational(1, 3),
    ];
    let witness = Witness {
        claim: Claim::Inverse,
        coefficients: Coefficients::Rational(&inverse),
    };
    check(problem, witness);
    let singular = matrix(2, 2, &[2, 1, 4, 2]);
    assert!(matches!(
        verify_linear_algebra_certificate(
            Problem {
                matrix: (&singular).into(),
                ..problem
            },
            witness,
            limits
        ),
        Err(Error::InvalidWitness)
    ));
    let rectangular = matrix(1, 2, &[1, 0]);
    assert!(matches!(
        verify_linear_algebra_certificate(
            Problem {
                matrix: (&rectangular).into(),
                ..problem
            },
            witness,
            limits
        ),
        Err(Error::ProblemShape)
    ));
    assert!(matches!(
        verify_linear_algebra_certificate(
            Problem {
                right_hand_side: Some(&[1, 2]),
                ..problem
            },
            witness,
            limits
        ),
        Err(Error::ProblemShape)
    ));

    // Independent closed-form inverses for determinant-one matrices.
    for left in -3_i64..=3 {
        for right in -2_i64..=2 {
            let a = matrix(2, 2, &[1 + left * right, left, right, 1]);
            let x = [1, -left, -right, 1 + left * right].map(|x| rational(i128::from(x), 1));
            check(
                Problem {
                    matrix: (&a).into(),
                    ..problem
                },
                Witness {
                    coefficients: Coefficients::Rational(&x),
                    ..witness
                },
            );
        }
    }
}

#[test]
fn inconsistency_requires_both_left_null_identity_and_nonzero_rhs_product() {
    let limits = Limits::default();
    let a = matrix(2, 2, &[1, 2, 2, 4]);
    let problem = Problem {
        matrix: (&a).into(),
        right_hand_side: Some(&[1, 3]),
        field: Field::Rational,
    };
    let y = [rational(-2, 1), rational(1, 1)];
    let witness = Witness {
        claim: Claim::Inconsistency,
        coefficients: Coefficients::Rational(&y),
    };
    check(problem, witness);
    assert!(matches!(
        verify_linear_algebra_certificate(
            Problem {
                right_hand_side: Some(&[1, 2]),
                ..problem
            },
            witness,
            limits
        ),
        Err(Error::InvalidWitness)
    ));
    let not_null = [rational(-1, 1), rational(1, 1)];
    assert!(matches!(
        verify_linear_algebra_certificate(
            problem,
            Witness {
                coefficients: Coefficients::Rational(&not_null),
                ..witness
            },
            limits
        ),
        Err(Error::InvalidWitness)
    ));

    let only_even = matrix(1, 1, &[2]);
    let y = [1];
    let prime = Problem {
        matrix: (&only_even).into(),
        right_hand_side: Some(&[1]),
        field: Field::Prime(PrimeField::new(2).unwrap()),
    };
    check(
        prime,
        Witness {
            claim: Claim::Inconsistency,
            coefficients: Coefficients::Prime(&y),
        },
    );
}

#[test]
fn large_prime_exact_residues_and_their_canonical_domain() {
    let p = PrimeField::new(18_446_744_073_709_551_557).unwrap();
    let a = matrix(1, 1, &[-1]);
    let problem = Problem {
        matrix: (&a).into(),
        right_hand_side: Some(&[1]),
        field: Field::Prime(p),
    };
    let candidate = [p.modulus() - 1];
    check(
        problem,
        Witness {
            claim: Claim::Solution,
            coefficients: Coefficients::Prime(&candidate),
        },
    );
    check(
        Problem {
            right_hand_side: None,
            ..problem
        },
        Witness {
            claim: Claim::Inverse,
            coefficients: Coefficients::Prime(&candidate),
        },
    );
    assert!(matches!(
        verify_linear_algebra_certificate(
            problem,
            Witness {
                claim: Claim::Solution,
                coefficients: Coefficients::Prime(&[p.modulus()])
            },
            Limits::default()
        ),
        Err(Error::NoncanonicalResidue { offset: 0 })
    ));
    let text = format!(
        "tensor-geometry-linear-algebra 1 field prime {} matrix 1 1 1 0 -1 right-hand-side present 1 1 solution 1 {}",
        p.modulus(),
        p.modulus()
    );
    assert!(matches!(
        decode_linear_algebra_certificate(problem, &text, InterchangeLimits::default()),
        Err(Error::NoncanonicalResidue { offset: 0 })
    ));
}

#[test]
fn rational_overflow_is_an_error_not_an_invalid_or_rounded_claim() {
    let a = matrix(1, 1, &[2]);
    let problem = Problem {
        matrix: (&a).into(),
        right_hand_side: Some(&[0]),
        field: Field::Rational,
    };
    let values = [rational(i128::MAX, 1)];
    let witness = Witness {
        claim: Claim::Solution,
        coefficients: Coefficients::Rational(&values),
    };
    let limits = InterchangeLimits::default();
    let text = encode_linear_algebra_certificate(problem, witness, limits).unwrap();
    assert!(matches!(
        replay_linear_algebra_certificate(problem, &text, limits),
        Err(Error::Explicit(StorageError::ArithmeticOverflow))
    ));
    let minimum = rational(i128::MIN, 1);
    assert_eq!(minimum.numerator(), i128::MIN);
    assert_eq!(LinearValue::from_ratio(2, 4), Some(rational(1, 2)));
    assert!(LinearValue::from_ratio(1, -1).is_none());
}

#[test]
fn bindings_reject_matrix_rhs_field_and_version_changes_even_when_residues_match() {
    let limits = InterchangeLimits::default();
    let a = matrix(2, 2, &[2, 0, 0, 3]);
    let problem = Problem {
        matrix: (&a).into(),
        right_hand_side: Some(&[1, 2]),
        field: Field::Rational,
    };
    for altered in [
        EXTERNAL.replace("matrix 2 2", "matrix 1 4"),
        EXTERNAL.replace("2 0 2 3 3", "2 0 5 3 3"),
        EXTERNAL.replace("2 0 2 3 3", "2 0 2 2 3"),
        EXTERNAL.replace("present 2 1 2", "present 2 1 3"),
        EXTERNAL.replace("field rational", "field prime 3"),
    ] {
        assert_ne!(altered, EXTERNAL);
        assert!(matches!(
            replay_linear_algebra_certificate(problem, &altered, limits),
            Err(Error::ProblemMismatch)
        ));
    }
    assert!(matches!(
        decode_linear_algebra_certificate(problem, "tensor-geometry-linear-algebra 2", limits),
        Err(Error::UnsupportedVersion(2))
    ));
    for wrong in [
        "Tensor-geometry-linear-algebra 1",
        "tensor-geometry-placement 1",
    ] {
        assert!(matches!(
            decode_linear_algebra_certificate(problem, wrong, limits),
            Err(Error::Malformed { token: 0 })
        ));
    }

    let p = PrimeField::new(3).unwrap();
    let modular = Problem {
        right_hand_side: Some(&[1, 0]),
        field: Field::Prime(p),
        ..problem
    };
    let proof = Witness {
        claim: Claim::Solution,
        coefficients: Coefficients::Prime(&[2, 0]),
    };
    check(modular, proof);
    let text = encode_linear_algebra_certificate(modular, proof, limits).unwrap();
    let same_residues = matrix(2, 2, &[5, 0, 0, 3]);
    assert!(matches!(
        decode_linear_algebra_certificate(
            Problem {
                matrix: (&same_residues).into(),
                ..modular
            },
            &text,
            limits
        ),
        Err(Error::ProblemMismatch)
    ));
}

#[test]
fn text_counts_canonicality_and_work_are_bounded() {
    let limits = InterchangeLimits::default();
    let a = matrix(2, 2, &[2, 0, 0, 3]);
    let problem = Problem {
        matrix: (&a).into(),
        right_hand_side: Some(&[1, 2]),
        field: Field::Rational,
    };
    for bad in [
        EXTERNAL.replace("solution 2 1 2 2 3", "solution 2 01 2 2 3"),
        EXTERNAL.replace("solution 2 1 2 2 3", "solution 2 2 4 2 3"),
        EXTERNAL.replace("solution 2 1 2 2 3", "solution 2 1 -2 2 3"),
        EXTERNAL.replace("solution 2 1 2 2 3", "solution 2 1 0 2 3"),
        EXTERNAL.replace("solution 2 1 2 2 3", "rank 2 1 2 2 3"),
        format!("{EXTERNAL} rank 2"),
        EXTERNAL[..EXTERNAL.len() - 3].to_owned(),
    ] {
        assert!(matches!(
            decode_linear_algebra_certificate(problem, &bad, limits),
            Err(Error::Malformed { .. })
        ));
    }
    let count = EXTERNAL.replace("solution 2", "solution 1000000000");
    assert!(matches!(
        decode_linear_algebra_certificate(problem, &count, limits),
        Err(Error::WitnessShape)
    ));
    for (caps, resource) in [
        (
            InterchangeLimits {
                max_text_bytes: EXTERNAL.len() - 1,
                ..limits
            },
            Text::Bytes,
        ),
        (
            InterchangeLimits {
                max_tokens: 4,
                ..limits
            },
            Text::Tokens,
        ),
        (
            InterchangeLimits {
                max_token_bytes: 8,
                ..limits
            },
            Text::TokenBytes,
        ),
    ] {
        assert!(
            matches!(decode_linear_algebra_certificate(problem, EXTERNAL, caps), Err(Error::TextLimitExceeded(r)) if r == resource)
        );
    }
    for (exact, resource) in [
        (
            Limits {
                max_entries: 1,
                ..limits.exact
            },
            Resource::Entries,
        ),
        (
            Limits {
                max_bytes: 0,
                ..limits.exact
            },
            Resource::Bytes,
        ),
        (
            Limits {
                max_work: 0,
                ..limits.exact
            },
            Resource::Work,
        ),
    ] {
        let limited = InterchangeLimits { exact, ..limits };
        assert!(matches!(
            replay_linear_algebra_certificate(problem, EXTERNAL, limited),
            Err(Error::Explicit(StorageError::LimitExceeded(r))) if r == resource
        ));
    }
}

#[test]
fn seeded_integer_oracle_and_sparse_verification_without_dense_scratch() {
    let mut state = 0xff0a9c509d55ef79_u64;
    let mut next = |limit: u64| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (state >> 32) % limit
    };
    for _ in 0..96 {
        let rows = 1 + next(4) as usize;
        let cols = 1 + next(4) as usize;
        let prime = [2, 3, 5, 17][next(4) as usize];
        let field = PrimeField::new(prime).unwrap();
        let den = 2 + next(6) as i64;
        let data: Vec<_> = (0..rows * cols).map(|_| next(11) as i64 - 5).collect();
        let x: Vec<_> = (0..cols).map(|_| next(17) as i64 - 8).collect();
        let b: Vec<i64> = data
            .chunks_exact(cols)
            .map(|row| row.iter().zip(&x).map(|(&a, &b)| a * b).sum())
            .collect();
        let v: Vec<_> = x
            .iter()
            .map(|&x| x.rem_euclid(prime as i64) as u64)
            .collect();
        let a = matrix(rows, cols, &data);
        check(
            Problem {
                matrix: (&a).into(),
                right_hand_side: Some(&b),
                field: Field::Prime(field),
            },
            Witness {
                claim: Claim::Solution,
                coefficients: Coefficients::Prime(&v),
            },
        );
        let scaled: Vec<_> = data.iter().map(|a| a * den).collect();
        let a = matrix(rows, cols, &scaled);
        let v: Vec<_> = x
            .iter()
            .map(|&x| rational(i128::from(x), i128::from(den)))
            .collect();
        check(
            Problem {
                matrix: (&a).into(),
                right_hand_side: Some(&b),
                field: Field::Rational,
            },
            Witness {
                claim: Claim::Solution,
                coefficients: Coefficients::Rational(&v),
            },
        );
    }

    let exact = Limits::default();
    let sparse = SparseTensor::new(&[512, 512], &[([511, 510], 9)], exact)
        .unwrap()
        .flatten(&[true, false], exact)
        .unwrap();
    let mut x = [rational(0, 1); 512];
    x[510] = rational(2, 3);
    let mut b = [0; 512];
    b[511] = 6;
    let tight = Limits {
        max_entries: 512,
        max_work: 1100,
        ..exact
    };
    assert_eq!(
        verify_linear_algebra_certificate(
            Problem {
                matrix: (&sparse).into(),
                right_hand_side: Some(&b),
                field: Field::Rational
            },
            Witness {
                claim: Claim::Solution,
                coefficients: Coefficients::Rational(&x)
            },
            tight,
        )
        .unwrap()
        .claim(),
        Claim::Solution
    );
}

#[test]
fn encoding_and_decoding_enforce_exact_allocation_boundaries() {
    const ONE_BY_ONE: &str = concat!(
        "tensor-geometry-linear-algebra 1 field rational matrix 1 1 1 0 1 ",
        "right-hand-side present 1 1 solution 1 1 1\n",
    );
    let a = matrix(1, 1, &[1]);
    let problem = Problem {
        matrix: (&a).into(),
        right_hand_side: Some(&[1]),
        field: Field::Rational,
    };
    let values = [rational(1, 1)];
    let witness = Witness {
        claim: Claim::Solution,
        coefficients: Coefficients::Rational(&values),
    };
    let with_bytes = |max_bytes| InterchangeLimits {
        max_text_bytes: ONE_BY_ONE.len(),
        exact: Limits {
            max_bytes,
            ..Limits::default()
        },
        ..InterchangeLimits::default()
    };
    for maximum in [0, ONE_BY_ONE.len() - 1] {
        assert!(matches!(
            encode_linear_algebra_certificate(problem, witness, with_bytes(maximum)),
            Err(Error::Explicit(StorageError::LimitExceeded(
                Resource::Bytes
            )))
        ));
    }
    let encoded =
        encode_linear_algebra_certificate(problem, witness, with_bytes(ONE_BY_ONE.len())).unwrap();
    assert_eq!(encoded, ONE_BY_ONE);
    let text_limited = InterchangeLimits {
        max_text_bytes: ONE_BY_ONE.len() - 1,
        ..with_bytes(ONE_BY_ONE.len())
    };
    assert!(matches!(
        encode_linear_algebra_certificate(problem, witness, text_limited),
        Err(Error::TextLimitExceeded(Text::Bytes))
    ));

    let rational_bytes = std::mem::size_of::<LinearValue>();
    for maximum in [0, rational_bytes - 1] {
        assert!(matches!(
            decode_linear_algebra_certificate(problem, &encoded, with_bytes(maximum)),
            Err(Error::Explicit(StorageError::LimitExceeded(
                Resource::Bytes
            )))
        ));
    }
    assert!(
        decode_linear_algebra_certificate(problem, &encoded, with_bytes(rational_bytes)).is_ok()
    );
    assert_eq!(
        replay_linear_algebra_certificate(problem, &encoded, with_bytes(rational_bytes))
            .unwrap()
            .claim(),
        Claim::Solution
    );

    let prime = Problem {
        field: Field::Prime(PrimeField::new(2).unwrap()),
        ..problem
    };
    let prime_witness = Witness {
        coefficients: Coefficients::Prime(&[1]),
        ..witness
    };
    let prime_text =
        encode_linear_algebra_certificate(prime, prime_witness, InterchangeLimits::default())
            .unwrap();
    let residue_bytes = std::mem::size_of::<u64>();
    assert!(matches!(
        decode_linear_algebra_certificate(prime, &prime_text, with_bytes(residue_bytes - 1)),
        Err(Error::Explicit(StorageError::LimitExceeded(
            Resource::Bytes
        )))
    ));
    assert!(
        decode_linear_algebra_certificate(prime, &prime_text, with_bytes(residue_bytes)).is_ok()
    );
}

#[test]
fn released_linear_algebra_texts_bind_and_replay_all_three_claims() {
    const SOLUTION: &str =
        include_str!("fixtures/certificate-interchange/linear-algebra-solution-0.11.0.txt");
    const INVERSE: &str =
        include_str!("fixtures/certificate-interchange/linear-algebra-inverse-0.11.0.txt");
    const INCONSISTENCY: &str =
        include_str!("fixtures/certificate-interchange/linear-algebra-inconsistency-0.11.0.txt");
    let default = InterchangeLimits::default();
    for (text, entries, rhs, field, claim, (old, bad)) in [
        (
            SOLUTION,
            [2, 0, 0, 3],
            Some(&[1, 2][..]),
            Field::Rational,
            Claim::Solution,
            ("solution 2 1 2 2 3", "solution 2 1 2 1 3"),
        ),
        (
            INVERSE,
            [2, 1, -1, 2],
            None,
            Field::Rational,
            Claim::Inverse,
            ("inverse 4 2 5 -1 5 1 5 2 5", "inverse 4 2 5 -1 5 1 5 1 5"),
        ),
        (
            INCONSISTENCY,
            [1, 2, -1, -2],
            Some(&[2, 2][..]),
            Field::Prime(PrimeField::new(5).unwrap()),
            Claim::Inconsistency,
            ("inconsistency 2 1 1", "inconsistency 2 1 0"),
        ),
    ] {
        let a = matrix(2, 2, &entries);
        let problem = Problem {
            matrix: (&a).into(),
            right_hand_side: rhs,
            field,
        };
        let limits = InterchangeLimits {
            max_text_bytes: text.len(),
            ..default
        };
        assert_eq!(
            replay_linear_algebra_certificate(problem, text, limits)
                .unwrap()
                .claim(),
            claim
        );
        let decoded = decode_linear_algebra_certificate(problem, text, limits).unwrap();
        assert_eq!(
            encode_linear_algebra_certificate(problem, decoded.witness(), limits).unwrap(),
            text.replace("\r\n", "\n")
        );
        assert!(matches!(
            replay_linear_algebra_certificate(
                problem,
                text,
                InterchangeLimits {
                    max_text_bytes: text.len() - 1,
                    ..default
                }
            ),
            Err(Error::TextLimitExceeded(Text::Bytes))
        ));
        assert!(matches!(
            replay_linear_algebra_certificate(
                problem,
                &text.replacen(" 1 field", " 2 field", 1),
                default
            ),
            Err(Error::UnsupportedVersion(2))
        ));
        let changed = text.replacen(old, bad, 1);
        assert_ne!(changed, text);
        assert!(decode_linear_algebra_certificate(problem, &changed, default).is_ok());
        assert!(matches!(
            replay_linear_algebra_certificate(problem, &changed, default),
            Err(Error::InvalidWitness)
        ));
    }
    let a = matrix(2, 2, &[1, 2, -1, -2]);
    let problem = Problem {
        matrix: (&a).into(),
        right_hand_side: Some(&[2, 2]),
        field: Field::Prime(PrimeField::new(5).unwrap()),
    };
    for changed in [
        INCONSISTENCY.replacen("field prime 5", "field prime 7", 1),
        // Replacing -2 by 3 does not change arithmetic in F5, but changes
        // the problem's exact signed matrix, so binding must still fail.
        INCONSISTENCY.replacen("3 -2", "3 3", 1),
        INCONSISTENCY.replacen("present 2 2 2", "present 2 2 3", 1),
    ] {
        assert_ne!(changed, INCONSISTENCY);
        assert!(matches!(
            replay_linear_algebra_certificate(problem, &changed, default),
            Err(Error::ProblemMismatch)
        ));
    }
}
