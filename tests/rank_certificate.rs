use tensor_geometry::explicit::rank_certificate::{
    LowerRankWitness, RankCertificate, RankCertificateAxis, RankCertificateComponent,
    RankCertificateError, RankCertificateField, RankCertificateMatrix, RankMinor, UpperRankWitness,
    verify_rank_certificate,
};
use tensor_geometry::explicit::{
    DenseMatrix, DenseTensor, Error, Limits, PrimeField, Resource, SparseMatrix, SparseTensor,
};

const RATIONAL: RankCertificateField = RankCertificateField::Rational;

fn dense(values: &[i64], rows: usize, columns: usize) -> DenseMatrix {
    let limits = Limits::default();
    DenseTensor::new(&[rows, columns], values, limits)
        .unwrap()
        .flatten(&[true, false], limits)
        .unwrap()
}

fn sparse(values: &[i64], rows: usize, columns: usize) -> SparseMatrix {
    let limits = Limits::default();
    let entries: Vec<_> = values
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| (v != 0).then_some(([i / columns, i % columns], v)))
        .collect();
    SparseTensor::new(&[rows, columns], &entries, limits)
        .unwrap()
        .flatten(&[true, false], limits)
        .unwrap()
}

fn determinant(rows: &[Vec<i128>]) -> i128 {
    // Independent small Leibniz oracle by expansion of the first row.
    match rows.len() {
        0 => 1,
        1 => rows[0][0],
        n => (0..n)
            .map(|column| {
                let smaller: Vec<Vec<i128>> = rows[1..]
                    .iter()
                    .map(|r| {
                        r.iter()
                            .enumerate()
                            .filter_map(|(j, &v)| (j != column).then_some(v))
                            .collect()
                    })
                    .collect();
                let sign = if column % 2 == 0 { 1 } else { -1 };
                sign * rows[0][column] * determinant(&smaller)
            })
            .sum(),
    }
}

fn indices(mask: usize, length: usize) -> Vec<usize> {
    (0..length).filter(|i| mask & (1 << i) != 0).collect()
}

fn minor_matrix(values: &[i64], columns: usize, rows: &[usize], cols: &[usize]) -> Vec<Vec<i128>> {
    rows.iter()
        .map(|&i| {
            cols.iter()
                .map(|&j| i128::from(values[i * columns + j]))
                .collect()
        })
        .collect()
}

fn maximum_minor(
    values: &[i64],
    rows: usize,
    columns: usize,
    prime: Option<i128>,
) -> (Vec<usize>, Vec<usize>, i128) {
    for rank in (1..=rows.min(columns)).rev() {
        for row_mask in 1usize..(1 << rows) {
            if row_mask.count_ones() as usize != rank {
                continue;
            }
            let selected_rows = indices(row_mask, rows);
            for column_mask in 1usize..(1 << columns) {
                if column_mask.count_ones() as usize != rank {
                    continue;
                }
                let selected_columns = indices(column_mask, columns);
                let det = determinant(&minor_matrix(
                    values,
                    columns,
                    &selected_rows,
                    &selected_columns,
                ));
                if prime.map_or(det, |modulus| det.rem_euclid(modulus)) != 0 {
                    return (selected_rows, selected_columns, det);
                }
            }
        }
    }
    (Vec::new(), Vec::new(), 1)
}

fn cramer_numerators(
    values: &[i64],
    columns: usize,
    rows: &[usize],
    selected_columns: &[usize],
) -> Vec<i128> {
    let mut result = Vec::new();
    for replaced in 0..selected_columns.len() {
        for column in 0..columns {
            let mut selected = selected_columns.to_vec();
            selected[replaced] = column;
            result.push(determinant(&minor_matrix(values, columns, rows, &selected)));
        }
    }
    result
}

fn verify_oracle_case(values: &[i64], rows: usize, columns: usize) {
    let dense = dense(values, rows, columns);
    let sparse = sparse(values, rows, columns);
    for prime in [None, Some(2), Some(3), Some(5)] {
        let limits = Limits::default();
        let (selected_rows, selected_columns, det) = maximum_minor(values, rows, columns, prime);
        let rank = selected_rows.len();
        let lower = LowerRankWitness::Minor(RankMinor {
            rows: &selected_rows,
            columns: &selected_columns,
        });
        let mut numerators = cramer_numerators(values, columns, &selected_rows, &selected_columns);
        let mut coefficients = Vec::new();
        let denominators = vec![det.abs(); columns];
        let field = prime.map_or(RATIONAL, |p| {
            RankCertificateField::Prime(PrimeField::new(p as u64).unwrap())
        });
        let upper = match prime {
            _ if rank == 0 => UpperRankWitness::Zero,
            None => {
                for n in &mut numerators {
                    *n *= det.signum();
                }
                UpperRankWitness::RationalColumnSpan {
                    basis_columns: &selected_columns,
                    numerators: &numerators,
                    denominators: &denominators,
                }
            }
            Some(modulus) => {
                // Invert the small oracle denominator by enumerating the field;
                // do not reuse the prime backend or its elimination routine.
                let inverse = (1..modulus)
                    .find(|&v| (v * det).rem_euclid(modulus) == 1)
                    .unwrap();
                coefficients.extend(
                    numerators
                        .iter()
                        .map(|&n| (n * inverse).rem_euclid(modulus) as u64),
                );
                UpperRankWitness::PrimeColumnSpan {
                    basis_columns: &selected_columns,
                    coefficients: &coefficients,
                }
            }
        };
        // Independently check the full product from the oracle witnesses.
        for i in 0..rows {
            for j in 0..columns {
                let expected = i128::from(values[i * columns + j]);
                match upper {
                    UpperRankWitness::Zero => {
                        assert_eq!(prime.map_or(expected, |p| expected.rem_euclid(p)), 0)
                    }
                    UpperRankWitness::RationalColumnSpan { .. } => {
                        let lhs: i128 = selected_columns
                            .iter()
                            .enumerate()
                            .map(|(k, &col)| {
                                i128::from(values[i * columns + col]) * numerators[k * columns + j]
                            })
                            .sum();
                        assert_eq!(lhs, denominators[j] * expected);
                    }
                    UpperRankWitness::PrimeColumnSpan { .. } => {
                        let p = prime.unwrap();
                        let lhs: i128 = selected_columns
                            .iter()
                            .enumerate()
                            .map(|(k, &col)| {
                                i128::from(values[i * columns + col])
                                    * i128::from(coefficients[k * columns + j])
                            })
                            .sum();
                        assert_eq!(lhs.rem_euclid(p), expected.rem_euclid(p));
                    }
                }
            }
        }
        let certificate = RankCertificate {
            lower: Some(lower),
            upper: Some(upper),
        };
        for trusted in [(&dense).into(), (&sparse).into()] {
            let verified = verify_rank_certificate(trusted, field, certificate, limits).unwrap();
            assert_eq!(
                verified.exact_rank(),
                Some(rank),
                "values={values:?}, prime={prime:?}"
            );
            assert_eq!(
                (verified.lower(), verified.upper(), verified.field()),
                (rank, rank, field)
            );
        }
    }
}

#[test]
fn exhaustive_signed_rectangles_match_independent_minor_and_product_oracles() {
    // All 3×2 matrices with entries -1/0/1, in four fields and both stores.
    let mut values = [0; 6];
    for mut code in 0..729 {
        for value in &mut values {
            *value = code % 3 - 1;
            code /= 3;
        }
        verify_oracle_case(&values, 3, 2);
    }
    // Additional 4×4 inputs include higher-rank minors and row swaps.
    let mut seed = 0xb47c_6530u32;
    let mut values = [0; 16];
    for _ in 0..80 {
        for value in &mut values {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *value = i64::from((seed >> 17) % 7) - 3;
        }
        verify_oracle_case(&values, 4, 4);
    }
}

#[test]
fn rational_modular_lower_never_proves_a_modular_upper_for_rationals() {
    let limits = Limits::default();
    let five = PrimeField::new(5).unwrap();
    let a = dense(&[5, 0, 0, 2], 2, 2);
    let modular = LowerRankWitness::RationalModularMinor {
        minor: RankMinor {
            rows: &[1],
            columns: &[1],
        },
        field: five,
    };
    let rational = verify_rank_certificate(
        (&a).into(),
        RATIONAL,
        RankCertificate {
            lower: Some(modular),
            upper: None,
        },
        limits,
    )
    .unwrap();
    assert_eq!(
        (rational.lower(), rational.upper(), rational.exact_rank()),
        (1, 2, None)
    );

    let full = RankMinor {
        rows: &[0, 1],
        columns: &[0, 1],
    };
    let exact = verify_rank_certificate(
        (&a).into(),
        RATIONAL,
        RankCertificate {
            lower: Some(LowerRankWitness::Minor(full)),
            upper: None,
        },
        limits,
    )
    .unwrap();
    assert_eq!(exact.exact_rank(), Some(2));
    assert_eq!(
        verify_rank_certificate(
            (&a).into(),
            RATIONAL,
            RankCertificate {
                lower: Some(LowerRankWitness::RationalModularMinor {
                    minor: full,
                    field: five
                }),
                upper: None
            },
            limits,
        ),
        Err(RankCertificateError::SingularMinor),
    );

    let prime = RankCertificateField::Prime(five);
    let field_proof = RankCertificate {
        lower: Some(LowerRankWitness::Minor(RankMinor {
            rows: &[1],
            columns: &[1],
        })),
        upper: Some(UpperRankWitness::PrimeColumnSpan {
            basis_columns: &[1],
            coefficients: &[0, 1],
        }),
    };
    assert_eq!(
        verify_rank_certificate((&a).into(), prime, field_proof, limits)
            .unwrap()
            .exact_rank(),
        Some(1)
    );
    assert_eq!(
        verify_rank_certificate((&a).into(), RATIONAL, field_proof, limits),
        Err(RankCertificateError::WitnessFieldMismatch)
    );
    assert_eq!(
        verify_rank_certificate(
            (&a).into(),
            prime,
            RankCertificate {
                lower: Some(modular),
                upper: None
            },
            limits,
        ),
        Err(RankCertificateError::WitnessFieldMismatch)
    );
}

#[test]
fn sparse_implicit_zeros_and_trusted_matrix_mutations_are_rechecked() {
    let a = sparse(&[2, 1, 0, 4, 2, 0], 2, 3);
    let changed = sparse(&[2, 1, 0, 4, 2, 1], 2, 3);
    let limits = Limits::default();
    let lower = LowerRankWitness::Minor(RankMinor {
        rows: &[0],
        columns: &[0],
    });
    let upper = UpperRankWitness::RationalColumnSpan {
        basis_columns: &[0],
        numerators: &[1, 1, 0],
        denominators: &[1, 2, 1],
    };
    let good = RankCertificate {
        lower: Some(lower),
        upper: Some(upper),
    };
    assert_eq!(
        verify_rank_certificate((&a).into(), RATIONAL, good, limits)
            .unwrap()
            .exact_rank(),
        Some(1)
    );
    assert_eq!(
        verify_rank_certificate((&changed).into(), RATIONAL, good, limits),
        Err(RankCertificateError::EntryMismatch { row: 1, column: 2 })
    );
    let bogus = RankCertificate {
        lower: Some(lower),
        upper: Some(UpperRankWitness::RationalColumnSpan {
            basis_columns: &[0],
            numerators: &[1, 1, 1],
            denominators: &[1, 2, 1],
        }),
    };
    assert_eq!(
        verify_rank_certificate((&a).into(), RATIONAL, bogus, limits),
        Err(RankCertificateError::EntryMismatch { row: 0, column: 2 })
    );
    let rank_one_upper_alone = verify_rank_certificate(
        (&a).into(),
        RATIONAL,
        RankCertificate {
            lower: None,
            upper: Some(upper),
        },
        limits,
    )
    .unwrap();
    assert_eq!(
        (
            rank_one_upper_alone.lower(),
            rank_one_upper_alone.upper(),
            rank_one_upper_alone.exact_rank()
        ),
        (0, 1, None)
    );
}

#[test]
fn empty_and_zero_rank_are_distinct_from_an_omitted_witness() {
    let limits = Limits::default();
    for (rows, columns) in [(0, 0), (0, usize::MAX), (usize::MAX, 0)] {
        let empty = RankCertificateMatrix::Empty { rows, columns };
        let report =
            verify_rank_certificate(empty, RATIONAL, RankCertificate::default(), limits).unwrap();
        assert_eq!(report.exact_rank(), Some(0));
        assert_eq!((report.work_units(), report.requested_bytes()), (0, 0));
    }
    assert_eq!(
        verify_rank_certificate(
            RankCertificateMatrix::Empty {
                rows: 1,
                columns: 1
            },
            RATIONAL,
            RankCertificate::default(),
            limits
        ),
        Err(RankCertificateError::InvalidEmptyShape)
    );
    let zero = dense(&[0; 6], 2, 3);
    let proof = RankCertificate {
        lower: Some(LowerRankWitness::Minor(RankMinor {
            rows: &[],
            columns: &[],
        })),
        upper: Some(UpperRankWitness::Zero),
    };
    assert_eq!(
        verify_rank_certificate((&zero).into(), RATIONAL, proof, limits)
            .unwrap()
            .exact_rank(),
        Some(0)
    );
    assert_eq!(
        verify_rank_certificate((&zero).into(), RATIONAL, RankCertificate::default(), limits)
            .unwrap()
            .exact_rank(),
        None
    );

    let tall = 1usize << (usize::BITS / 2 - 1);
    let sparse = SparseTensor::new(&[tall, 2], &[([tall - 1, 1], 5)], limits)
        .unwrap()
        .flatten(&[true, false], limits)
        .unwrap();
    let tight = Limits {
        max_work: 500,
        max_entries: 3,
        max_bytes: 0,
        ..limits
    };
    let five = PrimeField::new(5).unwrap();
    let reduced_zero = verify_rank_certificate(
        (&sparse).into(),
        RankCertificateField::Prime(five),
        proof,
        tight,
    )
    .unwrap();
    assert_eq!(reduced_zero.exact_rank(), Some(0));
    assert_eq!(reduced_zero.requested_bytes(), 0);
    assert_eq!(
        verify_rank_certificate((&sparse).into(), RATIONAL, proof, tight),
        Err(RankCertificateError::EntryMismatch {
            row: tall - 1,
            column: 1
        })
    );
    let tall_span = RankCertificate {
        lower: None,
        upper: Some(UpperRankWitness::RationalColumnSpan {
            basis_columns: &[1],
            numerators: &[0, 1],
            denominators: &[1, 1],
        }),
    };
    assert_eq!(
        verify_rank_certificate((&sparse).into(), RATIONAL, tall_span, tight),
        Err(RankCertificateError::Explicit(Error::LimitExceeded(
            Resource::Work
        )))
    );
}

#[test]
fn invalid_selections_shapes_coefficients_or_overflow_never_return_bounds() {
    let a = dense(&[2, 2, 6, 6], 2, 2);
    let lim = Limits::default();
    let bad_minors = [
        (
            RankMinor {
                rows: &[0, 0],
                columns: &[0, 1],
            },
            RankCertificateError::InvalidSelection {
                axis: RankCertificateAxis::Row,
                position: 1,
                index: 0,
            },
        ),
        (
            RankMinor {
                rows: &[0],
                columns: &[2],
            },
            RankCertificateError::InvalidSelection {
                axis: RankCertificateAxis::Column,
                position: 0,
                index: 2,
            },
        ),
        (
            RankMinor {
                rows: &[0, 1],
                columns: &[0],
            },
            RankCertificateError::WitnessLength {
                component: RankCertificateComponent::MinorColumns,
                expected: 2,
                actual: 1,
            },
        ),
        (
            RankMinor {
                rows: &[0, 1],
                columns: &[0, 1],
            },
            RankCertificateError::SingularMinor,
        ),
    ];
    for (minor, error) in bad_minors {
        let cert = RankCertificate {
            lower: Some(LowerRankWitness::Minor(minor)),
            upper: None,
        };
        assert_eq!(
            verify_rank_certificate((&a).into(), RATIONAL, cert, lim),
            Err(error)
        );
    }
    for (upper, error) in [
        (
            UpperRankWitness::RationalColumnSpan {
                basis_columns: &[0],
                numerators: &[1],
                denominators: &[1, 1],
            },
            RankCertificateError::WitnessLength {
                component: RankCertificateComponent::Numerators,
                expected: 2,
                actual: 1,
            },
        ),
        (
            UpperRankWitness::RationalColumnSpan {
                basis_columns: &[0],
                numerators: &[1, 1],
                denominators: &[1, 0],
            },
            RankCertificateError::InvalidDenominator { column: 1 },
        ),
        (
            UpperRankWitness::RationalColumnSpan {
                basis_columns: &[0],
                numerators: &[i128::MAX; 2],
                denominators: &[i128::MAX; 2],
            },
            RankCertificateError::Explicit(Error::ArithmeticOverflow),
        ),
        (
            UpperRankWitness::RationalColumnSpan {
                basis_columns: &[1, 0],
                numerators: &[1; 4],
                denominators: &[1, 1],
            },
            RankCertificateError::InvalidSelection {
                axis: RankCertificateAxis::Column,
                position: 1,
                index: 0,
            },
        ),
    ] {
        let cert = RankCertificate {
            lower: None,
            upper: Some(upper),
        };
        assert_eq!(
            verify_rank_certificate((&a).into(), RATIONAL, cert, lim),
            Err(error)
        );
    }
    let prime = PrimeField::new(5).unwrap();
    let residue_outside_field = RankCertificate {
        lower: None,
        upper: Some(UpperRankWitness::PrimeColumnSpan {
            basis_columns: &[0],
            coefficients: &[1, 5],
        }),
    };
    assert_eq!(
        verify_rank_certificate(
            (&a).into(),
            RankCertificateField::Prime(prime),
            residue_outside_field,
            lim
        ),
        Err(RankCertificateError::InvalidResidue { index: 1 })
    );
}

#[test]
fn one_budget_covers_both_witnesses_and_large_primes_stay_exact() {
    let a = dense(&[0, 2, 1, 1, 1, 1], 2, 3);
    let large = PrimeField::new(18_446_744_073_709_551_557).unwrap();
    let field = RankCertificateField::Prime(large);
    let half = large.modulus().div_ceil(2);
    let coefficients = [1, 0, half, 0, 1, half];
    let cert = RankCertificate {
        lower: Some(LowerRankWitness::Minor(RankMinor {
            rows: &[0, 1],
            columns: &[0, 1],
        })),
        upper: Some(UpperRankWitness::PrimeColumnSpan {
            basis_columns: &[0, 1],
            coefficients: &coefficients,
        }),
    };
    let limit = Limits::default();
    let negative = dense(&[-1, 1, 0, 0], 2, 2);
    let extreme_coefficients = [1, large.modulus() - 1];
    let extreme = RankCertificate {
        lower: Some(LowerRankWitness::Minor(RankMinor {
            rows: &[0],
            columns: &[0],
        })),
        upper: Some(UpperRankWitness::PrimeColumnSpan {
            basis_columns: &[0],
            coefficients: &extreme_coefficients,
        }),
    };
    assert_eq!(
        verify_rank_certificate((&negative).into(), field, extreme, limit)
            .unwrap()
            .exact_rank(),
        Some(1)
    );
    let report = verify_rank_certificate((&a).into(), field, cert, limit).unwrap();
    assert_eq!(report.exact_rank(), Some(2));
    let exact = Limits {
        max_work: report.work_units(),
        max_bytes: report.requested_bytes(),
        ..limit
    };
    assert_eq!(
        verify_rank_certificate((&a).into(), field, cert, exact).unwrap(),
        report
    );
    assert_eq!(
        verify_rank_certificate(
            (&a).into(),
            field,
            cert,
            Limits {
                max_work: exact.max_work - 1,
                ..exact
            }
        ),
        Err(RankCertificateError::Explicit(Error::LimitExceeded(
            Resource::Work
        )))
    );
    assert_eq!(
        verify_rank_certificate(
            (&a).into(),
            field,
            cert,
            Limits {
                max_bytes: exact.max_bytes - 1,
                ..exact
            }
        ),
        Err(RankCertificateError::Explicit(Error::LimitExceeded(
            Resource::Bytes
        )))
    );
}
