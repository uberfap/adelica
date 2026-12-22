use tensor_geometry::explicit::{
    DenseTensor, Error, Field, Limits, LinearSystem, LinearValue, Resource,
};

fn nonzero(value: i64, modulus: Option<i64>) -> bool {
    modulus.map_or(value != 0, |p| value.rem_euclid(p) != 0)
}

// Independent oracle for rank of a two-row integer matrix, including A|b.
// Rank two iff one 2x2 minor is nonzero in the chosen field.
fn minor_rank(a: [&[i64]; 2], modulus: Option<i64>) -> usize {
    if (0..a[0].len()).any(|i| {
        (i + 1..a[0].len()).any(|j| nonzero(a[0][i] * a[1][j] - a[0][j] * a[1][i], modulus))
    }) {
        2
    } else {
        usize::from(a.into_iter().flatten().any(|&v| nonzero(v, modulus)))
    }
}

fn applies(a: &[i64], x: &[LinearValue], rhs: i64, modulus: Option<i64>) -> bool {
    let denominator: i128 = x.iter().map(|value| value.denominator()).product();
    let numerator: i128 = a
        .iter()
        .zip(x)
        .map(|(&a, x)| i128::from(a) * x.numerator() * (denominator / x.denominator()))
        .sum();
    let difference = numerator - i128::from(rhs) * denominator;
    modulus.map_or(difference == 0, |p| {
        difference.rem_euclid(i128::from(p)) == 0
    })
}

#[test]
fn exhaustive_small_systems_agree_with_minor_rank_and_substitution() {
    let limits = Limits::default();
    for mut code in 0..81 {
        let a = std::array::from_fn::<_, 4, _>(|_| {
            let digit = code % 3 - 1;
            code /= 3;
            digit
        });
        let tensor = DenseTensor::new(&[2, 2], &a, limits).unwrap();
        let dense = tensor.flatten(&[true, false], limits).unwrap();
        let sparse = tensor
            .to_sparse(limits)
            .unwrap()
            .flatten(&[true, false], limits)
            .unwrap();
        let rows = [&a[..2], &a[2..]];
        let fields = [
            (Field::Rational, None),
            (Field::F2, Some(2)),
            (Field::F3, Some(3)),
        ];
        for (field, modulus) in fields {
            let rank = minor_rank(rows, modulus);
            for b0 in -1..=1 {
                for b1 in -1..=1 {
                    let augmented = [[a[0], a[1], b0], [a[2], a[3], b1]];
                    let result = dense.solve(&[b0, b1], field, limits).unwrap();
                    assert_eq!(result, sparse.solve(&[b0, b1], field, limits).unwrap());
                    match result {
                        LinearSystem::Inconsistent { rank: found } => {
                            assert_eq!(found, rank);
                            assert!(minor_rank([&augmented[0], &augmented[1]], modulus) > rank);
                        }
                        LinearSystem::Consistent(solution) => {
                            assert_eq!(minor_rank([&augmented[0], &augmented[1]], modulus), rank);
                            assert_eq!(solution.rank(), rank);
                            assert_eq!(solution.kernel_basis().len(), 2 - rank);
                            for (a, rhs) in rows.into_iter().zip([b0, b1]) {
                                assert!(applies(a, solution.particular(), rhs, modulus));
                            }
                            for (i, v) in solution.kernel_basis().enumerate() {
                                assert!(rows.into_iter().all(|a| applies(a, v, 0, modulus)));
                                for (j, &free) in solution.free_columns().iter().enumerate() {
                                    assert_eq!(v[free].numerator(), i128::from(i == j));
                                    assert_eq!(v[free].denominator(), 1);
                                }
                            }
                            if let Some(p) = modulus {
                                let all_values = solution
                                    .particular()
                                    .iter()
                                    .chain(solution.kernel_basis().flatten());
                                for v in all_values {
                                    assert_eq!(v.denominator(), 1);
                                    assert!((0..i128::from(p)).contains(&v.numerator()));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn rectangular_solution_keeps_reduced_rationals_and_field_dependence() {
    let limits = Limits::default();
    let matrix = DenseTensor::new(&[2, 3], &[2, 1, 1, 0, 2, 0], limits)
        .unwrap()
        .flatten(&[true, false], limits)
        .unwrap();
    let LinearSystem::Consistent(solution) =
        matrix.solve(&[1, 1], Field::Rational, limits).unwrap()
    else {
        panic!("rational system is consistent");
    };
    let pairs = |v: &[LinearValue]| {
        v.iter()
            .map(|v| (v.numerator(), v.denominator()))
            .collect::<Vec<_>>()
    };
    assert_eq!(solution.pivot_columns(), &[0, 1]);
    assert_eq!(solution.free_columns(), &[2]);
    assert_eq!(pairs(solution.particular()), [(1, 4), (1, 2), (0, 1)]);
    assert_eq!(
        pairs(solution.kernel_basis().next().unwrap()),
        [(-1, 2), (0, 1), (1, 1)],
    );
    assert_eq!(
        matrix.solve(&[1, 1], Field::F2, limits).unwrap(),
        LinearSystem::Inconsistent { rank: 1 },
    );
    let homogeneous = matrix.nullspace(Field::Rational, limits).unwrap();
    assert_eq!(pairs(homogeneous.particular()), [(0, 1); 3]);
    assert!(homogeneous.kernel_basis().eq(solution.kernel_basis()));
}

#[test]
fn all_zero_and_overdetermined_systems_terminate() {
    let l = Limits::default();
    let zero = DenseTensor::new(&[1, 4], &[0; 4], l)
        .unwrap()
        .flatten(&[true, false], l)
        .unwrap();
    let kernel = zero.nullspace(Field::F3, l).unwrap();
    assert_eq!(kernel.rank(), 0);
    assert_eq!(kernel.kernel_basis().len(), 4);
    for (i, row) in kernel.kernel_basis().enumerate() {
        for (j, v) in row.iter().enumerate() {
            assert_eq!(v.numerator(), i128::from(i == j));
        }
    }
    assert_eq!(
        zero.solve(&[1], Field::Rational, l).unwrap(),
        LinearSystem::Inconsistent { rank: 0 },
    );
    let tall = DenseTensor::new(&[3, 1], &[0, 2, 4], l)
        .unwrap()
        .flatten(&[true, false], l)
        .unwrap();
    let LinearSystem::Consistent(unique) = tall.solve(&[0, 1, 2], Field::Rational, l).unwrap()
    else {
        panic!("dependent third equation is consistent");
    };
    assert_eq!(unique.rank(), 1);
    assert_eq!(unique.kernel_basis().len(), 0);
    assert_eq!(unique.particular()[0].numerator(), 1);
    assert_eq!(unique.particular()[0].denominator(), 2);
    assert_eq!(
        tall.solve(&[0, 1, 3], Field::Rational, l).unwrap(),
        LinearSystem::Inconsistent { rank: 1 },
    );
}

#[test]
fn shape_arithmetic_scratch_and_output_failures_are_distinct() {
    let l = Limits::default();
    let zero = DenseTensor::new(&[1, 4], &[0; 4], l)
        .unwrap()
        .flatten(&[true, false], l)
        .unwrap();
    assert_eq!(
        zero.solve(&[], Field::Rational, l),
        Err(Error::EntryCountMismatch {
            expected: 1,
            actual: 0,
        }),
    );
    for (limits, resource) in [
        (
            Limits {
                max_entries: 4,
                ..l
            },
            Resource::Entries,
        ),
        (
            Limits {
                max_entries: 5,
                ..l
            },
            Resource::Entries,
        ),
        (Limits { max_bytes: 0, ..l }, Resource::Bytes),
        (Limits { max_work: 0, ..l }, Resource::Work),
    ] {
        assert_eq!(
            zero.nullspace(Field::F2, limits),
            Err(Error::LimitExceeded(resource))
        );
    }

    // A unit upper-triangular matrix with three large superdiagonal
    // coefficients generates M^3 during rational reduction.
    let m = i64::MAX;
    let large = DenseTensor::new(
        &[4, 4],
        &[1, m, 0, 0, 0, 1, m, 0, 0, 0, 1, m, 0, 0, 0, 1],
        l,
    )
    .unwrap()
    .flatten(&[true, false], l)
    .unwrap();
    assert_eq!(
        large.solve(&[0, 0, 0, 1], Field::Rational, l),
        Err(Error::ArithmeticOverflow)
    );
    assert!(matches!(
        large.solve(&[0, 0, 0, 1], Field::F2, l),
        Ok(LinearSystem::Consistent(_))
    ));
}
