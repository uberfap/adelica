//! Independently generated graph cofactor determinants and hostile matrices.
use tensor_geometry::{
    bigint::{BigIntBudget, BigIntError, BigIntLimits},
    explicit::{DenseTensor, Limits, PrimeField, SparseTensor},
    modular_reconstruction::{
        DeterminantReconstructionError as GeneralError, DeterminantReconstructionLimits,
        LaplacianMinorDeterminantError as Error, ReconstructionError,
    },
};

fn fields() -> Vec<PrimeField> {
    [5, 7, 11, 13, 17]
        .into_iter()
        .map(|p| PrimeField::new(p).unwrap())
        .collect()
}
fn budget() -> BigIntBudget {
    BigIntBudget::new(BigIntLimits::default())
}

// Independent tiny determinant expansion.
fn det3(a: &[i64; 9]) -> i64 {
    a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6])
        + a[2] * (a[3] * a[7] - a[4] * a[6])
}

#[test]
fn all_729_small_weighted_laplacian_minors_match_direct_expansion() {
    let l = Limits::default();
    let p = fields();
    let caps = DeterminantReconstructionLimits::default();
    for mut encoding in 0..729 {
        let mut next = || {
            let w = encoding % 3;
            encoding /= 3;
            w as i64
        };
        let (a, b, c, x, y, z) = (next(), next(), next(), next(), next(), next());
        // Three internal edges a,b,c; three edges x,y,z to omitted root.
        let entries = [a + b + x, -a, -b, -a, a + c + y, -c, -b, -c, b + c + z];
        let tensor = DenseTensor::new(&[3, 3], &entries, l).unwrap();
        let dense = tensor.flatten(&[true, false], l).unwrap();
        let sparse = tensor
            .to_sparse(l)
            .unwrap()
            .flatten(&[true, false], l)
            .unwrap();
        let actual = det3(&entries);
        let bound = entries[0] * entries[4] * entries[8];
        assert!((0..=bound).contains(&actual));
        let d = dense
            .determinant_reconstructed_laplacian_minor(&p, caps, &mut budget())
            .unwrap();
        let s = sparse
            .determinant_reconstructed_laplacian_minor(&p, caps, &mut budget())
            .unwrap();
        assert_eq!(d, s);
        assert_eq!(d.determinant().try_to_i128(), Some(i128::from(actual)));
        assert_eq!(d.magnitude_bound().try_to_i128(), Some(i128::from(bound)));
        assert!(
            d.modular()
                .matches_integer(d.determinant(), &mut budget())
                .unwrap()
        );
        let ordinary = dense
            .determinant_reconstructed(&p, caps, &mut budget())
            .unwrap();
        assert_eq!(ordinary.determinant(), d.determinant());
        assert!(d.modular().congruences().len() <= ordinary.modular().congruences().len());
        let combined = d.modular().modulus_product().try_to_i128().unwrap();
        assert!(combined > 2 * i128::from(bound));
        if let Some(last) = d.modular().congruences().last() {
            assert!(combined / i128::from(last.field().modulus()) <= 2 * i128::from(bound));
        }
    }
}

#[test]
fn exhaustive_signed_two_by_two_classification_and_hostile_inputs() {
    let p = fields();
    let l = Limits::default();
    let caps = DeterminantReconstructionLimits::default();
    for a in -2_i64..=2 {
        for b in -2_i64..=2 {
            for c in -2_i64..=2 {
                for d in -2_i64..=2 {
                    let expected = b == c && b <= 0 && a >= -b && d >= -c;
                    let t = DenseTensor::new(&[2, 2], &[a, b, c, d], l).unwrap();
                    let dense = t.flatten(&[true, false], l).unwrap();
                    let sparse = t.to_sparse(l).unwrap().flatten(&[true, false], l).unwrap();
                    let dr =
                        dense.determinant_reconstructed_laplacian_minor(&p, caps, &mut budget());
                    let sr =
                        sparse.determinant_reconstructed_laplacian_minor(&p, caps, &mut budget());
                    assert_eq!(dr.is_ok(), expected, "dense {a} {b} {c} {d}");
                    assert_eq!(sr.is_ok(), expected, "sparse {a} {b} {c} {d}");
                    if expected {
                        let r = dr.unwrap();
                        assert_eq!(r, sr.unwrap());
                        assert_eq!(
                            r.determinant().try_to_i128(),
                            Some(i128::from(a * d - b * c))
                        );
                    }
                }
            }
        }
    }
    let invalid = [
        (
            [1, 1, 1, 1],
            Error::PositiveOffDiagonal { row: 0, column: 1 },
        ),
        ([2, -1, 0, 2], Error::Asymmetric { row: 0, column: 1 }),
        ([-1, 0, 0, 1], Error::NegativeDiagonal { row: 0 }),
        ([1, -2, -2, 3], Error::NegativeRowSum { row: 0 }),
        (
            [i64::MAX, i64::MIN, i64::MIN, i64::MAX],
            Error::NegativeRowSum { row: 0 },
        ),
    ];
    for (a, e) in invalid {
        let t = DenseTensor::new(&[2, 2], &a, l).unwrap();
        let dense = t.flatten(&[true, false], l).unwrap();
        let sparse = t.to_sparse(l).unwrap().flatten(&[true, false], l).unwrap();
        assert_eq!(
            dense.determinant_reconstructed_laplacian_minor(&p, caps, &mut budget()),
            Err(e)
        );
        assert_eq!(
            sparse.determinant_reconstructed_laplacian_minor(&p, caps, &mut budget()),
            Err(e)
        );
    }
    let nonsquare = DenseTensor::new(&[1, 2], &[1, 0], l)
        .unwrap()
        .flatten(&[true, false], l)
        .unwrap();
    assert_eq!(
        nonsquare.determinant_reconstructed_laplacian_minor(&p, caps, &mut budget()),
        Err(Error::Reconstruction(GeneralError::NotSquare {
            rows: 1,
            columns: 2
        }))
    );

    // A zero first row or an implicit missing row must not bypass validation.
    let t = DenseTensor::new(&[3, 3], &[0, 0, 0, 0, 1, 1, 0, 1, 1], l).unwrap();
    let error = Error::PositiveOffDiagonal { row: 1, column: 2 };
    assert_eq!(
        t.flatten(&[true, false], l)
            .unwrap()
            .determinant_reconstructed_laplacian_minor(&[], caps, &mut budget()),
        Err(error)
    );
    assert_eq!(
        t.to_sparse(l)
            .unwrap()
            .flatten(&[true, false], l)
            .unwrap()
            .determinant_reconstructed_laplacian_minor(&[], caps, &mut budget()),
        Err(error)
    );
}

#[test]
fn strict_threshold_prime_caps_and_exact_budget_boundaries() {
    let l = Limits::default();
    let p = fields();
    let caps = DeterminantReconstructionLimits::default();
    let dense = DenseTensor::new(&[2, 2], &[2, -1, -1, 2], l).unwrap();
    let d = dense.flatten(&[true, false], l).unwrap();
    let s = dense
        .to_sparse(l)
        .unwrap()
        .flatten(&[true, false], l)
        .unwrap();
    // Bound is four, determinant is three: modulus five is not sufficient
    // even though the final answer is small. Product 5*7 is sufficient.
    let wrap = |err| Error::Reconstruction(GeneralError::Reconstruction(err));
    assert_eq!(
        d.determinant_reconstructed_laplacian_minor(&p[..1], caps, &mut budget()),
        Err(wrap(ReconstructionError::InsufficientModulus))
    );
    assert_eq!(
        d.determinant_reconstructed_laplacian_minor(&[p[0], p[0]], caps, &mut budget()),
        Err(wrap(ReconstructionError::DuplicatePrime(5)))
    );
    assert_eq!(
        d.determinant_reconstructed_laplacian_minor(
            &p,
            DeterminantReconstructionLimits {
                max_primes: 1,
                ..caps
            },
            &mut budget()
        ),
        Err(wrap(ReconstructionError::CongruenceLimit(1)))
    );
    let excluded = DeterminantReconstructionLimits {
        per_prime: Limits {
            max_entries: 0,
            ..l
        },
        ..caps
    };
    assert!(matches!(
        d.determinant_reconstructed_laplacian_minor(&p, excluded, &mut budget()),
        Err(Error::Reconstruction(GeneralError::Matrix { .. }))
    ));
    for sparse in [false, true] {
        let run = |b: &mut BigIntBudget| {
            if sparse {
                s.determinant_reconstructed_laplacian_minor(&[p[0], p[1], p[1]], caps, b)
            } else {
                d.determinant_reconstructed_laplacian_minor(&[p[0], p[1], p[1]], caps, b)
            }
        };
        let mut b = budget();
        let expected = run(&mut b).unwrap();
        assert_eq!(expected.modular().congruences().len(), 2);
        let exact = BigIntLimits {
            max_work: b.work_used(),
            max_bytes: b.bytes_used(),
            ..b.limits()
        };
        assert_eq!(run(&mut BigIntBudget::new(exact)).unwrap(), expected);
        assert_eq!(
            run(&mut BigIntBudget::new(BigIntLimits {
                max_work: exact.max_work - 1,
                ..exact
            })),
            Err(wrap(ReconstructionError::Arithmetic(
                BigIntError::WorkLimit
            )))
        );
        assert_eq!(
            run(&mut BigIntBudget::new(BigIntLimits {
                max_bytes: exact.max_bytes - 1,
                ..exact
            })),
            Err(wrap(ReconstructionError::Arithmetic(
                BigIntError::ByteLimit
            )))
        );
    }
}

#[test]
fn sparse_validation_of_large_ambient_shape_uses_only_stored_rows() {
    let n = 10_000;
    let l = Limits::default();
    // A validated missing row gives zero without any prime evaluations;
    // a dense 100,000,000-entry scratch matrix would violate the limits.
    let s = SparseTensor::new(&[n, n], &[([n - 1, n - 1], 1)], l)
        .unwrap()
        .flatten(&[true, false], l)
        .unwrap();
    let no_primes = DeterminantReconstructionLimits {
        max_primes: 0,
        per_prime: Limits {
            max_entries: 0,
            ..l
        },
    };
    let mut b = BigIntBudget::new(BigIntLimits {
        max_work: 100,
        max_bytes: 128,
        ..BigIntLimits::default()
    });
    let exact = s
        .determinant_reconstructed_laplacian_minor(&[], no_primes, &mut b)
        .unwrap();
    assert!(exact.determinant().is_zero() && exact.magnitude_bound().is_zero());
    assert!(exact.modular().congruences().is_empty());
    let bad = SparseTensor::new(&[n, n], &[([n - 2, n - 1], -1)], l)
        .unwrap()
        .flatten(&[true, false], l)
        .unwrap();
    assert_eq!(
        bad.determinant_reconstructed_laplacian_minor(&[], no_primes, &mut b),
        Err(Error::Asymmetric {
            row: n - 2,
            column: n - 1
        })
    );
}
