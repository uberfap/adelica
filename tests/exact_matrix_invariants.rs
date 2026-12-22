//! Independent determinant/minor and two-sided identity-product controls.
use std::mem::size_of;

use tensor_geometry::explicit::{
    DenseMatrix, DenseTensor, Error, Field, Limits, LinearValue, MatrixInvariantError,
    MatrixInverse, Resource, SparseMatrix,
};

const FIELDS: [(Field, Option<i128>); 3] = [
    (Field::Rational, None),
    (Field::F2, Some(2)),
    (Field::F3, Some(3)),
];

fn dense(rows: usize, columns: usize, a: &[i64]) -> DenseMatrix {
    let limits = Limits::default();
    DenseTensor::new(&[rows, columns], a, limits)
        .unwrap()
        .flatten(&[true, false], limits)
        .unwrap()
}

fn sparse(rows: usize, columns: usize, a: &[i64]) -> SparseMatrix {
    let limits = Limits::default();
    DenseTensor::new(&[rows, columns], a, limits)
        .unwrap()
        .to_sparse(limits)
        .unwrap()
        .flatten(&[true, false], limits)
        .unwrap()
}

// Laplace expansion enumerates exactly the signed permutations. The
// independently bounded operands in these fixtures fit comfortably in i128.
fn minor_det(a: &[i64], n: usize, rows: &[usize], columns: &[usize]) -> i128 {
    let Some((&row, other_rows)) = rows.split_first() else {
        return 1;
    };
    columns
        .iter()
        .enumerate()
        .map(|(i, &column)| {
            let other_columns: Vec<_> = columns.iter().copied().filter(|&j| j != column).collect();
            let term =
                i128::from(a[row * n + column]) * minor_det(a, n, other_rows, &other_columns);
            if i & 1 == 0 { term } else { -term }
        })
        .sum()
}

fn cofactor(a: &[i64], n: usize, row: usize, column: usize) -> i128 {
    let rows: Vec<_> = (0..n).filter(|&i| i != row).collect();
    let columns: Vec<_> = (0..n).filter(|&i| i != column).collect();
    let det = minor_det(a, n, &rows, &columns);
    if (row + column) & 1 == 0 { det } else { -det }
}

fn gcd(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

fn verify_inverse(a: &[i64], n: usize, det: i128, prime: Option<i128>, inv: &MatrixInverse) {
    assert_eq!(inv.order(), n);
    assert_eq!(inv.entries().len(), n * n);
    assert!(inv.get(n, 0).is_none());
    assert!(inv.get(0, usize::MAX).is_none());
    // Over Q use det as a common denominator and compare integer products.
    // In prime fields check the exact canonical residues and products directly.
    let scale = prime.map_or(det, |_| 1);
    let mut scaled = vec![0; n * n];
    for i in 0..n {
        for j in 0..n {
            let v = inv.get(i, j).unwrap();
            assert_eq!(v, inv.entries()[i * n + j]);
            assert!(v.denominator() > 0);
            let cofactor = cofactor(a, n, j, i);
            if let Some(p) = prime {
                assert_eq!(v.denominator(), 1);
                assert!((0..p).contains(&v.numerator()));
                assert_eq!((v.numerator() * det).rem_euclid(p), cofactor.rem_euclid(p));
                scaled[i * n + j] = v.numerator();
            } else {
                assert_eq!(
                    gcd(v.numerator().unsigned_abs(), v.denominator() as u128),
                    1
                );
                assert_eq!(scale % v.denominator(), 0);
                assert_eq!(scaled_result(v, scale), cofactor);
                scaled[i * n + j] = cofactor;
            }
        }
    }
    for i in 0..n {
        for j in 0..n {
            let left: i128 = (0..n)
                .map(|k| i128::from(a[i * n + k]) * scaled[k * n + j])
                .sum();
            let right: i128 = (0..n)
                .map(|k| scaled[i * n + k] * i128::from(a[k * n + j]))
                .sum();
            let expected = if i == j { scale } else { 0 };
            if let Some(p) = prime {
                assert_eq!(left.rem_euclid(p), expected);
                assert_eq!(right.rem_euclid(p), expected);
            } else {
                assert_eq!(left, expected);
                assert_eq!(right, expected);
            }
        }
    }
}

fn scaled_result(value: LinearValue, scale: i128) -> i128 {
    value.numerator() * (scale / value.denominator())
}

fn verify_matrix(a: &[i64], n: usize) {
    let l = Limits::default();
    let d = dense(n, n, a);
    let s = sparse(n, n, a);
    let axes: Vec<_> = (0..n).collect();
    let det = minor_det(a, n, &axes, &axes);
    for (field, prime) in FIELDS {
        let exact = prime.map_or(det, |p| det.rem_euclid(p));
        assert_eq!(d.determinant(field, l), Ok(exact), "{field:?} {a:?}");
        assert_eq!(s.determinant(field, l), Ok(exact), "{field:?} {a:?}");
        let d_inv = d.inverse(field, l);
        assert_eq!(d_inv, s.inverse(field, l), "{field:?} {a:?}");
        if exact == 0 {
            assert_eq!(
                d_inv,
                Err(MatrixInvariantError::Singular),
                "{field:?} {a:?}"
            );
        } else {
            let inv = d_inv.unwrap();
            assert_eq!(inv.field(), field);
            verify_inverse(a, n, det, prime, &inv);
        }
    }
}

#[test]
fn exhaustive_binary_and_generated_signed_matrices_match_independent_oracles() {
    for bits in 0_u16..512 {
        let a = std::array::from_fn::<_, 9, _>(|i| i64::from((bits >> i) & 1));
        verify_matrix(&a, 3);
    }
    let mut state = 0x696e_7665_7273_6521_u64;
    for n in 1..=4 {
        for k in 0..60 {
            let mut a: Vec<_> = (0..n * n)
                .map(|_| {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1);
                    ((state >> 29) % 17) as i64 - 8
                })
                .collect();
            if n > 1 && k % 5 == 0 {
                for j in 0..n {
                    a[j] = a[n + j];
                }
            }
            verify_matrix(&a, n);
        }
    }
}

#[test]
fn row_swaps_field_change_and_signed_extremes_remain_exact() {
    let l = Limits::default();
    let swap = dense(2, 2, &[0, 1, 1, 0]);
    assert_eq!(swap.determinant(Field::Rational, l), Ok(-1));
    assert_eq!(swap.determinant(Field::F3, l), Ok(2));
    let a = dense(2, 2, &[1, 1, 1, 3]);
    assert_eq!(a.determinant(Field::Rational, l), Ok(2));
    assert_eq!(a.determinant(Field::F2, l), Ok(0));
    assert_eq!(a.inverse(Field::F2, l), Err(MatrixInvariantError::Singular));
    let inv = a.inverse(Field::Rational, l).unwrap();
    let coefficients: Vec<_> = inv
        .entries()
        .iter()
        .map(|&v| (v.numerator(), v.denominator()))
        .collect();
    assert_eq!(coefficients, [(3, 2), (-1, 2), (-1, 2), (1, 2)]);

    let signed = dense(1, 1, &[i64::MIN]);
    assert_eq!(
        signed.determinant(Field::Rational, l),
        Ok(i128::from(i64::MIN))
    );
    let value = signed
        .inverse(Field::Rational, l)
        .unwrap()
        .get(0, 0)
        .unwrap();
    assert_eq!((value.numerator(), value.denominator()), (-1, 1i128 << 63));
}

#[test]
fn budgets_cover_the_augmented_buffer_and_output_not_each_rhs_separately() {
    let l = Limits::default();
    let a = dense(2, 2, &[1, 1, 1, 3]);
    let limited = Limits {
        max_entries: 6,
        ..l
    };
    assert!(a.solve(&[1, 0], Field::Rational, limited).is_ok());
    assert!(a.solve(&[0, 1], Field::Rational, limited).is_ok());
    assert_eq!(a.determinant(Field::Rational, limited), Ok(2));
    assert_eq!(
        a.inverse(Field::Rational, limited),
        Err(MatrixInvariantError::Explicit(Error::LimitExceeded(
            Resource::Entries
        )))
    );
    let scratch_only = Limits {
        max_bytes: 8 * size_of::<LinearValue>(),
        ..l
    };
    assert_eq!(
        a.inverse(Field::Rational, scratch_only),
        Err(MatrixInvariantError::Explicit(Error::LimitExceeded(
            Resource::Bytes
        )))
    );
    for field in [Field::Rational, Field::F2, Field::F3] {
        let no_work = Limits { max_work: 0, ..l };
        let no_order = Limits { max_order: 1, ..l };
        assert_eq!(
            a.determinant(field, no_work),
            Err(MatrixInvariantError::Explicit(Error::LimitExceeded(
                Resource::Work
            )))
        );
        assert_eq!(
            a.inverse(field, no_work),
            Err(MatrixInvariantError::Explicit(Error::LimitExceeded(
                Resource::Work
            )))
        );
        assert_eq!(
            a.inverse(field, no_order),
            Err(MatrixInvariantError::Explicit(Error::LimitExceeded(
                Resource::Order
            )))
        );
    }
    let rect = dense(2, 3, &[0; 6]);
    assert_eq!(
        rect.determinant(Field::F2, l),
        Err(MatrixInvariantError::NotSquare {
            rows: 2,
            columns: 3
        })
    );
    assert_eq!(
        rect.inverse(Field::F3, l),
        Err(MatrixInvariantError::NotSquare {
            rows: 2,
            columns: 3
        })
    );
}

#[test]
fn checked_overflow_cannot_turn_into_singularity_or_a_modular_substitute() {
    let l = Limits::default();
    let n = i64::MAX;
    let large_det = dense(3, 3, &[n, 0, 0, 0, n, 0, 0, 0, n]);
    assert_eq!(
        large_det.determinant(Field::Rational, l),
        Err(MatrixInvariantError::Explicit(Error::ArithmeticOverflow))
    );
    assert_eq!(large_det.determinant(Field::F2, l), Ok(1));

    // Its determinant is 1, but the (0,3) inverse entry has magnitude n^3.
    let large_inverse = dense(4, 4, &[1, n, 0, 0, 0, 1, n, 0, 0, 0, 1, n, 0, 0, 0, 1]);
    assert_eq!(large_inverse.determinant(Field::Rational, l), Ok(1));
    assert_eq!(
        large_inverse.inverse(Field::Rational, l),
        Err(MatrixInvariantError::Explicit(Error::ArithmeticOverflow))
    );
    assert!(large_inverse.inverse(Field::F2, l).is_ok());
}

#[test]
fn sparse_singularity_does_not_require_ambient_dense_admission() {
    use tensor_geometry::explicit::SparseTensor;
    let l = Limits::default();
    let s = SparseTensor::new(&[50_000, 50_000], &[([0, 0], 7)], l).unwrap();
    let a = s.flatten(&[true, false], l).unwrap();
    assert_eq!(a.determinant(Field::Rational, l), Ok(0));
    assert_eq!(
        a.inverse(Field::Rational, l),
        Err(MatrixInvariantError::Singular)
    );

    let b = sparse(3, 3, &[1, 0, 0, 0, 2, 0, 0, 0, 2]);
    let limits = Limits {
        max_entries: 3,
        ..l
    };
    assert_eq!(b.determinant(Field::F2, limits), Ok(0));
    assert_eq!(
        b.inverse(Field::F2, limits),
        Err(MatrixInvariantError::Singular)
    );
    assert_eq!(
        b.determinant(Field::F3, limits),
        Err(MatrixInvariantError::Explicit(Error::LimitExceeded(
            Resource::Entries
        )))
    );
}
