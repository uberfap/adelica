//! Independent determinant/minor, repeated-add multiplication, and substitution oracles.

use tensor_geometry::explicit::{
    DenseMatrix, DenseTensor, Error, Field, Limits, MatrixInvariantError, PrimeField,
    PrimeFieldError, PrimeLinearSolution, PrimeLinearSystem, Resource, SparseMatrix, SparseTensor,
};

const BIG: u64 = 18_446_744_073_709_551_557;

fn add(a: u64, b: u64, p: u64) -> u64 {
    if a >= p - b { a - (p - b) } else { a + b }
}

fn neg(a: u64, p: u64) -> u64 {
    if a == 0 { 0 } else { p - a }
}

fn mul(mut a: u64, mut b: u64, p: u64) -> u64 {
    let mut out = 0;
    while b != 0 {
        if b & 1 != 0 {
            out = add(out, a, p);
        }
        a = add(a, a, p);
        b >>= 1;
    }
    out
}

fn reduce(v: i64, p: u64) -> u64 {
    let r = v.unsigned_abs() % p;
    if v < 0 { neg(r, p) } else { r }
}

fn encode(v: u64, p: u64) -> i64 {
    i64::try_from(v).unwrap_or_else(|_| -i64::try_from(p - v).unwrap())
}

fn next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

#[test]
fn validates_uint64_fields_and_rejects_strong_pseudoprimes() {
    for n in 0_u64..5000 {
        let trial = n >= 2
            && (2..)
                .take_while(|d| d * d <= n)
                .all(|d| n.checked_rem(d) != Some(0));
        match PrimeField::new(n) {
            Ok(f) => {
                assert!(trial, "{n}");
                assert_eq!(f.modulus(), n);
            }
            Err(err) => {
                assert!(!trial, "{n}");
                assert_eq!(err, PrimeFieldError::NotPrime(n));
            }
        }
    }
    for p in [2, 3, 5, 37, 97, 65_537, 2_305_843_009_213_693_951, BIG] {
        assert_eq!(PrimeField::new(p).unwrap().modulus(), p);
    }
    for n in [
        561,
        3_215_031_751,
        341_550_071_728_321,
        3_825_123_056_546_413_051,
        18_446_744_030_759_878_681,
        u64::MAX,
    ] {
        assert_eq!(PrimeField::new(n), Err(PrimeFieldError::NotPrime(n)));
    }
}

#[test]
fn modular_arithmetic_matches_independent_unsigned_reference() {
    let mut seed = 0x6d6f_6475_6c61_7221_u64;
    for p in [2, 3, 5, 97, 2_305_843_009_213_693_951, BIG] {
        let f = PrimeField::new(p).unwrap();
        for v in [i64::MIN, i64::MIN + 1, -1, 0, 1, i64::MAX] {
            assert_eq!(f.reduce_i64(v), reduce(v, p));
        }
        assert_eq!(f.inverse(0), Err(PrimeFieldError::ZeroDivisor));
        assert_eq!(f.inverse(p), Err(PrimeFieldError::ZeroDivisor));
        assert_eq!(f.divide(1, p), Err(PrimeFieldError::ZeroDivisor));
        let boundaries = [
            (u64::MAX, u64::MAX - 1),
            (p - 1, p - 1),
            (p, u64::MAX),
            (p - 1, 2),
            (0, p - 1),
        ];
        for (u, v) in boundaries
            .into_iter()
            .chain((0..180).map(|_| (next(&mut seed), next(&mut seed))))
        {
            let a = u % p;
            let b = v % p;
            assert_eq!(f.reduce(u), a);
            assert_eq!(f.add(u, v), add(a, b, p));
            assert_eq!(f.subtract(u, v), add(a, neg(b, p), p));
            assert_eq!(f.multiply(u, v), mul(a, b, p));
            if b != 0 {
                let inv = f.inverse(v).unwrap();
                assert!(inv < p);
                assert_eq!(mul(inv, b, p), 1);
                let quotient = f.divide(u, v).unwrap();
                assert!(quotient < p);
                assert_eq!(mul(quotient, b, p), a);
            }
        }
    }
}

fn matrices(rows: usize, cols: usize, entries: &[i64]) -> (DenseMatrix, SparseMatrix) {
    let l = Limits::default();
    let t = DenseTensor::new(&[rows, cols], entries, l).unwrap();
    let d = t.flatten(&[true, false], l).unwrap();
    let s = t.to_sparse(l).unwrap().flatten(&[true, false], l).unwrap();
    (d, s)
}

// Independent Laplace expansion over each minor, with repeated-add
// multiplication instead of the library's u128-product field arithmetic.
fn det(a: &[i64], cols: usize, rr: &[usize], cc: &[usize], p: u64) -> u64 {
    let Some((&row, rest)) = rr.split_first() else {
        return 1;
    };
    let mut sum = 0;
    for (j, &column) in cc.iter().enumerate() {
        let others: Vec<_> = cc.iter().copied().filter(|&c| c != column).collect();
        let term = mul(
            reduce(a[row * cols + column], p),
            det(a, cols, rest, &others, p),
            p,
        );
        sum = add(sum, if j & 1 == 0 { term } else { neg(term, p) }, p);
    }
    sum
}

fn subsets(n: usize, k: usize) -> Vec<Vec<usize>> {
    (1..1usize << n)
        .filter(|m| m.count_ones() as usize == k)
        .map(|m| (0..n).filter(|i| m & (1 << i) != 0).collect())
        .collect()
}

fn rank(a: &[i64], rows: usize, cols: usize, p: u64) -> usize {
    for k in (1..=rows.min(cols)).rev() {
        let columns = subsets(cols, k);
        for rr in subsets(rows, k) {
            for cc in &columns {
                if det(a, cols, &rr, cc, p) != 0 {
                    return k;
                }
            }
        }
    }
    0
}

fn ax(a: &[i64], cols: usize, x: &[u64], p: u64) -> Vec<u64> {
    a.chunks_exact(cols)
        .map(|row| {
            row.iter()
                .zip(x)
                .fold(0, |sum, (&v, &w)| add(sum, mul(reduce(v, p), w, p), p))
        })
        .collect()
}

fn verify_solution(
    a: &[i64],
    cols: usize,
    rhs: &[u64],
    p: u64,
    rank: usize,
    s: &PrimeLinearSolution,
) {
    assert_eq!(s.rank(), rank);
    assert_eq!(s.field().modulus(), p);
    assert_eq!(ax(a, cols, s.particular(), p), rhs);
    assert!(s.particular().iter().all(|&v| v < p));
    assert_eq!(s.free_columns().len(), cols - rank);
    assert_eq!(s.kernel_basis().len(), cols - rank);
    assert!(s.pivot_columns().windows(2).all(|w| w[0] < w[1]));
    assert!(s.free_columns().windows(2).all(|w| w[0] < w[1]));
    for i in 0..cols {
        assert_ne!(
            s.free_columns().contains(&i),
            s.pivot_columns().contains(&i)
        );
    }
    for (k, v) in s.kernel_basis().enumerate() {
        let product = ax(a, cols, v, p);
        assert!(product.into_iter().all(|u| u == 0));
        assert!(v.iter().all(|&u| u < p));
        for (j, &column) in s.free_columns().iter().enumerate() {
            assert_eq!(v[column], u64::from(j == k));
            assert_eq!(s.particular()[column], 0);
        }
    }
}

fn verify_matrix(a: &[i64], rows: usize, cols: usize, p: u64, rhs: &[i64]) {
    let l = Limits::default();
    let f = PrimeField::new(p).unwrap();
    let (d, s) = matrices(rows, cols, a);
    let r = rank(a, rows, cols, p);
    assert_eq!(d.rank_prime(f, l), Ok(r));
    assert_eq!(s.rank_prime(f, l), Ok(r));
    if matches!(p, 2 | 3) {
        let old = if p == 2 { Field::F2 } else { Field::F3 };
        assert_eq!(d.rank(old, l), Ok(r));
        assert_eq!(s.rank(old, l), Ok(r));
    }

    let x = d.solve_prime(rhs, f, l).unwrap();
    assert_eq!(s.solve_prime(rhs, f, l), Ok(x));
    let x = d.solve_prime(rhs, f, l).unwrap();
    let augmented: Vec<_> = a
        .chunks_exact(cols)
        .zip(rhs)
        .flat_map(|(row, &v)| row.iter().copied().chain([v]))
        .collect();
    if rank(&augmented, rows, cols + 1, p) != r {
        assert_eq!(x, PrimeLinearSystem::Inconsistent { rank: r });
    } else {
        let PrimeLinearSystem::Consistent(result) = x else {
            panic!("oracle found a solution")
        };
        let rhs: Vec<_> = rhs.iter().map(|&v| reduce(v, p)).collect();
        verify_solution(a, cols, &rhs, p, r, &result);
    }
    let kernel = d.nullspace_prime(f, l).unwrap();
    verify_solution(a, cols, &vec![0; rows], p, r, &kernel);
    assert_eq!(s.nullspace_prime(f, l), Ok(kernel));

    if rows == cols {
        let axes: Vec<_> = (0..cols).collect();
        let want = det(a, cols, &axes, &axes, p);
        assert_eq!(d.determinant_prime(f, l), Ok(want));
        assert_eq!(s.determinant_prime(f, l), Ok(want));
        let inverse = d.inverse_prime(f, l);
        assert_eq!(s.inverse_prime(f, l), inverse);
        let inverse = d.inverse_prime(f, l);
        if want == 0 {
            assert_eq!(inverse, Err(MatrixInvariantError::Singular));
            return;
        }
        let inverse = inverse.unwrap();
        assert_eq!(inverse.field(), f);
        assert_eq!(inverse.order(), cols);
        assert_eq!(inverse.entries().len(), cols * cols);
        assert_eq!(inverse.get(usize::MAX, 0), None);
        for i in 0..rows {
            for j in 0..cols {
                assert!(inverse.get(i, j).unwrap() < p);
                let mut left = 0;
                let mut right = 0;
                for k in 0..cols {
                    left = add(
                        left,
                        mul(reduce(a[i * cols + k], p), inverse.get(k, j).unwrap(), p),
                        p,
                    );
                    right = add(
                        right,
                        mul(inverse.get(i, k).unwrap(), reduce(a[k * cols + j], p), p),
                        p,
                    );
                }
                let identity = u64::from(i == j);
                assert_eq!((left, right), (identity, identity));
            }
        }
    }
}

#[test]
fn dense_and_sparse_kernel_matches_independent_minors_substitution_and_products() {
    verify_matrix(
        &[i64::MIN, i64::MAX, 0, 1],
        2,
        2,
        BIG,
        &[i64::MAX, i64::MIN],
    );
    let mut seed = 0x7261_6e6b_2d70_7269_u64;
    for p in [2, 3, 5, 7, 97, 65_537, BIG] {
        for (rows, cols) in [(1, 1), (2, 2), (3, 3), (4, 4), (2, 4), (4, 2)] {
            for case in 0..24 {
                let mut a: Vec<_> = (0..rows * cols)
                    .map(|i| {
                        let x = next(&mut seed);
                        if (i + case) % 5 == 0 {
                            0
                        } else if case & 1 == 0 {
                            (x % 35) as i64 - 17
                        } else {
                            x as i64
                        }
                    })
                    .collect();
                if case % 7 == 0 && rows > 1 {
                    for j in 0..cols {
                        a[j] = a[cols + j];
                    }
                }
                let rhs: Vec<_> = if case & 1 == 0 {
                    let x: Vec<_> = (0..cols).map(|_| next(&mut seed) % p).collect();
                    ax(&a, cols, &x, p)
                        .into_iter()
                        .map(|v| encode(v, p))
                        .collect()
                } else {
                    (0..rows).map(|_| next(&mut seed) as i64).collect()
                };
                verify_matrix(&a, rows, cols, p, &rhs);
            }
        }
    }
}

#[test]
fn rank_drops_and_explicit_budget_failure_never_claim_completion() {
    let l = Limits::default();
    let five = PrimeField::new(5).unwrap();
    let big = PrimeField::new(BIG).unwrap();
    let (a, _) = matrices(2, 2, &[5, 0, 0, 2]);
    assert_eq!(a.rank(Field::Rational, l), Ok(2));
    assert_eq!(a.rank_prime(five, l), Ok(1));
    assert_eq!(a.determinant_prime(five, l), Ok(0));
    assert_eq!(
        a.inverse_prime(five, l),
        Err(MatrixInvariantError::Singular)
    );
    assert_eq!(
        a.solve_prime(&[1, 0], five, l),
        Ok(PrimeLinearSystem::Inconsistent { rank: 1 })
    );
    assert_eq!(
        a.solve_prime(&[1], five, l),
        Err(Error::EntryCountMismatch {
            expected: 2,
            actual: 1
        })
    );
    let (rect, _) = matrices(2, 3, &[1; 6]);
    assert_eq!(
        rect.inverse_prime(big, l),
        Err(MatrixInvariantError::NotSquare {
            rows: 2,
            columns: 3
        })
    );
    assert_eq!(
        rect.determinant_prime(big, l),
        Err(MatrixInvariantError::NotSquare {
            rows: 2,
            columns: 3
        })
    );
    let (one, _) = matrices(1, 1, &[7]);
    let work = Limits { max_work: 20, ..l };
    assert_eq!(one.rank_prime(five, work), Ok(1));
    assert_eq!(
        one.rank_prime(big, work),
        Err(Error::LimitExceeded(Resource::Work))
    );
    assert_eq!(
        one.inverse_prime(big, work),
        Err(MatrixInvariantError::Explicit(Error::LimitExceeded(
            Resource::Work
        )))
    );
    let bytes = Limits { max_bytes: 16, ..l };
    assert_eq!(
        one.inverse_prime(big, bytes),
        Err(MatrixInvariantError::Explicit(Error::LimitExceeded(
            Resource::Bytes
        )))
    );
}

#[test]
fn coo_rank_compacts_field_live_rows_and_columns_without_ambient_storage() {
    let l = Limits::default();
    let f = PrimeField::new(5).unwrap();
    let t = SparseTensor::new(
        &[50_000, 50_000],
        &[
            ([0, 0], 1),
            ([0, 49_999], 1),
            ([49_999, 0], 1),
            ([49_999, 49_999], 2),
            ([100, 100], 5),
        ],
        l,
    )
    .unwrap();
    let a = t.flatten(&[true, false], l).unwrap();
    let l = Limits {
        max_entries: 5,
        ..l
    };
    assert_eq!(a.rank_prime(f, l), Ok(2));
    assert_eq!(a.determinant_prime(f, l), Ok(0));
    assert_eq!(a.inverse_prime(f, l), Err(MatrixInvariantError::Singular));
    assert_eq!(
        a.nullspace_prime(f, l),
        Err(Error::LimitExceeded(Resource::Entries))
    );
}
